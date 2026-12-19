# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#   VITS (MIT License) — Copyright (c) 2021 Jaehyeon Kim
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic + stochastic Transformer duration predictor (ONNX-friendly)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .transformer import Transformer, TransformerConfig


@dataclass
class DurationPredictorConfig:
    in_channels: int = 192
    hidden_channels: int = 128
    filter_channels: int = 512
    n_heads: int = 2
    n_layers: int = 2
    dropout: float = 0.1
    speaker_channels: int = 512


@dataclass
class StochasticDurationPredictorConfig(DurationPredictorConfig):
    n_flows: int = 2
    n_post_flows: int = 2


def _build_transformer(
    config: DurationPredictorConfig, dropout: float | None = None
) -> Transformer:
    p = config.dropout if dropout is None else dropout
    return Transformer(
        TransformerConfig(
            hidden_size=config.hidden_channels,
            num_hidden_layers=config.n_layers,
            num_attention_heads=config.n_heads,
            intermediate_size=config.filter_channels,
            attention_dropout=p,
            mlp_dropout=p,
        )
    )


def _bool_mask(x_mask: Tensor) -> Tensor:
    return x_mask.to(dtype=torch.bool)


class _Conditioner(nn.Module):
    def __init__(self, config: DurationPredictorConfig) -> None:
        super().__init__()
        self.pre = nn.Linear(config.in_channels, config.hidden_channels)
        self.cond = (
            nn.Linear(config.speaker_channels, config.hidden_channels)
            if config.speaker_channels > 0
            else None
        )
        self.encoder = _build_transformer(config)

    def forward(
        self, x: Tensor, mask: Tensor, speaker_embedding: Tensor | None
    ) -> Tensor:
        h = self.pre(x.detach().masked_fill(~mask, 0.0).transpose(1, 2))
        if speaker_embedding is not None and self.cond is not None:
            h = h + self.cond(speaker_embedding.detach().transpose(1, 2))
        return self.encoder(h, attention_mask=mask.squeeze(1))


class DurationPredictor(nn.Module):
    """Deterministic log-duration predictor."""

    def __init__(self, config: DurationPredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.conditioner = _Conditioner(config)
        self.proj = nn.Linear(config.hidden_channels, 1)

    def forward(
        self, x: Tensor, x_mask: Tensor, speaker_embedding: Tensor | None = None
    ) -> Tensor:
        mask = _bool_mask(x_mask)
        h = self.conditioner(x, mask, speaker_embedding)
        return self.proj(h).transpose(1, 2).masked_fill(~mask, 0.0)


class _AffineCoupling(nn.Module):
    def __init__(self, config: DurationPredictorConfig) -> None:
        super().__init__()
        self.pre = nn.Linear(1, config.hidden_channels)
        self.encoder = _build_transformer(config, dropout=0.0)
        self.proj = nn.Linear(config.hidden_channels, 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, z: Tensor, mask: Tensor, h: Tensor, reverse: bool = False
    ) -> tuple[Tensor, Tensor]:
        fixed, transformed = z.chunk(2, dim=1)
        features = self.pre(fixed.masked_fill(~mask, 0.0).transpose(1, 2)) + h
        features = self.encoder(features, attention_mask=mask.squeeze(1))
        shift, raw_scale = self.proj(features).transpose(1, 2).chunk(2, dim=1)
        shift = shift.masked_fill(~mask, 0.0)
        log_scale = (2.0 * torch.tanh(raw_scale)).masked_fill(~mask, 0.0)
        if reverse:
            transformed = (transformed - shift) * torch.exp(-log_scale)
        else:
            transformed = transformed * torch.exp(log_scale) + shift
        out = torch.cat((fixed, transformed), dim=1).masked_fill(~mask, 0.0)
        logdet = log_scale.sum(dim=(1, 2)) * (-1.0 if reverse else 1.0)
        return out, logdet


class _DurationFlow(nn.Module):
    def __init__(self, config: DurationPredictorConfig, count: int) -> None:
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(1, 2, 1))
        self.log_scale = nn.Parameter(torch.zeros(1, 2, 1))
        self.layers = nn.ModuleList([_AffineCoupling(config) for _ in range(count)])

    def forward(
        self, z: Tensor, mask: Tensor, h: Tensor, reverse: bool = False
    ) -> tuple[Tensor, Tensor]:
        logdet = z.new_zeros(z.size(0))
        affine_logdet = (self.log_scale * mask).sum(dim=(1, 2))
        if reverse:
            for layer in reversed(self.layers):
                z, ld = layer(z.flip(1), mask, h, reverse=True)
                logdet = logdet + ld
            z = (z - self.shift) * torch.exp(-self.log_scale)
            logdet = logdet - affine_logdet
        else:
            z = (self.shift + z * torch.exp(self.log_scale)).masked_fill(~mask, 0.0)
            logdet = logdet + affine_logdet
            for layer in self.layers:
                z, ld = layer(z, mask, h)
                z = z.flip(1)
                logdet = logdet + ld
        return z.masked_fill(~mask, 0.0), logdet


class StochasticDurationPredictor(nn.Module):
    """Flow-based variational stochastic duration predictor."""

    def __init__(self, config: StochasticDurationPredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.conditioner = _Conditioner(config)
        self.post_pre = nn.Linear(1, config.hidden_channels)
        self.post_encoder = _build_transformer(config)
        self.flows = _DurationFlow(config, config.n_flows)
        self.post_flows = _DurationFlow(config, config.n_post_flows)

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        w: Tensor | None = None,
        speaker_embedding: Tensor | None = None,
        reverse: bool = False,
        noise_scale: float | Tensor = 1.0,
    ) -> Tensor:
        mask = _bool_mask(x_mask)
        h = self.conditioner(x, mask, speaker_embedding)
        if reverse:
            zeros = h.new_zeros(x.size(0), 2, x.size(2))
            if isinstance(noise_scale, Tensor):
                scale_t = noise_scale.to(device=h.device, dtype=h.dtype)
                z = torch.where(scale_t == 0, zeros, torch.randn_like(zeros) * scale_t)
            elif noise_scale == 0:
                z = zeros
            else:
                z = torch.randn_like(zeros) * noise_scale
            z, _ = self.flows(z, mask, h, reverse=True)
            return z[:, :1]

        if w is None:
            raise ValueError("Target durations 'w' are required when reverse=False")
        w = w.to(dtype=h.dtype).masked_fill(~mask, 0.0)
        hw = self.post_encoder(
            self.post_pre(w.transpose(1, 2)), attention_mask=mask.squeeze(1)
        )
        e = torch.randn(x.size(0), 2, x.size(2), device=h.device, dtype=h.dtype)
        e = e.masked_fill(~mask, 0.0)
        zq, ldq = self.post_flows(e, mask, h + hw)
        zu, z1 = zq.float().chunk(2, dim=1)
        u = torch.sigmoid(zu)
        z0 = (w.float() - u).clamp_min(1e-5).log().masked_fill(~mask, 0.0)
        ldq = ldq.float() + ((F.logsigmoid(zu) + F.logsigmoid(-zu)) * mask).sum(dim=(1, 2))
        logq = (
            -0.5 * (math.log(2.0 * math.pi) + e.float().square()) * mask
        ).sum(dim=(1, 2)) - ldq
        z, ld = self.flows(torch.cat((z0, z1), dim=1).to(h.dtype), mask, h)
        ld = ld.float() - z0.sum(dim=(1, 2))
        nll = (
            0.5 * (math.log(2.0 * math.pi) + z.float().square()) * mask
        ).sum(dim=(1, 2)) - ld
        return nll + logq


class MixedDurationPredictor(nn.Module):
    """Joint deterministic + stochastic duration predictor with ONNX-safe blending."""

    def __init__(self, config: StochasticDurationPredictorConfig) -> None:
        super().__init__()
        self.dp = DurationPredictor(config)
        self.sdp = StochasticDurationPredictor(config)

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        w: Tensor,
        speaker_embedding: Tensor | None = None,
    ) -> Tensor:
        logw = self.dp(x, x_mask, speaker_embedding=speaker_embedding)
        sdp_loss = self.sdp(x, x_mask, w=w, speaker_embedding=speaker_embedding)
        return duration_loss(logw, w, x_mask) + stochastic_duration_loss(sdp_loss, x_mask)

    @torch.no_grad()
    def infer(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Tensor | None = None,
        sdp_ratio: float | Tensor = 0.5,
        noise_scale: float | Tensor = 1.0,
    ) -> Tensor:
        if isinstance(sdp_ratio, Tensor):
            ratio = sdp_ratio.to(device=x.device, dtype=x.dtype)
            logw_dp = self.dp(x, x_mask, speaker_embedding=speaker_embedding)
            logw_sdp = self.sdp(
                x,
                x_mask,
                speaker_embedding=speaker_embedding,
                reverse=True,
                noise_scale=noise_scale,
            )
            return torch.where(
                ratio == 0,
                logw_dp,
                (1.0 - ratio) * logw_dp + ratio * logw_sdp,
            )
        if sdp_ratio == 0:
            return self.dp(x, x_mask, speaker_embedding=speaker_embedding)
        logw_sdp = self.sdp(
            x,
            x_mask,
            speaker_embedding=speaker_embedding,
            reverse=True,
            noise_scale=noise_scale,
        )
        if sdp_ratio == 1:
            return logw_sdp
        logw_dp = self.dp(x, x_mask, speaker_embedding=speaker_embedding)
        return (1.0 - sdp_ratio) * logw_dp + sdp_ratio * logw_sdp

    @torch.no_grad()
    def predict_durations(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Tensor | None = None,
        sdp_ratio: float | Tensor = 0.5,
        noise_scale: float | Tensor = 1.0,
        length_scale: float | Tensor = 1.0,
    ) -> Tensor:
        logw = self.infer(x, x_mask, speaker_embedding, sdp_ratio, noise_scale)
        scale = (
            length_scale.to(device=logw.device, dtype=torch.float32)
            if isinstance(length_scale, Tensor)
            else length_scale
        )
        return torch.ceil(torch.exp(logw.float()) * x_mask.float() * scale)


def duration_loss(logw: Tensor, w: Tensor, x_mask: Tensor) -> Tensor:
    """Normalized MSE loss on log durations."""
    logw_f = logw.float()
    w_f = w.float()
    mask_f = x_mask.float()
    logw_target = torch.log(w_f + 1e-6) * mask_f
    return (logw_f * mask_f - logw_target).square().sum(dim=(1, 2)) / mask_f.sum().clamp_min(1.0)


def stochastic_duration_loss(sdp_loss: Tensor, x_mask: Tensor) -> Tensor:
    """Normalized variational upper-bound duration loss."""
    return sdp_loss.float() / x_mask.float().sum().clamp_min(1.0)
