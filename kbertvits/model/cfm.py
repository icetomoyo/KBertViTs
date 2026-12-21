# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# OT-CFM acoustic modeling formulation inspired by Matcha-TTS (MIT License).
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Decoupled ModernBERT + Clean-Room MAS + OT-CFM Flow-Matching Mel acoustic model.

Predicts clean 50 Hz 80-bin Log-Mel spectrograms (``hop_length=480, n_fft=1920``) for
a frozen commercial-safe vocoder (Apache-2.0 Fun-CosyVoice3 ``CausalHiFTGenerator``)
with zero GAN instability, zero discriminator collapse, and zero VAE latent noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .masking import sequence_mask
from .prior import alignment_from_durations, durations_from_alignment, expand_prior
from .spectral import MelConfig
from .text_encoder import TextEncoder, TextEncoderConfig
from .transformer import Transformer, TransformerConfig


@dataclass
class CFMConfig:
    """Configuration for the v3 decoupled OT-CFM Mel acoustic model."""

    n_mels: int = 80
    sample_rate: int = 24000
    n_fft: int = 1920
    win_length: int = 1920
    hop_length: int = 480
    num_speakers: int = 1
    speaker_channels: int = 512

    text_encoder: TextEncoderConfig = field(
        default_factory=lambda: TextEncoderConfig(
            n_vocab=512,
            out_channels=80,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=8,
            dropout=0.1,
            bert_channels=256,
            speaker_conditioning_layer=4,
            speaker_channels=512,
        )
    )

    # Duration predictor
    dp_channels: int = 256
    dp_kernel_size: int = 3
    dp_layers: int = 3
    dp_dropout: float = 0.2

    # OT-CFM DiT/RoPE-AdaLN velocity estimator
    cfm_dim: int = 384
    cfm_layers: int = 8
    cfm_heads: int = 6
    cfm_intermediate_size: int = 1536
    cfm_mlp_kernel_size: int = 5
    cfm_dropout: float = 0.1
    sigma_min: float = 1e-4
    cfg_dropout: float = 0.15

    # Clean-room MAS exploration noise (training only)
    aligner_noise_scale_initial: float = 0.01
    aligner_noise_scale_decay: float = 2e-6

    def mel_config(self) -> MelConfig:
        return MelConfig(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=0.0,
            f_max=self.sample_rate / 2.0,
        )

    def resolve_dimensions(self) -> None:
        self.text_encoder.out_channels = self.n_mels
        self.text_encoder.speaker_channels = self.speaker_channels


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal diffusion/flow timestep embedding mapped via 2-layer SiLU MLP."""

    def __init__(self, dim: int, freq_dim: int = 256, max_period: float = 1000.0) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.max_period = float(max_period)
        half = freq_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, dtype=torch.float32) / float(half)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Map ``t (B,)`` in ``[0, 1]`` to conditioning vector ``(B, dim)``."""
        args = (t.float() * 1000.0).unsqueeze(-1) * self.freqs.to(device=t.device, dtype=torch.float32)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class DeterministicDurationPredictor(nn.Module):
    """Clean, ONNX-friendly Conv1d + LayerNorm log-duration predictor."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        speaker_channels: int = 512,
        kernel_size: int = 3,
        n_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cond = (
            nn.Conv1d(speaker_channels, in_channels, kernel_size=1)
            if speaker_channels > 0
            else None
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        cur = in_channels
        pad = kernel_size // 2
        for _ in range(n_layers):
            self.convs.append(nn.Conv1d(cur, hidden_channels, kernel_size=kernel_size, padding=pad))
            self.norms.append(nn.LayerNorm(hidden_channels, eps=1e-5))
            cur = hidden_channels
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(hidden_channels, 1, kernel_size=1)

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Tensor | None = None,
    ) -> Tensor:
        """Predict log-durations ``(B, 1, T_ph)`` from encoder hidden states ``(B, C, T_ph)``."""
        h = x
        if speaker_embedding is not None and self.cond is not None:
            h = h + self.cond(speaker_embedding)
        h = h * x_mask
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = conv(h) * x_mask
            h = norm(h.transpose(1, 2)).transpose(1, 2)
            h = self.drop(F.silu(h)) * x_mask
        return self.proj(h) * x_mask


class CFMVelocityEstimator(nn.Module):
    """RoPE + QK-Norm + ConvMLP + AdaLN-Zero DiT velocity estimator for 50 Hz 80-Mel."""

    def __init__(self, config: CFMConfig) -> None:
        super().__init__()
        in_dim = config.n_mels * 2 + config.text_encoder.hidden_channels  # x_t + mu + h_x
        self.time_emb = SinusoidalTimeEmbedding(config.cfm_dim)
        self.spk_proj = nn.Sequential(
            nn.Linear(config.speaker_channels, config.cfm_dim),
            nn.SiLU(),
            nn.Linear(config.cfm_dim, config.cfm_dim),
        )
        self.in_proj = nn.Conv1d(in_dim, config.cfm_dim, kernel_size=3, padding=1)
        self.conv_pos = nn.Sequential(
            nn.Conv1d(
                config.cfm_dim,
                config.cfm_dim,
                kernel_size=7,
                padding=3,
                groups=config.cfm_dim,
            ),
            nn.SiLU(),
            nn.Conv1d(config.cfm_dim, config.cfm_dim, kernel_size=1),
        )
        self.transformer = Transformer(
            TransformerConfig(
                hidden_size=config.cfm_dim,
                num_hidden_layers=config.cfm_layers,
                num_attention_heads=config.cfm_heads,
                intermediate_size=config.cfm_intermediate_size,
                attention_dropout=config.cfm_dropout,
                mlp_dropout=config.cfm_dropout,
                mlp_kernel_size=config.cfm_mlp_kernel_size,
                use_adaln_zero=True,
                conditioning_dim=config.cfm_dim,
                final_norm=True,
            )
        )
        self.out_proj = nn.Linear(config.cfm_dim, config.n_mels)

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        mu: Tensor,
        cond: Tensor,
        speaker_embedding: Tensor,
        mel_mask: Tensor,
    ) -> Tensor:
        """Predict OT-CFM velocity ``(B, 80, T_mel)``.

        Args:
            x_t: Interpolated noisy Mel ``(B, 80, T_mel)``.
            t: Flow time ``(B,)`` in ``[0, 1]``.
            mu: Expanded Mel prior ``(B, 80, T_mel)``.
            cond: Expanded TextEncoder hidden states ``(B, 192, T_mel)``.
            speaker_embedding: Speaker embedding ``(B, 512, 1)``.
            mel_mask: Frame mask ``(B, 1, T_mel)``.
        """
        t_cond = self.time_emb(t) + self.spk_proj(speaker_embedding.squeeze(-1))
        t_cond = t_cond.unsqueeze(1)  # (B, 1, cfm_dim) for AdaLN-Zero broadcast

        h = self.in_proj(torch.cat([x_t, mu, cond], dim=1)) * mel_mask
        h = (h + self.conv_pos(h) * mel_mask).transpose(1, 2)  # (B, T_mel, cfm_dim)
        valid = mel_mask[:, 0, :] > 0.5
        h = self.transformer(h, attention_mask=valid, conditioning=t_cond)
        return self.out_proj(h).transpose(1, 2) * mel_mask


class CFMAcousticModel(nn.Module):
    """End-to-end Text + ModernBERT -> 50 Hz 80-bin Log-Mel OT-CFM acoustic model."""

    mel_mean: Tensor
    mel_std: Tensor

    def __init__(self, config: CFMConfig) -> None:
        super().__init__()
        config.resolve_dimensions()
        self.config = config
        self.n_mels = config.n_mels
        self.sigma_min = float(config.sigma_min)
        self.cfg_dropout = float(config.cfg_dropout)

        self.speaker_emb = nn.Embedding(max(1, config.num_speakers), config.speaker_channels)
        self.enc_p = TextEncoder(config.text_encoder)
        self.dp = DeterministicDurationPredictor(
            in_channels=config.text_encoder.hidden_channels,
            hidden_channels=config.dp_channels,
            speaker_channels=config.speaker_channels,
            kernel_size=config.dp_kernel_size,
            n_layers=config.dp_layers,
            dropout=config.dp_dropout,
        )
        self.estimator = CFMVelocityEstimator(config)
        self._aligner: nn.Module | None = None

        # Per-channel Mel normalization buffers (calibrated on dataset before training)
        self.register_buffer("mel_mean", torch.full((1, config.n_mels, 1), -5.5))
        self.register_buffer("mel_std", torch.full((1, config.n_mels, 1), 2.5))

    def _get_aligner(self) -> nn.Module:
        if self._aligner is None:
            from kbertvits.align import Aligner, AlignerConfig

            self._aligner = Aligner(
                AlignerConfig(
                    noise_scale_initial=self.config.aligner_noise_scale_initial,
                    noise_scale_decay=self.config.aligner_noise_scale_decay,
                )
            )
        return self._aligner

    def set_mel_stats(self, mean: Tensor, std: Tensor) -> None:
        """Update per-channel Mel normalization buffers ``(n_mels,)`` or ``(1, n_mels, 1)``."""
        m = mean.detach().float().view(1, self.n_mels, 1)
        s = std.detach().float().clamp_min(1e-3).view(1, self.n_mels, 1)
        self.mel_mean.copy_(m.to(device=self.mel_mean.device, dtype=self.mel_mean.dtype))
        self.mel_std.copy_(s.to(device=self.mel_std.device, dtype=self.mel_std.dtype))

    def normalize_mel(self, mel: Tensor) -> Tensor:
        return (mel - self.mel_mean.to(dtype=mel.dtype)) / self.mel_std.to(dtype=mel.dtype)

    def denormalize_mel(self, mel_norm: Tensor) -> Tensor:
        return mel_norm * self.mel_std.to(dtype=mel_norm.dtype) + self.mel_mean.to(
            dtype=mel_norm.dtype
        )

    def encode_text(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_id: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run TextEncoder and return ``(h_x, mu_x, x_mask, spk_emb)``."""
        g = self.speaker_emb(speaker_id).unsqueeze(-1)  # (B, speaker_channels, 1)
        h_x, mu_x, _, x_mask = self.enc_p(phone, phone_lengths, bert, speaker_embedding=g)
        return h_x, mu_x, x_mask, g

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        mel: Tensor,
        mel_lengths: Tensor,
        speaker_id: Tensor,
        *,
        global_step: int = 0,
    ) -> dict[str, Tensor]:
        """Compute OT-CFM velocity loss, MAS Gaussian prior loss, and log-duration loss."""
        batch_size = phone.size(0)
        h_x, mu_x, x_mask, g = self.encode_text(phone, phone_lengths, bert, speaker_id)
        mel_mask = sequence_mask(mel_lengths, mel.size(2)).unsqueeze(1).to(dtype=mu_x.dtype)
        mel_norm = self.normalize_mel(mel.to(dtype=mu_x.dtype)) * mel_mask

        # Clean-room MAS alignment between mu_x (unit variance Gaussian) and mel_norm
        aligner = self._get_aligner()
        logs_zero = torch.zeros_like(mu_x)
        attn = aligner(
            mel_norm,
            mu_x,
            logs_zero,
            x_mask,
            mel_mask,
            global_step=global_step,
        )  # (B, 1, T_mel, T_ph)
        w = durations_from_alignment(attn)  # (B, 1, T_ph)

        # Duration loss (stop-grad into h_x so DP doesn't distort linguistic features)
        log_w_pred = self.dp(h_x.detach(), x_mask, g)
        log_w_gt = torch.log(w.float().clamp_min(1.0)) * x_mask.float()
        dur_diff = (log_w_pred.float() - log_w_gt).square() * x_mask.float()
        dur_loss = dur_diff.sum() / x_mask.float().sum().clamp_min(1.0)

        # Expand phoneme prior & hidden states to Mel frame rate
        mu_exp = expand_prior(attn, mu_x) * mel_mask
        cond_exp = expand_prior(attn, h_x) * mel_mask

        # Prior MSE loss (anchors MAS alignment cleanly)
        mel_denom = (mel_mask.float().sum() * float(self.n_mels)).clamp_min(1.0)
        prior_loss = (
            (mu_exp.float() - mel_norm.float()).square() * mel_mask.float()
        ).sum() / mel_denom

        # OT-CFM training step with Classifier-Free Guidance (CFG) conditioning dropout
        t = torch.rand(batch_size, device=mel.device, dtype=torch.float32)
        t_view = t.view(batch_size, 1, 1)
        x_0 = torch.randn_like(mel_norm, dtype=torch.float32)
        x_1 = mel_norm.float()
        x_t = ((1.0 - (1.0 - self.sigma_min) * t_view) * x_0 + t_view * x_1) * mel_mask.float()
        u_t = x_1 - (1.0 - self.sigma_min) * x_0

        mu_in = mu_exp
        cond_in = cond_exp
        g_in = g
        if self.training and self.cfg_dropout > 0.0:
            keep = (torch.rand(batch_size, 1, 1, device=mel.device) >= self.cfg_dropout).to(
                dtype=mu_in.dtype
            )
            mu_in = mu_in * keep
            cond_in = cond_in * keep
            g_in = g_in * keep

        v_pred = self.estimator(x_t.to(dtype=mu_in.dtype), t, mu_in, cond_in, g_in, mel_mask)
        cfm_loss = ((v_pred.float() - u_t).square() * mel_mask.float()).sum() / mel_denom

        total_loss = cfm_loss + prior_loss + dur_loss
        return {
            "total": total_loss,
            "cfm": cfm_loss,
            "prior": prior_loss,
            "duration": dur_loss,
        }

    @torch.inference_mode()
    def infer_mel(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_id: Tensor,
        *,
        n_steps: int = 10,
        cfg_scale: float = 0.7,
        temperature: float = 0.667,
        length_scale: float = 1.0,
        seed: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Generate clean 50 Hz 80-bin Log-Mel ``(B, 80, T_mel)`` via Cosine-schedule OT-CFM.

        Returns:
            Tuple ``(mel, mel_mask, durations)``.
        """
        was_training = self.training
        if was_training:
            self.eval()
        try:
            h_x, mu_x, x_mask, g = self.encode_text(phone, phone_lengths, bert, speaker_id)
            log_w = self.dp(h_x, x_mask, g)
            w = torch.round(torch.exp(log_w) * float(length_scale)).clamp_min(1.0) * x_mask
            attn, mel_mask = alignment_from_durations(w, x_mask)

            mu_exp = expand_prior(attn, mu_x) * mel_mask
            cond_exp = expand_prior(attn, h_x) * mel_mask

            batch_size, _, t_mel = mu_exp.shape
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                x = torch.randn(
                    (batch_size, self.n_mels, t_mel), generator=gen, dtype=torch.float32
                ).to(device=mu_exp.device, dtype=mu_exp.dtype)
            else:
                x = torch.randn_like(mu_exp)
            x = x * float(temperature) * mel_mask

            # Cosine time grid (exact CosyVoice3 schedule: denser steps near t=0)
            steps = max(1, int(n_steps))
            u = torch.linspace(0.0, 1.0, steps + 1, device=mu_exp.device, dtype=torch.float32)
            t_grid = 1.0 - torch.cos(0.5 * math.pi * u)

            use_cfg = float(cfg_scale) > 0.0
            if use_cfg:
                zeros_mu = torch.zeros_like(mu_exp)
                zeros_cond = torch.zeros_like(cond_exp)
                zeros_g = torch.zeros_like(g)
                mu_cat = torch.cat([mu_exp, zeros_mu], dim=0)
                cond_cat = torch.cat([cond_exp, zeros_cond], dim=0)
                g_cat = torch.cat([g, zeros_g], dim=0)
                mask_cat = torch.cat([mel_mask, mel_mask], dim=0)

            for idx in range(steps):
                t_cur = t_grid[idx]
                dt = t_grid[idx + 1] - t_cur
                if use_cfg:
                    t_batch = t_cur.expand(batch_size * 2)
                    v_both = self.estimator(
                        torch.cat([x, x], dim=0), t_batch, mu_cat, cond_cat, g_cat, mask_cat
                    )
                    v_cond, v_uncond = v_both.split(batch_size, dim=0)
                    v = (1.0 + float(cfg_scale)) * v_cond - float(cfg_scale) * v_uncond
                else:
                    t_batch = t_cur.expand(batch_size)
                    v = self.estimator(x, t_batch, mu_exp, cond_exp, g, mel_mask)
                x = (x + dt.to(dtype=x.dtype) * v) * mel_mask

            mel = self.denormalize_mel(x) * mel_mask
            return mel, mel_mask, w
        finally:
            if was_training:
                self.train(True)


def cfm_config_from_dict(data: dict[str, Any]) -> CFMConfig:
    """Reconstruct ``CFMConfig`` cleanly from a checkpoint dict."""
    te_data = data.get("text_encoder") or {}
    te_cfg = TextEncoderConfig(**te_data)
    kwargs = {k: v for k, v in data.items() if k != "text_encoder"}
    cfg = CFMConfig(text_encoder=te_cfg, **kwargs)
    cfg.resolve_dimensions()
    return cfg
