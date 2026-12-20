# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   stable-audio-tools (MIT License) — Copyright (c) 2023 Stability AI
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""OobleckDecoder waveform generator and SnakeBeta periodic activation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm


def snake_beta(x: Tensor, alpha: Tensor, beta: Tensor, eps: float = 1e-9) -> Tensor:
    """Periodic SnakeBeta activation: ``x + (1 / (beta + eps)) * sin^2(alpha * x)``."""
    return x + (1.0 / (beta + eps)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    """Learnable per-channel SnakeBeta activation."""

    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(1, in_features, 1) * alpha)
            self.beta = nn.Parameter(torch.zeros(1, in_features, 1) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(1, in_features, 1) * alpha)
            self.beta = nn.Parameter(torch.ones(1, in_features, 1) * alpha)

        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: Tensor) -> Tensor:
        # Compute periodic activation in FP32 with bounded logscale to prevent BF16 AMP overflow.
        x_f = x.float()
        alpha = self.alpha.float()
        beta = self.beta.float()
        if self.alpha_logscale:
            alpha = torch.exp(alpha.clamp(min=-4.0, max=4.0))
            beta = torch.exp(beta.clamp(min=-4.0, max=4.0))
        return snake_beta(x_f, alpha, beta, eps=self.no_div_by_zero).to(dtype=x.dtype)


def WNConv1d(*args, **kwargs) -> nn.Module:
    """Weight-normalized 1D convolution."""
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    """Weight-normalized transposed 1D convolution."""
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


def get_activation(
    activation: str = "silu",
    channels: int = 1,
    inplace: bool = True,
) -> nn.Module:
    """Instantiate a generator activation module by name."""
    ch = int(channels)
    if activation == "silu":
        return nn.SiLU(inplace=inplace)
    if activation == "snake":
        return SnakeBeta(ch)
    if activation == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=inplace)
    raise ValueError(
        f"Unsupported activation: {activation!r} (expected 'snake', 'silu', or 'leakyrelu')"
    )


class ResidualUnit(nn.Module):
    """Dilated residual convolution unit."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.dilation = dilation
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            get_activation(activation, out_channels, inplace=False),
            WNConv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=7,
                dilation=dilation,
                padding=padding,
            ),
            get_activation(activation, out_channels),
            WNConv1d(in_channels=out_channels, out_channels=out_channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class DecoderBlock(nn.Module):
    """Single upsampling stage followed by dilated residual units."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            get_activation(activation, in_channels),
            WNConvTranspose1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )
        self.layers = nn.Sequential(
            ResidualUnit(
                in_channels=out_channels,
                out_channels=out_channels,
                dilation=1,
                activation=activation,
            ),
            ResidualUnit(
                in_channels=out_channels,
                out_channels=out_channels,
                dilation=3,
                activation=activation,
            ),
            ResidualUnit(
                in_channels=out_channels,
                out_channels=out_channels,
                dilation=9,
                activation=activation,
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.up(x)
        return self.layers(x)


@dataclass
class OobleckDecoderConfig:
    out_channels: int = 1
    channels: int = 64
    latent_dim: int = 192
    c_mults: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    strides: list[int] = field(default_factory=lambda: [2, 4, 4, 8])
    activation: str = "snake"


class OobleckDecoder(nn.Module):
    """Multi-stage upsampling waveform decoder with optional additive conditioning."""

    def __init__(self, config: OobleckDecoderConfig) -> None:
        super().__init__()
        self.config = config
        if len(config.c_mults) != len(config.strides):
            raise ValueError(
                f"c_mults length ({len(config.c_mults)}) must match "
                f"strides length ({len(config.strides)})"
            )
        out_channels = config.out_channels
        channels = config.channels
        latent_dim = config.latent_dim
        c_mults = [1] + list(config.c_mults)
        strides = list(config.strides)
        activation = config.activation

        self.out_channels = out_channels
        self.depth = len(c_mults)
        self.conditioning_channels = c_mults[-1] * channels

        layers: list[nn.Module] = [
            WNConv1d(
                in_channels=latent_dim,
                out_channels=self.conditioning_channels,
                kernel_size=7,
                padding=3,
            )
        ]
        for i in range(self.depth - 1, 0, -1):
            layers.append(
                DecoderBlock(
                    in_channels=c_mults[i] * channels,
                    out_channels=c_mults[i - 1] * channels,
                    stride=strides[i - 1],
                    activation=activation,
                )
            )
        layers.extend(
            [
                get_activation(activation, c_mults[0] * channels),
                WNConv1d(
                    in_channels=c_mults[0] * channels,
                    out_channels=out_channels,
                    kernel_size=7,
                    padding=3,
                    bias=False,
                ),
            ]
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor, conditioning: Tensor | None = None) -> Tensor:
        x = self.layers[0](x)
        if conditioning is not None:
            x = x + conditioning
        for layer in self.layers[1:]:
            x = layer(x)
        return x
