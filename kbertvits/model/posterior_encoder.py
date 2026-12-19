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

"""WaveNet posterior encoder mapping linear spectrograms to latent Gaussians."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .masking import sequence_mask
from .wavenet import WaveNet, WaveNetConfig


@dataclass
class PosteriorEncoderConfig:
    """Configuration for the WaveNet posterior encoder."""

    in_channels: int | None = None
    out_channels: int = 192
    hidden_channels: int = 192
    kernel_size: int = 5
    dilation_rate: int = 1
    n_layers: int = 16
    speaker_channels: int = 512
    dropout: float = 0.0


class PosteriorEncoder(nn.Module):
    """Encodes linear spectrograms ``(B, C_spec, T)`` into posterior ``(z, m, logs, mask)``."""

    def __init__(self, config: PosteriorEncoderConfig) -> None:
        super().__init__()
        if config.in_channels is None:
            raise ValueError(
                "PosteriorEncoderConfig.in_channels must be resolved before instantiation"
            )
        self.config = config
        self.out_channels = config.out_channels

        self.pre = nn.Conv1d(config.in_channels, config.hidden_channels, 1)
        self.enc = WaveNet(
            WaveNetConfig(
                hidden_channels=config.hidden_channels,
                kernel_size=config.kernel_size,
                dilation_rate=config.dilation_rate,
                n_layers=config.n_layers,
                speaker_channels=config.speaker_channels,
                dropout=config.dropout,
            )
        )
        self.proj = nn.Conv1d(config.hidden_channels, 2 * config.out_channels, 1)

    def forward(
        self,
        x: Tensor,
        x_lengths: Tensor,
        speaker_embedding: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(dtype=x.dtype)
        h = self.pre(x) * x_mask
        h = self.enc(h, x_mask, speaker_embedding=speaker_embedding)
        stats = self.proj(h) * x_mask
        m, logs = stats.split(self.out_channels, dim=1)
        logs = logs.clamp(min=-8.0, max=2.5) * x_mask
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask
