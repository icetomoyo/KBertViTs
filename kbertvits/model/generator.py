# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Speaker-conditioned OobleckDecoder waveform generator."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .stable_audio import OobleckDecoder, OobleckDecoderConfig


@dataclass
class GeneratorConfig(OobleckDecoderConfig):
    speaker_channels: int = 512


class Generator(nn.Module):
    """Upsamples frame latents ``(B, latent_dim, T_mel)`` to audio ``(B, 1, T_mel * hop)``."""

    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.vocoder = OobleckDecoder(config)
        self.cond = (
            nn.Conv1d(config.speaker_channels, self.vocoder.conditioning_channels, kernel_size=1)
            if config.speaker_channels > 0
            else None
        )

    def forward(self, x: Tensor, speaker_embedding: Tensor | None = None) -> Tensor:
        conditioning = None
        if speaker_embedding is not None and self.cond is not None:
            conditioning = self.cond(speaker_embedding)
        return self.vocoder(x, conditioning=conditioning)
