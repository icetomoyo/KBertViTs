# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Speaker-conditioned waveform generator (OobleckDecoder or Vocos iSTFT decoder)."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .stable_audio import OobleckDecoder, OobleckDecoderConfig
from .vocos import VocosDecoder, VocosDecoderConfig


@dataclass
class GeneratorConfig(OobleckDecoderConfig):
    speaker_channels: int = 512
    vocoder_type: str = "oobleck"
    vocos_dim: int = 512
    vocos_intermediate_dim: int = 1536
    vocos_num_layers: int = 8
    vocos_n_fft: int = 1024
    vocos_hop_length: int = 256


class Generator(nn.Module):
    """Upsamples frame latents ``(B, latent_dim, T_mel)`` to audio ``(B, 1, T_mel * hop)``."""

    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__()
        self.config = config
        if config.vocoder_type == "oobleck":
            self.vocoder: nn.Module = OobleckDecoder(config)
            cond_channels = self.vocoder.conditioning_channels
        elif config.vocoder_type == "vocos":
            vocos_cfg = VocosDecoderConfig(
                latent_dim=config.latent_dim,
                dim=config.vocos_dim,
                intermediate_dim=config.vocos_intermediate_dim,
                num_layers=config.vocos_num_layers,
                n_fft=config.vocos_n_fft,
                hop_length=config.vocos_hop_length,
            )
            self.vocoder = VocosDecoder(vocos_cfg)
            cond_channels = self.vocoder.conditioning_channels
        else:
            raise ValueError(
                f"Unsupported vocoder_type: {config.vocoder_type!r} "
                "(expected 'oobleck' or 'vocos')"
            )
        self.cond = (
            nn.Conv1d(config.speaker_channels, cond_channels, kernel_size=1)
            if config.speaker_channels > 0
            else None
        )

    def forward(self, x: Tensor, speaker_embedding: Tensor | None = None) -> Tensor:
        conditioning = None
        if speaker_embedding is not None and self.cond is not None:
            conditioning = self.cond(speaker_embedding)
        return self.vocoder(x, conditioning=conditioning)
