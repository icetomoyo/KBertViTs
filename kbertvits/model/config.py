# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Configuration structure adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Parameterized VITS acoustic model configuration and ``tiny-24k`` preset."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .duration_predictor import StochasticDurationPredictorConfig
from .flow import FlowConfig
from .generator import GeneratorConfig
from .speaker_encoder import SpeakerEncoderConfig
from .spectral import MelConfig
from .text_encoder import TextEncoderConfig


@dataclass
class PosteriorEncoderConfig:
    """Configuration for the WaveNet posterior encoder (instantiated in training)."""

    in_channels: int | None = None
    out_channels: int = 192
    hidden_channels: int = 192
    kernel_size: int = 5
    dilation_rate: int = 1
    n_layers: int = 16
    speaker_channels: int = 512
    dropout: float = 0.0


@dataclass
class VITSConfig:
    """Top-level acoustic model configuration with strict dimension validation."""

    mel: MelConfig = field(
        default_factory=lambda: MelConfig(
            sample_rate=24000,
            n_fft=1024,
            win_length=1024,
            hop_length=256,
            n_mels=128,
            f_min=40.0,
            f_max=12000.0,
        )
    )
    text_encoder: TextEncoderConfig = field(
        default_factory=lambda: TextEncoderConfig(
            n_vocab=512,
            out_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=12,
            dropout=0.1,
            bert_channels=256,
            speaker_conditioning_layer=8,
            speaker_channels=512,
        )
    )
    posterior_encoder: PosteriorEncoderConfig = field(
        default_factory=lambda: PosteriorEncoderConfig(
            in_channels=None,
            out_channels=192,
            hidden_channels=192,
            kernel_size=5,
            dilation_rate=1,
            n_layers=16,
            speaker_channels=512,
        )
    )
    flow: FlowConfig = field(
        default_factory=lambda: FlowConfig(
            channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=6,
            n_flows=4,
            speaker_channels=512,
        )
    )
    duration_predictor: StochasticDurationPredictorConfig = field(
        default_factory=lambda: StochasticDurationPredictorConfig(
            in_channels=192,
            hidden_channels=128,
            filter_channels=512,
            n_heads=2,
            n_layers=2,
            dropout=0.1,
            speaker_channels=512,
            n_flows=2,
            n_post_flows=2,
        )
    )
    generator: GeneratorConfig = field(
        default_factory=lambda: GeneratorConfig(
            out_channels=1,
            latent_dim=192,
            channels=64,
            c_mults=[1, 2, 4, 8],
            strides=[2, 4, 4, 8],
            activation="snake",
            speaker_channels=512,
        )
    )
    speaker_encoder: SpeakerEncoderConfig = field(
        default_factory=lambda: SpeakerEncoderConfig(
            num_speakers=16,
            input_channels=513,
            output_channels=512,
        )
    )
    segment_size: int = 32
    aligner_noise_scale_initial: float = 0.01
    aligner_noise_scale_decay: float = 2e-6

    def __post_init__(self) -> None:
        self.resolve_dimensions()

    def resolve_dimensions(self) -> None:
        """Synchronize cross-module channels and validate structural invariants."""
        if len(self.generator.c_mults) != len(self.generator.strides):
            raise ValueError(
                f"generator.c_mults length ({len(self.generator.c_mults)}) must match "
                f"generator.strides length ({len(self.generator.strides)})"
            )

        upsample_factor = math.prod(self.generator.strides)
        if upsample_factor != self.mel.hop_length:
            raise ValueError(
                f"Product of generator.strides {self.generator.strides} ({upsample_factor}) "
                f"must equal mel.hop_length ({self.mel.hop_length})"
            )

        expected_spec_channels = self.mel.n_fft // 2 + 1
        if self.posterior_encoder.in_channels is None:
            self.posterior_encoder.in_channels = expected_spec_channels
        elif self.posterior_encoder.in_channels != expected_spec_channels:
            raise ValueError(
                f"posterior_encoder.in_channels ({self.posterior_encoder.in_channels}) "
                f"must equal mel.n_fft // 2 + 1 ({expected_spec_channels})"
            )

        latent_channels = self.text_encoder.out_channels
        if latent_channels % 2 != 0:
            raise ValueError(
                f"text_encoder.out_channels ({latent_channels}) must be even for Flow coupling"
            )

        for name, hidden, heads in (
            ("text_encoder", self.text_encoder.hidden_channels, self.text_encoder.n_heads),
            ("flow", self.flow.hidden_channels, self.flow.n_heads),
            (
                "duration_predictor",
                self.duration_predictor.hidden_channels,
                self.duration_predictor.n_heads,
            ),
        ):
            if hidden % heads != 0 or (hidden // heads) % 2 != 0:
                raise ValueError(
                    f"{name}.hidden_channels ({hidden}) must be divisible by "
                    f"{name}.n_heads ({heads}) with an even head_dim for RoPE"
                )

        self.duration_predictor.in_channels = self.text_encoder.hidden_channels
        self.posterior_encoder.out_channels = latent_channels
        self.flow.channels = latent_channels
        self.generator.latent_dim = latent_channels
        self.speaker_encoder.input_channels = self.posterior_encoder.in_channels

        for sub_config in (
            self.text_encoder,
            self.posterior_encoder,
            self.flow,
            self.duration_predictor,
            self.generator,
        ):
            sub_config.speaker_channels = self.speaker_encoder.output_channels


def tiny_24k_config(*, num_speakers: int = 16, n_vocab: int = 512) -> VITSConfig:
    """Construct the primary desktop-target ``tiny-24k`` acoustic model configuration."""
    return VITSConfig(
        mel=MelConfig(
            sample_rate=24000,
            n_fft=1024,
            win_length=1024,
            hop_length=256,
            n_mels=128,
            f_min=40.0,
            f_max=12000.0,
        ),
        text_encoder=TextEncoderConfig(
            n_vocab=n_vocab,
            out_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=12,
            dropout=0.1,
            bert_channels=256,
            speaker_conditioning_layer=8,
            speaker_channels=512,
        ),
        posterior_encoder=PosteriorEncoderConfig(
            in_channels=513,
            out_channels=192,
            hidden_channels=192,
            kernel_size=5,
            dilation_rate=1,
            n_layers=16,
            speaker_channels=512,
        ),
        flow=FlowConfig(
            channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=6,
            n_flows=4,
            speaker_channels=512,
        ),
        duration_predictor=StochasticDurationPredictorConfig(
            in_channels=192,
            hidden_channels=128,
            filter_channels=512,
            n_heads=2,
            n_layers=2,
            dropout=0.1,
            speaker_channels=512,
            n_flows=2,
            n_post_flows=2,
        ),
        generator=GeneratorConfig(
            out_channels=1,
            latent_dim=192,
            channels=64,
            c_mults=[1, 2, 4, 8],
            strides=[2, 4, 4, 8],
            activation="snake",
            speaker_channels=512,
        ),
        speaker_encoder=SpeakerEncoderConfig(
            num_speakers=num_speakers,
            input_channels=513,
            output_channels=512,
        ),
        segment_size=32,
    )
