# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Acoustic model backbone (ONNX-exportable inference + modular training components)."""

from .config import PosteriorEncoderConfig, VITSConfig, tiny_24k_config
from .discriminator import (
    Discriminator,
    DiscriminatorP,
    DiscriminatorR,
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
)
from .duration_predictor import (
    DurationPredictor,
    DurationPredictorConfig,
    MixedDurationPredictor,
    StochasticDurationPredictor,
    StochasticDurationPredictorConfig,
    duration_loss,
    stochastic_duration_loss,
)
from .flow import Flow, FlowConfig, ResidualCouplingLayer
from .generator import Generator, GeneratorConfig
from .loss import (
    MultiScaleMelSpectrogramLoss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from .masking import normalize_sequence_mask, sequence_mask
from .model import VITSModel
from .posterior_encoder import PosteriorEncoder
from .prior import alignment_from_durations, durations_from_alignment, expand_prior
from .segment_sampler import sample_segments, slice_segments
from .speaker_encoder import ReferenceEncoder, SpeakerEncoder, SpeakerEncoderConfig
from .spectral import (
    LinearSpectrogram,
    LogMelSpectrogram,
    MelConfig,
    SpecExtractor,
    build_mel_filterbank,
    compress_spectrogram,
)
from .stable_audio import OobleckDecoder, OobleckDecoderConfig, SnakeBeta
from .text_encoder import TextEncoder, TextEncoderConfig
from .transformer import Transformer, TransformerConfig
from .wavenet import WaveNet, WaveNetConfig

__all__ = [
    "Discriminator",
    "DiscriminatorP",
    "DiscriminatorR",
    "DurationPredictor",
    "DurationPredictorConfig",
    "Flow",
    "FlowConfig",
    "Generator",
    "GeneratorConfig",
    "LinearSpectrogram",
    "LogMelSpectrogram",
    "MelConfig",
    "MixedDurationPredictor",
    "MultiPeriodDiscriminator",
    "MultiResolutionDiscriminator",
    "MultiScaleMelSpectrogramLoss",
    "OobleckDecoder",
    "OobleckDecoderConfig",
    "PosteriorEncoder",
    "PosteriorEncoderConfig",
    "ReferenceEncoder",
    "ResidualCouplingLayer",
    "SnakeBeta",
    "SpeakerEncoder",
    "SpeakerEncoderConfig",
    "SpecExtractor",
    "StochasticDurationPredictor",
    "StochasticDurationPredictorConfig",
    "TextEncoder",
    "TextEncoderConfig",
    "Transformer",
    "TransformerConfig",
    "VITSConfig",
    "VITSModel",
    "WaveNet",
    "WaveNetConfig",
    "alignment_from_durations",
    "build_mel_filterbank",
    "compress_spectrogram",
    "discriminator_loss",
    "duration_loss",
    "durations_from_alignment",
    "expand_prior",
    "feature_loss",
    "generator_loss",
    "kl_loss",
    "normalize_sequence_mask",
    "sample_segments",
    "sequence_mask",
    "slice_segments",
    "stochastic_duration_loss",
    "tiny_24k_config",
]
