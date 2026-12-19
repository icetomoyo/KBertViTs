# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Acoustic model backbone (ONNX-exportable inference + modular training components)."""

from .config import PosteriorEncoderConfig, VITSConfig, tiny_24k_config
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
from .masking import normalize_sequence_mask, sequence_mask
from .model import VITSModel
from .prior import alignment_from_durations, durations_from_alignment, expand_prior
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

__all__ = [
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
    "OobleckDecoder",
    "OobleckDecoderConfig",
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
    "alignment_from_durations",
    "build_mel_filterbank",
    "compress_spectrogram",
    "duration_loss",
    "durations_from_alignment",
    "expand_prior",
    "normalize_sequence_mask",
    "sequence_mask",
    "stochastic_duration_loss",
    "tiny_24k_config",
]
