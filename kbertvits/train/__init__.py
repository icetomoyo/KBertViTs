# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Training and fine-tuning pipelines (strictly governed by DATA_POLICY.md)."""

from __future__ import annotations

from .dataset import (
    BucketSampler,
    CachedSpeechDataset,
    collate_speech_batch,
    vits_config_from_dict,
)
from .manifest import (
    ALLOWED_LANGUAGES,
    ALLOWED_LICENSES,
    ALLOWED_PROVENANCE,
    ALLOWED_TEACHER_LICENSES,
    ComplianceError,
    ManifestRecord,
    ValidationSummary,
    find_blocked_keyword,
    resolve_audio_path,
    validate_manifest,
)
from .preprocess import (
    PreprocessSummary,
    align_bert_features,
    build_bert_text_and_spans,
    load_audio_mono,
    map_offsets_to_unit_groups,
    normalize_loudness,
    preprocess_dataset,
    run_g2p_batch,
    trim_leading_trailing_silence,
)
from .trainer import (
    ModelEMA,
    TrainConfig,
    TrainSummary,
    load_checkpoint_for_export,
    train_model,
)
from .voice_prep import (
    PrepareVoiceSummary,
    StripBaseSummary,
    detect_utterance_language,
    prepare_voice_manifest,
    strip_cfm_base_checkpoint,
)

__all__ = [
    "ALLOWED_LANGUAGES",
    "ALLOWED_LICENSES",
    "ALLOWED_PROVENANCE",
    "ALLOWED_TEACHER_LICENSES",
    "BucketSampler",
    "CachedSpeechDataset",
    "ComplianceError",
    "ManifestRecord",
    "ModelEMA",
    "PrepareVoiceSummary",
    "PreprocessSummary",
    "StripBaseSummary",
    "TrainConfig",
    "TrainSummary",
    "ValidationSummary",
    "align_bert_features",
    "build_bert_text_and_spans",
    "collate_speech_batch",
    "detect_utterance_language",
    "find_blocked_keyword",
    "load_audio_mono",
    "load_checkpoint_for_export",
    "map_offsets_to_unit_groups",
    "normalize_loudness",
    "prepare_voice_manifest",
    "preprocess_dataset",
    "resolve_audio_path",
    "run_g2p_batch",
    "strip_cfm_base_checkpoint",
    "train_model",
    "trim_leading_trailing_silence",
    "validate_manifest",
    "vits_config_from_dict",
]
