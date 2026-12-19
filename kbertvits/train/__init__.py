# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Training and fine-tuning pipelines (strictly governed by DATA_POLICY.md)."""

from __future__ import annotations

from .manifest import (
    ALLOWED_LANGUAGES,
    ALLOWED_LICENSES,
    ALLOWED_PROVENANCE,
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

__all__ = [
    "ALLOWED_LANGUAGES",
    "ALLOWED_LICENSES",
    "ALLOWED_PROVENANCE",
    "ComplianceError",
    "ManifestRecord",
    "PreprocessSummary",
    "ValidationSummary",
    "align_bert_features",
    "build_bert_text_and_spans",
    "find_blocked_keyword",
    "load_audio_mono",
    "map_offsets_to_unit_groups",
    "normalize_loudness",
    "preprocess_dataset",
    "resolve_audio_path",
    "run_g2p_batch",
    "trim_leading_trailing_silence",
    "validate_manifest",
]
