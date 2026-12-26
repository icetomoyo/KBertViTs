# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Compliant synthetic speech distillation, 15s teacher augmentation, and quality filtering."""

from .asr_scorer import AsrScoreSummary, canonicalize_asr_text, score_candidates_with_asr
from .augment import AugmentSummary, augment_voice_corpus, resolve_teacher_python
from .clone import CloneSummary, clone_voice
from .filter import (
    FilterSummary,
    SignalQuality,
    analyze_signal_quality,
    compute_cer,
    filter_synthetic_corpus,
)
from .prompts import (
    BILINGUAL_CLONE_PROMPTS,
    MULTISENTENCE_PROSODY_PROMPTS,
    load_augmentation_prompts,
    load_prosody_prompts,
)

__all__ = [
    "BILINGUAL_CLONE_PROMPTS",
    "MULTISENTENCE_PROSODY_PROMPTS",
    "AsrScoreSummary",
    "AugmentSummary",
    "CloneSummary",
    "FilterSummary",
    "SignalQuality",
    "analyze_signal_quality",
    "augment_voice_corpus",
    "canonicalize_asr_text",
    "clone_voice",
    "compute_cer",
    "filter_synthetic_corpus",
    "load_augmentation_prompts",
    "load_prosody_prompts",
    "resolve_teacher_python",
    "score_candidates_with_asr",
]
