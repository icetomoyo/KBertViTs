# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ONNX export, model directory packaging, parity verification, and RTF benchmarking."""

from __future__ import annotations

from .bundle import G2P_SPEC_VERSION, BenchmarkResult, benchmark_onnx, export_model_dir
from .modernbert_onnx import (
    MODERNBERT_ONNX_INPUT_NAMES,
    MODERNBERT_ONNX_OUTPUT_NAMES,
    export_modernbert_onnx,
)
from .vits_onnx import (
    VITS_ONNX_INPUT_NAMES,
    VITS_ONNX_OUTPUT_NAMES,
    ParityResult,
    VITSInferenceExportWrapper,
    export_vits_onnx,
    strip_weight_norm,
    verify_onnx_parity,
)

__all__ = [
    "G2P_SPEC_VERSION",
    "MODERNBERT_ONNX_INPUT_NAMES",
    "MODERNBERT_ONNX_OUTPUT_NAMES",
    "VITS_ONNX_INPUT_NAMES",
    "VITS_ONNX_OUTPUT_NAMES",
    "BenchmarkResult",
    "ParityResult",
    "VITSInferenceExportWrapper",
    "benchmark_onnx",
    "export_model_dir",
    "export_modernbert_onnx",
    "export_vits_onnx",
    "strip_weight_norm",
    "verify_onnx_parity",
]
