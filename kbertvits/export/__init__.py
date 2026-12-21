# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ONNX export, model directory packaging, parity verification, and RTF benchmarking."""

from __future__ import annotations

from .bundle import G2P_SPEC_VERSION, BenchmarkResult, benchmark_onnx, export_model_dir
from .cfm_onnx import (
    CFM_ENCODER_INPUT_NAMES,
    CFM_ENCODER_OUTPUT_NAMES,
    CFM_ESTIMATOR_INPUT_NAMES,
    CFM_ESTIMATOR_OUTPUT_NAMES,
    CFMEncoderExportWrapper,
    CFMEstimatorExportWrapper,
    CFMParityResult,
    export_cfm_encoder_onnx,
    export_cfm_estimator_onnx,
    export_cfm_model_dir,
    load_cfm_checkpoint_for_export,
    verify_cfm_onnx_parity,
)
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
    "CFM_ENCODER_INPUT_NAMES",
    "CFM_ENCODER_OUTPUT_NAMES",
    "CFM_ESTIMATOR_INPUT_NAMES",
    "CFM_ESTIMATOR_OUTPUT_NAMES",
    "G2P_SPEC_VERSION",
    "MODERNBERT_ONNX_INPUT_NAMES",
    "MODERNBERT_ONNX_OUTPUT_NAMES",
    "VITS_ONNX_INPUT_NAMES",
    "VITS_ONNX_OUTPUT_NAMES",
    "BenchmarkResult",
    "CFMEncoderExportWrapper",
    "CFMEstimatorExportWrapper",
    "CFMParityResult",
    "ParityResult",
    "VITSInferenceExportWrapper",
    "benchmark_onnx",
    "export_cfm_encoder_onnx",
    "export_cfm_estimator_onnx",
    "export_cfm_model_dir",
    "export_model_dir",
    "export_modernbert_onnx",
    "export_vits_onnx",
    "load_cfm_checkpoint_for_export",
    "strip_weight_norm",
    "verify_cfm_onnx_parity",
    "verify_onnx_parity",
]
