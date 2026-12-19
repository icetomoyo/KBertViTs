# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 3 tests (VITS half): weight_norm fusion, ONNX export, FP16, and ORT parity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch.nn.utils import parametrize

from kbertvits.export import (
    ParityResult,
    VITSInferenceExportWrapper,
    export_vits_onnx,
    strip_weight_norm,
    verify_onnx_parity,
)
from kbertvits.model import VITSConfig, VITSModel, tiny_24k_config


def _tiny_fast_config(*, num_speakers: int = 8, n_vocab: int = 64) -> VITSConfig:
    """Compact variant of tiny-24k for fast unit tests."""
    cfg = tiny_24k_config(num_speakers=num_speakers, n_vocab=n_vocab)
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.flow.n_layers = 2
    cfg.flow.n_flows = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.resolve_dimensions()
    return cfg


def _count_parametrized_modules(module: torch.nn.Module) -> int:
    return sum(1 for m in module.modules() if parametrize.is_parametrized(m))


def test_strip_weight_norm_fuses_without_mutating_original() -> None:
    torch.manual_seed(101)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()

    before_count = _count_parametrized_modules(model)
    assert before_count > 0

    stripped = strip_weight_norm(model)

    assert _count_parametrized_modules(stripped) == 0
    assert _count_parametrized_modules(model) == before_count

    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, 11))
    phone_lengths = torch.tensor([11], dtype=torch.long)
    bert = torch.randn(1, 11, cfg.text_encoder.bert_channels)
    g = model.speaker_encoder.inference(speaker_id=torch.tensor([0], dtype=torch.long))

    audio_orig, _, _, dur_orig = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_embedding=g,
        noise_scale=0.0,
        length_scale=1.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    audio_fused, _, _, dur_fused = stripped.infer(
        phone,
        phone_lengths,
        bert,
        speaker_embedding=g,
        noise_scale=0.0,
        length_scale=1.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )

    assert torch.equal(dur_orig, dur_fused)
    assert torch.allclose(audio_orig, audio_fused, atol=1e-6)


def test_export_vits_onnx_fast_dynamic_axes_and_graph_hygiene(tmp_path: Path) -> None:
    torch.manual_seed(202)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()
    before_wn = _count_parametrized_modules(model)
    assert before_wn > 0

    # Wrapper itself should exclude training-only modules.
    wrapper = VITSInferenceExportWrapper(model)
    assert not hasattr(wrapper, "enc_q")
    assert not hasattr(wrapper, "speaker_encoder")
    assert _count_parametrized_modules(wrapper) == 0
    assert _count_parametrized_modules(model) == before_wn

    onnx_path = tmp_path / "vits_fast.onnx"
    exported = export_vits_onnx(model, onnx_path, opset=18)

    assert exported == onnx_path
    assert onnx_path.is_file()
    # Keep a single self-contained ONNX file (no stray external .data file).
    assert not (tmp_path / "vits_fast.onnx.data").exists()
    # Original model must remain untouched.
    assert _count_parametrized_modules(model) == before_wn

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    opsets = {op.domain: op.version for op in proto.opset_import}
    assert opsets.get("") == 18

    input_names = [inp.name for inp in proto.graph.input]
    output_names = [out.name for out in proto.graph.output]
    assert input_names == [
        "phone",
        "phone_lengths",
        "bert",
        "speaker_embedding",
        "noise_scale",
        "length_scale",
        "noise_scale_w",
        "sdp_ratio",
    ]
    assert output_names == ["audio", "durations"]

    init_names = [init.name for init in proto.graph.initializer]
    op_types = {node.op_type for node in proto.graph.node}
    assert not any("enc_q" in name for name in init_names)
    assert not any("speaker_encoder" in name or "reference_encoder" in name for name in init_names)
    assert not any(
        "post_encoder" in name or "post_flows" in name or "post_pre" in name
        for name in init_names
    )
    assert not any(
        "parametrizations" in name or "weight_g" in name or "weight_v" in name
        for name in init_names
    )
    assert "WeightNorm" not in op_types
    assert "If" not in op_types

    # Deterministic parity across multiple distinct phoneme lengths (dynamic T_phone).
    parity = verify_onnx_parity(model, onnx_path, atol=1e-4, phone_lengths_to_test=(17, 41))
    assert isinstance(parity, ParityResult)
    assert parity.passed is True
    assert parity.max_abs_diff < 1e-4
    assert parity.mean_abs_diff < 1e-4
    assert parity.checked_lengths == (17, 41)

    # Parity gate must reject impossible tolerance.
    with pytest.raises(AssertionError, match="ONNX parity failed"):
        verify_onnx_parity(model, onnx_path, atol=0.0, phone_lengths_to_test=(11,))

    # Dynamic batch size B=2 with ragged lengths.
    batch_parity = verify_onnx_parity(
        model, onnx_path, atol=1e-4, phone_lengths_to_test=(13, 29), batch_size=2
    )
    assert batch_parity.passed is True
    assert batch_parity.max_abs_diff < 1e-4

    # Runtime stochastic & speed controls work in ORT without re-export.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    try:
        t_phone = 19
        outputs = session.run(
            None,
            {
                "phone": np.ones((2, t_phone), dtype=np.int64),
                "phone_lengths": np.array([t_phone, 12], dtype=np.int64),
                "bert": np.zeros((2, t_phone, cfg.text_encoder.bert_channels), dtype=np.float32),
                "speaker_embedding": np.zeros(
                    (2, cfg.speaker_encoder.output_channels, 1), dtype=np.float32
                ),
                "noise_scale": np.array([0.667], dtype=np.float32),
                "length_scale": np.array([1.15], dtype=np.float32),
                "noise_scale_w": np.array([0.8], dtype=np.float32),
                "sdp_ratio": np.array([0.5], dtype=np.float32),
            },
        )
        audio, durations = outputs
        t_mel = int(durations.sum(axis=(1, 2)).max())
        assert durations.shape == (2, 1, t_phone)
        assert audio.shape == (2, 1, t_mel * cfg.mel.hop_length)
        assert np.isfinite(audio).all()
        assert np.isfinite(durations).all()
        assert np.all(durations[1, 0, 12:] == 0)
    finally:
        del session


def test_export_vits_onnx_fp16_produces_finite_audio(tmp_path: Path) -> None:
    torch.manual_seed(303)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()

    fp32_path = export_vits_onnx(model, tmp_path / "vits_fp32.onnx", opset=18, fp16=False)
    fp16_path = export_vits_onnx(model, tmp_path / "vits_fp16.onnx", opset=18, fp16=True)

    assert fp16_path.is_file()
    assert not (tmp_path / "vits_fp16.onnx.data").exists()
    onnx.checker.check_model(str(fp16_path))
    assert fp16_path.stat().st_size < fp32_path.stat().st_size

    session = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    try:
        rng = np.random.default_rng(7)
        for t_phone in (11, 23):
            audio, durations = session.run(
                None,
                {
                    "phone": rng.integers(
                        0, cfg.text_encoder.n_vocab, size=(1, t_phone), dtype=np.int64
                    ),
                    "phone_lengths": np.array([t_phone], dtype=np.int64),
                    "bert": rng.standard_normal(
                        (1, t_phone, cfg.text_encoder.bert_channels)
                    ).astype(np.float32),
                    "speaker_embedding": rng.standard_normal(
                        (1, cfg.speaker_encoder.output_channels, 1)
                    ).astype(np.float32),
                    "noise_scale": np.array([0.0], dtype=np.float32),
                    "length_scale": np.array([1.0], dtype=np.float32),
                    "noise_scale_w": np.array([0.0], dtype=np.float32),
                    "sdp_ratio": np.array([0.0], dtype=np.float32),
                },
            )
            t_mel = int(durations.sum(axis=(1, 2)).max())
            assert audio.shape == (1, 1, t_mel * cfg.mel.hop_length)
            assert np.isfinite(audio).all()
            assert np.isfinite(durations).all()
    finally:
        del session


def test_export_vits_onnx_full_tiny_24k_parity(tmp_path: Path) -> None:
    torch.manual_seed(404)
    cfg = tiny_24k_config(num_speakers=8, n_vocab=64)
    model = VITSModel(cfg).eval()
    before_wn = _count_parametrized_modules(model)

    onnx_path = export_vits_onnx(model, tmp_path / "tiny_24k_infer.onnx", opset=18)
    assert onnx_path.is_file()
    assert not (tmp_path / "tiny_24k_infer.onnx.data").exists()
    assert _count_parametrized_modules(model) == before_wn

    parity = verify_onnx_parity(model, onnx_path, atol=1e-4, phone_lengths_to_test=(17, 41))
    assert parity.passed is True
    assert parity.max_abs_diff < 1e-4
    assert parity.checked_lengths == (17, 41)

    batch_parity = verify_onnx_parity(
        model, onnx_path, atol=1e-4, phone_lengths_to_test=(15,), batch_size=2
    )
    assert batch_parity.passed is True
    assert batch_parity.max_abs_diff < 1e-4


def test_export_import_graph_never_loads_align_or_forbidden_libs(tmp_path: Path) -> None:
    out_file = tmp_path / "clean_check.onnx"
    script = f"""
import sys
import torch
from kbertvits.model import VITSModel, tiny_24k_config
from kbertvits.export import export_vits_onnx, verify_onnx_parity

cfg = tiny_24k_config(num_speakers=4, n_vocab=32)
cfg.text_encoder.n_layers = 1
cfg.text_encoder.speaker_conditioning_layer = 0
cfg.flow.n_layers = 1
cfg.flow.n_flows = 1
cfg.duration_predictor.n_layers = 1
cfg.duration_predictor.n_flows = 1
cfg.duration_predictor.n_post_flows = 1
cfg.resolve_dimensions()

model = VITSModel(cfg).eval()
path = export_vits_onnx(model, {str(out_file)!r}, opset=18)
res = verify_onnx_parity(model, path, atol=1e-4, phone_lengths_to_test=(9,))
assert res.passed

forbidden = ("kbertvits.align", "monotonic_align", "torchaudio", "av", "torchcodec")
loaded = [
    name
    for name in sys.modules
    if any(name == pkg or name.startswith(pkg + ".") for pkg in forbidden)
]
assert not loaded, f"Forbidden modules loaded during export: {{loaded}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
