# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 3 tests (Bundle & Benchmark): ModernBERT export, model dir, RTF bench, CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from kbertvits.export import (
    BenchmarkResult,
    benchmark_onnx,
    export_model_dir,
    export_modernbert_onnx,
    verify_onnx_parity,
)
from kbertvits.model import VITSConfig, VITSModel, tiny_24k_config


def _tiny_fast_config(*, num_speakers: int = 8, n_vocab: int = 64) -> VITSConfig:
    """Compact variant of tiny-24k for fast offline bundle tests."""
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


@dataclass
class _StubEncoderOutput:
    last_hidden_state: Tensor


class _StubModernBert(nn.Module):
    """Lightweight offline stand-in matching ModernBERT input/output contract."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 256,
        *,
        return_object: bool = True,
    ) -> None:
        super().__init__()
        self.return_object = return_object
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor | _StubEncoderOutput:
        x = self.embed(input_ids)
        x = self.proj(torch.nn.functional.gelu(self.norm(x)))
        mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        hidden = x * mask
        if self.return_object:
            return _StubEncoderOutput(last_hidden_state=hidden)
        return hidden


def _count_parametrized_modules(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if parametrize.is_parametrized(m))


@pytest.mark.parametrize("return_object", [True, False])
def test_export_modernbert_onnx_stub_dynamic_shapes_and_parity(
    tmp_path: Path, return_object: bool
) -> None:
    torch.manual_seed(11)
    stub = _StubModernBert(vocab_size=64, hidden_size=256, return_object=return_object).eval()
    src_tok = tmp_path / "src_tokenizer.json"
    src_tok.write_text(json.dumps({"version": "1.0", "model": {"type": "BPE"}}), encoding="utf-8")

    out_dir = tmp_path / f"bert_out_{return_object}"
    onnx_path = export_modernbert_onnx(stub, out_dir, opset=18, tokenizer_json=src_tok)

    assert onnx_path == out_dir / "modernbert.onnx"
    assert onnx_path.is_file()
    assert not (out_dir / "modernbert.onnx.data").exists()
    assert (out_dir / "tokenizer.json").is_file()

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    assert [inp.name for inp in proto.graph.input] == ["input_ids", "attention_mask"]
    assert [out.name for out in proto.graph.output] == ["last_hidden_state"]

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    try:
        rng = np.random.default_rng(123)
        for batch, seq_len in ((1, 7), (2, 23)):
            ids = rng.integers(0, 64, size=(batch, seq_len), dtype=np.int64)
            mask = np.ones((batch, seq_len), dtype=np.int64)
            if batch > 1:
                mask[1, seq_len // 2 :] = 0

            with torch.no_grad():
                pt_out = stub(torch.from_numpy(ids), torch.from_numpy(mask))
                pt_hidden = (
                    pt_out.last_hidden_state if hasattr(pt_out, "last_hidden_state") else pt_out
                ).numpy()

            (ort_hidden,) = session.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": mask},
            )
            assert ort_hidden.shape == (batch, seq_len, 256)
            assert ort_hidden.dtype == np.float32
            assert np.isfinite(ort_hidden).all()
            assert float(np.max(np.abs(pt_hidden - ort_hidden))) < 1e-5
    finally:
        del session


def test_export_modernbert_onnx_fp16(tmp_path: Path) -> None:
    torch.manual_seed(17)
    stub = _StubModernBert(vocab_size=64, hidden_size=256).eval()

    fp32_path = export_modernbert_onnx(stub, tmp_path / "fp32", opset=18, fp16=False)
    fp16_path = export_modernbert_onnx(stub, tmp_path / "fp16", opset=18, fp16=True)

    onnx.checker.check_model(str(fp16_path))
    assert fp16_path.stat().st_size < fp32_path.stat().st_size

    session = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    try:
        ids = np.ones((1, 12), dtype=np.int64)
        mask = np.ones((1, 12), dtype=np.int64)
        (hidden,) = session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})
        assert hidden.shape == (1, 12, 256)
        assert hidden.dtype == np.float32
        assert np.isfinite(hidden).all()
    finally:
        del session


def test_export_vits_fp16_preserves_rope_durations_and_parity(tmp_path: Path) -> None:
    """Regression: FP16 export must compress weights without overflowing RoPE theta=1e6."""
    torch.manual_seed(31)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()

    fp32_dir = export_model_dir(model, tmp_path / "vits_fp32", fp16=False)
    fp16_dir = export_model_dir(model, tmp_path / "vits_fp16", fp16=True)

    fp32_path = fp32_dir / "vits_infer.onnx"
    fp16_path = fp16_dir / "vits_infer.onnx"
    assert fp16_path.stat().st_size < fp32_path.stat().st_size * 0.65

    parity = verify_onnx_parity(model, fp16_path, atol=2e-2)
    assert parity.passed
    assert parity.max_abs_diff < 2e-2


def test_export_vits_int8_hybrid_shrinks_below_fp16_and_preserves_parity(tmp_path: Path) -> None:
    """Hybrid INT8 (Transformers INT8 + vocoder FP16) shrinks size further while preserving parity."""
    torch.manual_seed(37)
    cfg = _tiny_fast_config()
    cfg.generator.activation = "snake"
    model = VITSModel(cfg).eval()

    fp16_dir = export_model_dir(model, tmp_path / "vits_fp16", quant="fp16")
    int8_dir = export_model_dir(model, tmp_path / "vits_int8", quant="int8-hybrid")

    fp16_path = fp16_dir / "vits_infer.onnx"
    int8_path = int8_dir / "vits_infer.onnx"
    # Tiny test config shrinks enc_p/flow to 2 layers while keeping dec full-size FP16 (~0.70x).
    assert int8_path.stat().st_size < fp16_path.stat().st_size * 0.75

    parity = verify_onnx_parity(model, int8_path, atol=5e-2)
    assert parity.passed
    assert parity.max_abs_diff < 5e-2


def test_export_vits_vocos_fp16_and_int8_hybrid_parity(tmp_path: Path) -> None:
    """Vocos iSTFT decoder exports cleanly to ONNX Opset 18 in FP16 & int8-hybrid with dynamic lengths."""
    torch.manual_seed(43)
    cfg = _tiny_fast_config()
    cfg.generator.vocoder_type = "vocos"
    cfg.generator.vocos_dim = 64
    cfg.generator.vocos_intermediate_dim = 192
    cfg.generator.vocos_num_layers = 2
    cfg.resolve_dimensions()
    model = VITSModel(cfg).eval()

    fp16_dir = export_model_dir(model, tmp_path / "vocos_fp16", quant="fp16")
    int8_dir = export_model_dir(model, tmp_path / "vocos_int8", quant="int8-hybrid")

    fp16_parity = verify_onnx_parity(model, fp16_dir / "vits_infer.onnx", atol=2e-2)
    assert fp16_parity.passed
    int8_parity = verify_onnx_parity(
        model, int8_dir / "vits_infer.onnx", atol=5e-2, allow_duration_drift_frames=2
    )
    assert int8_parity.passed

    # Regression: int8-hybrid must NEVER quantize VocosDecoder linear layers (incl. head.proj)
    # even when TorchScript exports them as anonymous `onnx::MatMul_*` initializers.
    int8_proto = onnx.load(str(int8_dir / "vits_infer.onnx"))
    int8_init_names = {
        init.name for init in int8_proto.graph.initializer if init.data_type == onnx.TensorProto.INT8
    }
    dequant_out_to_int8: dict[str, str] = {}
    cast_out_to_in: dict[str, str] = {}
    for node in int8_proto.graph.node:
        if node.op_type == "Cast" and node.input and node.input[0] in int8_init_names:
            cast_out_to_in[node.output[0]] = node.input[0]
        elif node.op_type == "Mul" and node.input and node.input[0] in cast_out_to_in:
            dequant_out_to_int8[node.output[0]] = cast_out_to_in[node.input[0]]
    dec_int8_leaks = [
        (node.name, inp)
        for node in int8_proto.graph.node
        if "/dec/" in f"/{node.name.lstrip('/')}"
        for inp in node.input
        if inp in int8_init_names or inp in dequant_out_to_int8
    ]
    assert not dec_int8_leaks, f"Vocoder nodes unexpectedly consumed INT8 weights: {dec_int8_leaks}"
    assert int8_init_names, "Expected non-vocoder encoder/flow weights to be INT8 quantized"


def test_export_model_dir_writes_flat_bundle_and_validates_speakers(tmp_path: Path) -> None:
    torch.manual_seed(29)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()
    before_wn = _count_parametrized_modules(model)
    stub = _StubModernBert(vocab_size=64, hidden_size=cfg.text_encoder.bert_channels).eval()

    src_tok = tmp_path / "tokenizer.json"
    src_tok.write_text(json.dumps({"version": "1.0", "model": {"type": "BPE"}}), encoding="utf-8")

    bundle_dir = tmp_path / "model_bundle"
    returned = export_model_dir(
        model,
        bundle_dir,
        bert_model_or_path=stub,
        opset=18,
        fp16=False,
        tokenizer_json=src_tok,
    )

    assert returned == bundle_dir
    assert _count_parametrized_modules(model) == before_wn

    expected_files = {
        "config.json",
        "vits_infer.onnx",
        "modernbert.onnx",
        "tokenizer.json",
        "speakers.json",
    }
    actual_files = {p.name for p in bundle_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files

    config_data = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert config_data["sample_rate"] == 24000
    assert config_data["hop_length"] == 256
    assert config_data["bert_channels"] == 256
    assert config_data["speaker_channels"] == 512
    assert config_data["n_vocab"] == cfg.text_encoder.n_vocab
    assert config_data["fp16"] is False
    assert config_data["opset"] == 18
    assert config_data["g2p_spec_version"] == "zh_en_v1"

    speakers_data = json.loads((bundle_dir / "speakers.json").read_text(encoding="utf-8"))
    assert "default" in speakers_data
    expected_emb = model.speaker_encoder.embedding.weight[0].detach().cpu().float().numpy()
    actual_emb = np.asarray(speakers_data["default"], dtype=np.float32)
    assert actual_emb.shape == (512,)
    assert np.allclose(actual_emb, expected_emb, atol=1e-6)

    onnx.checker.check_model(str(bundle_dir / "vits_infer.onnx"))
    onnx.checker.check_model(str(bundle_dir / "modernbert.onnx"))
    parity = verify_onnx_parity(model, bundle_dir / "vits_infer.onnx", atol=1e-4)
    assert parity.passed is True
    assert parity.max_abs_diff < 1e-4

    # Custom speakers support and dimension validation
    custom_dir = tmp_path / "custom_speakers"
    custom_speakers = {
        "alice": [0.25] * 512,
        "bob": [-0.5] * 512,
    }
    export_model_dir(model, custom_dir, speakers=custom_speakers)
    loaded_speakers = json.loads((custom_dir / "speakers.json").read_text(encoding="utf-8"))
    assert set(loaded_speakers.keys()) == {"alice", "bob"}
    assert loaded_speakers["alice"] == [0.25] * 512

    bad_speakers = {"alice": [0.1, 0.2]}
    with pytest.raises(ValueError, match="speaker"):
        export_model_dir(model, tmp_path / "bad_speakers", speakers=bad_speakers)


def test_export_modernbert_onnx_from_local_hf_modernbert_dir(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(31)

    src_dir = tmp_path / "hf_modernbert"
    cfg = transformers.ModernBertConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        cls_token_id=2,
        sep_token_id=1,
        reference_compile=False,
    )
    hf_model = transformers.ModernBertModel(cfg).eval()
    hf_model.save_pretrained(src_dir)
    (src_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE"}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "exported_hf_modernbert"
    onnx_path = export_modernbert_onnx(src_dir, out_dir, opset=18)

    assert onnx_path == out_dir / "modernbert.onnx"
    assert onnx_path.is_file()
    assert (out_dir / "tokenizer.json").is_file()
    onnx.checker.check_model(str(onnx_path))

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    try:
        rng = np.random.default_rng(77)
        for batch, seq_len in ((1, 11), (2, 23)):
            ids = rng.integers(1, 64, size=(batch, seq_len), dtype=np.int64)
            mask = np.ones((batch, seq_len), dtype=np.int64)
            if batch > 1:
                mask[1, seq_len // 2 :] = 0

            with torch.no_grad():
                pt_hidden = hf_model(
                    input_ids=torch.from_numpy(ids),
                    attention_mask=torch.from_numpy(mask),
                ).last_hidden_state.numpy()

            (ort_hidden,) = session.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": mask},
            )
            assert ort_hidden.shape == (batch, seq_len, 256)
            assert np.isfinite(ort_hidden).all()
            assert float(np.max(np.abs(pt_hidden - ort_hidden))) < 1e-4
    finally:
        del session


def test_benchmark_onnx_metrics_and_windows_cleanup(tmp_path: Path) -> None:
    torch.manual_seed(43)
    cfg = _tiny_fast_config()
    model = VITSModel(cfg).eval()
    stub = _StubModernBert(vocab_size=64, hidden_size=cfg.text_encoder.bert_channels).eval()

    # 1. With ModernBERT present
    full_dir = export_model_dir(model, tmp_path / "with_bert", bert_model_or_path=stub)
    res_full = benchmark_onnx(
        full_dir,
        providers=("CPUExecutionProvider",),
        runs=3,
        warmup=1,
        phone_len=24,
        seq_len=16,
    )
    assert isinstance(res_full, BenchmarkResult)
    assert "CPUExecutionProvider" in res_full.providers
    assert res_full.runs == 3
    assert res_full.mean_infer_sec > 0.0
    assert res_full.p95_infer_sec > 0.0
    assert res_full.audio_seconds > 0.0
    assert res_full.rtf > 0.0
    assert res_full.rtf == pytest.approx(res_full.mean_infer_sec / res_full.audio_seconds, rel=1e-6)
    assert res_full.peak_memory_mb > 0.0
    assert res_full.vits_mean_sec > 0.0
    assert res_full.bert_mean_sec is not None and res_full.bert_mean_sec > 0.0

    # 2. Without ModernBERT + provider fallback when unavailable provider requested
    vits_only_dir = export_model_dir(model, tmp_path / "vits_only")
    res_fallback = benchmark_onnx(
        vits_only_dir,
        providers=("UnavailableExecutionProvider",),
        runs=2,
        warmup=1,
        phone_len=20,
    )
    assert res_fallback.bert_mean_sec is None
    assert len(res_fallback.providers) >= 1
    assert res_fallback.rtf > 0.0
    assert res_fallback.peak_memory_mb > 0.0

    # Ensure ORT sessions were cleanly released (critical for Windows file locks).
    shutil.rmtree(full_dir)
    shutil.rmtree(vits_only_dir)
    assert not full_dir.exists()
    assert not vits_only_dir.exists()


def test_export_cli_default_tiny_24k_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_bundle"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kbertvits.export",
            "--out",
            str(out_dir),
            "--verify",
            "--bench",
            "--runs",
            "2",
            "--warmup",
            "1",
            "--phone-len",
            "32",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout)
    assert Path(payload["model_dir"]) == out_dir
    assert (out_dir / "vits_infer.onnx").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "speakers.json").is_file()

    assert payload["parity"]["passed"] is True
    assert payload["parity"]["max_abs_diff"] < 1e-4

    bench = payload["benchmark"]
    assert bench["rtf"] > 0.0
    assert bench["mean_infer_sec"] > 0.0
    assert bench["p95_infer_sec"] > 0.0
    assert bench["audio_seconds"] > 0.0
    assert bench["peak_memory_mb"] > 0.0
