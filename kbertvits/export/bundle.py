# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Flat model directory export and desktop ONNX Runtime RTF/memory benchmark."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from torch import nn

from kbertvits.model.model import VITSModel

from .modernbert_onnx import MODERNBERT_ONNX_OUTPUT_NAMES, export_modernbert_onnx
from .vits_onnx import VITS_ONNX_OUTPUT_NAMES, export_vits_onnx

G2P_SPEC_VERSION = "zh_en_v1"


@dataclass(frozen=True)
class BenchmarkResult:
    """Summary of ONNX Runtime inference latency, RTF, and peak process memory."""

    providers: tuple[str, ...]
    runs: int
    warmup: int
    phone_len: int
    seq_len: int
    sample_rate: int
    mean_infer_sec: float
    p95_infer_sec: float
    audio_seconds: float
    rtf: float
    peak_memory_mb: float
    vits_mean_sec: float
    bert_mean_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["providers"] = list(self.providers)
        return data


def _extract_speakers(
    model: VITSModel,
    speakers: dict[str, list[float]] | None,
) -> dict[str, list[float]]:
    expected_dim = int(model.config.speaker_encoder.output_channels)
    if speakers is None:
        default_vec = (
            model.speaker_encoder.embedding.weight[0].detach().cpu().float().tolist()
        )
        return {"default": [float(v) for v in default_vec]}

    if not speakers:
        raise ValueError("speakers mapping must contain at least one speaker entry")

    normalized: dict[str, list[float]] = {}
    for name, vec in speakers.items():
        values = [float(v) for v in vec]
        if len(values) != expected_dim:
            raise ValueError(
                f"Invalid speaker embedding length for {name!r}: "
                f"expected {expected_dim}, got {len(values)}"
            )
        normalized[str(name)] = values
    return normalized


def export_model_dir(
    model: VITSModel,
    output_dir: str | Path,
    *,
    bert_model_or_path: nn.Module | str | Path | None = None,
    speakers: dict[str, list[float]] | None = None,
    opset: int = 18,
    fp16: bool = False,
    quant: str | None = None,
    tokenizer_json: str | Path | None = None,
) -> Path:
    """Export minimal flat desktop model directory for zero-Python runtime loading.

    Writes ``config.json``, ``vits_infer.onnx``, ``speakers.json``, and optionally
    ``modernbert.onnx`` + ``tokenizer.json``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_quant = quant if quant is not None else ("fp16" if fp16 else "fp32")
    speaker_map = _extract_speakers(model, speakers)
    export_vits_onnx(
        model, out_dir / "vits_infer.onnx", opset=opset, fp16=fp16, quant=effective_quant
    )

    if bert_model_or_path is not None:
        export_modernbert_onnx(
            bert_model_or_path,
            out_dir,
            opset=opset,
            fp16=fp16,
            quant=effective_quant,
            tokenizer_json=tokenizer_json,
        )
    elif tokenizer_json is not None:
        src_tok = Path(tokenizer_json)
        if not src_tok.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {src_tok}")
        dest_tok = out_dir / "tokenizer.json"
        if src_tok.resolve() != dest_tok.resolve():
            shutil.copy2(src_tok, dest_tok)

    cfg = model.config
    config_payload = {
        "sample_rate": int(cfg.mel.sample_rate),
        "hop_length": int(cfg.mel.hop_length),
        "bert_channels": int(cfg.text_encoder.bert_channels),
        "speaker_channels": int(cfg.speaker_encoder.output_channels),
        "n_vocab": int(cfg.text_encoder.n_vocab),
        "fp16": bool(effective_quant == "fp16"),
        "quant": effective_quant,
        "opset": int(opset),
        "g2p_spec_version": G2P_SPEC_VERSION,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "speakers.json").write_text(
        json.dumps(speaker_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def _resolve_providers(requested: Sequence[str]) -> list[str]:
    available = ort.get_available_providers()
    if not available:
        raise RuntimeError("No ONNX Runtime execution providers are available.")

    available_set = set(available)
    filtered = [str(p) for p in requested if str(p) in available_set]
    if filtered:
        return filtered
    if "CPUExecutionProvider" in available_set:
        return ["CPUExecutionProvider"]
    return [available[0]]


def _get_peak_memory_mb() -> float:
    """Return process peak RSS in MiB using OS APIs (stdlib-only)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        if usage > 0:
            return float(usage) / divisor
    except ImportError:
        pass

    import tracemalloc

    if not tracemalloc.is_tracing():
        tracemalloc.start()
    _, peak = tracemalloc.get_traced_memory()
    return float(max(peak, 1)) / (1024.0 * 1024.0)


def _load_speaker_embedding(
    model_dir: Path, speaker_channels: int, rng: np.random.Generator
) -> np.ndarray:
    speakers_path = model_dir / "speakers.json"
    if speakers_path.is_file():
        speakers_data = json.loads(speakers_path.read_text(encoding="utf-8"))
        if isinstance(speakers_data, dict) and speakers_data:
            vec = speakers_data.get("default") or next(iter(speakers_data.values()))
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape == (speaker_channels,):
                return arr.reshape(1, speaker_channels, 1)
    return rng.standard_normal((1, speaker_channels, 1)).astype(np.float32)


def benchmark_onnx(
    model_dir: str | Path,
    *,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    runs: int = 10,
    warmup: int = 2,
    phone_len: int = 64,
    seq_len: int = 32,
    intra_op_num_threads: int | None = None,
    length_scale: float = 1.0,
) -> BenchmarkResult:
    """Benchmark exported ONNX model directory latency, RTF, and peak RSS memory."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if phone_len < 1 or seq_len < 1:
        raise ValueError(f"phone_len and seq_len must be >= 1, got {phone_len}, {seq_len}")
    if length_scale <= 0:
        raise ValueError(f"length_scale must be > 0, got {length_scale}")

    dir_path = Path(model_dir)
    config_path = dir_path / "config.json"
    vits_path = dir_path / "vits_infer.onnx"
    bert_path = dir_path / "modernbert.onnx"

    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {dir_path}")
    if not vits_path.is_file():
        raise FileNotFoundError(f"vits_infer.onnx not found in {dir_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    sample_rate = int(config["sample_rate"])
    bert_channels = int(config["bert_channels"])
    speaker_channels = int(config["speaker_channels"])
    n_vocab = int(config["n_vocab"])

    active_providers = _resolve_providers(providers)
    sess_options = ort.SessionOptions()
    if intra_op_num_threads is not None:
        sess_options.intra_op_num_threads = int(intra_op_num_threads)

    rng = np.random.default_rng(42)
    phone = rng.integers(0, n_vocab, size=(1, phone_len), dtype=np.int64)
    phone_lengths = np.array([phone_len], dtype=np.int64)
    fallback_bert = rng.standard_normal((1, phone_len, bert_channels)).astype(np.float32)
    speaker_embedding = _load_speaker_embedding(dir_path, speaker_channels, rng)

    zero = np.array([0.0], dtype=np.float32)
    len_scale = np.array([float(length_scale)], dtype=np.float32)

    input_ids = np.ones((1, seq_len), dtype=np.int64)
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    align_idx = np.linspace(0, seq_len - 1, phone_len).astype(np.int64)

    vits_session: ort.InferenceSession | None = None
    bert_session: ort.InferenceSession | None = None

    try:
        vits_session = ort.InferenceSession(
            str(vits_path),
            sess_options=sess_options,
            providers=active_providers,
        )
        if bert_path.is_file():
            bert_session = ort.InferenceSession(
                str(bert_path),
                sess_options=sess_options,
                providers=active_providers,
            )

        effective_providers = tuple(vits_session.get_providers())

        def _run_once() -> tuple[float, float | None, float]:
            bert_elapsed: float | None = None
            bert_feat = fallback_bert

            if bert_session is not None:
                t0 = time.perf_counter()
                (hidden,) = bert_session.run(
                    list(MODERNBERT_ONNX_OUTPUT_NAMES),
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
                bert_elapsed = time.perf_counter() - t0
                if hidden.ndim == 3 and hidden.shape[-1] == bert_channels:
                    bert_feat = hidden[:, align_idx, :].astype(np.float32, copy=False)

            t1 = time.perf_counter()
            audio, _ = vits_session.run(
                list(VITS_ONNX_OUTPUT_NAMES),
                {
                    "phone": phone,
                    "phone_lengths": phone_lengths,
                    "bert": bert_feat,
                    "speaker_embedding": speaker_embedding,
                    "noise_scale": zero,
                    "length_scale": len_scale,
                    "noise_scale_w": zero,
                    "sdp_ratio": zero,
                },
            )
            vits_elapsed = time.perf_counter() - t1
            audio_sec = float(audio.shape[-1]) / float(sample_rate)
            return vits_elapsed, bert_elapsed, audio_sec

        for _ in range(warmup):
            _run_once()

        vits_times: list[float] = []
        bert_times: list[float] = []
        total_times: list[float] = []
        audio_secs: list[float] = []

        for _ in range(runs):
            v_sec, b_sec, a_sec = _run_once()
            vits_times.append(v_sec)
            if b_sec is not None:
                bert_times.append(b_sec)
            total_times.append(v_sec + (b_sec or 0.0))
            audio_secs.append(a_sec)

        peak_memory_mb = _get_peak_memory_mb()
    finally:
        vits_session = None
        bert_session = None

    mean_infer_sec = float(np.mean(total_times))
    p95_infer_sec = float(np.percentile(total_times, 95))
    audio_seconds = float(np.mean(audio_secs))
    if audio_seconds <= 0.0:
        raise RuntimeError("Generated audio duration was non-positive during benchmark.")
    rtf = mean_infer_sec / audio_seconds

    return BenchmarkResult(
        providers=effective_providers,
        runs=runs,
        warmup=warmup,
        phone_len=phone_len,
        seq_len=seq_len,
        sample_rate=sample_rate,
        mean_infer_sec=mean_infer_sec,
        p95_infer_sec=p95_infer_sec,
        audio_seconds=audio_seconds,
        rtf=rtf,
        peak_memory_mb=peak_memory_mb,
        vits_mean_sec=float(np.mean(vits_times)),
        bert_mean_sec=float(np.mean(bert_times)) if bert_times else None,
    )
