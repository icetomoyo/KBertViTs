# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thin CLI for exporting KBertViTs model directories, verifying parity, and benchmarking."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from kbertvits.model import VITSConfig, VITSModel, tiny_24k_config

from .bundle import benchmark_onnx, export_model_dir
from .vits_onnx import verify_onnx_parity


def _resolve_cli_providers(provider_arg: str) -> tuple[str, ...]:
    key = provider_arg.strip().lower()
    if key == "cpu":
        return ("CPUExecutionProvider",)
    if key in ("dml", "directml", "auto"):
        return ("DmlExecutionProvider", "CPUExecutionProvider")
    return (provider_arg.strip(),)


def _load_model_and_speakers(
    checkpoint: str | None,
) -> tuple[VITSModel, dict[str, list[float]] | None]:
    if checkpoint is None:
        return VITSModel(tiny_24k_config()).eval(), None

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and ("generator" in raw or "ema_generator" in raw):
        from kbertvits.train.trainer import load_checkpoint_for_export

        return load_checkpoint_for_export(ckpt_path, use_ema=True)

    config: VITSConfig = tiny_24k_config()
    if isinstance(raw, dict):
        if "model" in raw and isinstance(raw["model"], dict):
            state_dict = raw["model"]
        elif "state_dict" in raw and isinstance(raw["state_dict"], dict):
            state_dict = raw["state_dict"]
        else:
            state_dict = raw
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(raw).__name__}")

    model = VITSModel(config)
    model.load_state_dict(state_dict, strict=True)
    return model.eval(), None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kbertvits.export",
        description="Export KBertViTs ONNX model directory, verify parity, and benchmark RTF.",
    )
    parser.add_argument("--out", required=True, help="Output model directory path.")
    parser.add_argument("--checkpoint", default=None, help="Optional VITS PyTorch checkpoint path.")
    parser.add_argument(
        "--bert",
        default=None,
        help="Optional local ModernBERT directory or HuggingFace model ID to export.",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version (default: 18).")
    parser.add_argument("--fp16", action="store_true", help="Store ONNX weights in FP16 (FP32 compute).")
    parser.add_argument(
        "--quant",
        choices=("fp32", "fp16", "int8-hybrid"),
        default=None,
        help="Weight compression mode: fp32, fp16, or int8-hybrid (Transformers INT8 + vocoder FP16).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run deterministic PyTorch vs ONNX Runtime numerical parity verification.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Override parity max_abs_diff tolerance (default: 1e-4 for FP32).",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run ONNX Runtime RTF and peak memory benchmark on exported model dir.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Benchmark timed runs (default: 5).")
    parser.add_argument(
        "--warmup", type=int, default=2, help="Benchmark warmup runs (default: 2)."
    )
    parser.add_argument(
        "--phone-len", type=int, default=64, help="Benchmark phoneme length (default: 64)."
    )
    parser.add_argument(
        "--seq-len", type=int, default=32, help="Benchmark ModernBERT token length (default: 32)."
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=1.0,
        help="Duration length_scale during benchmark (default: 1.0).",
    )
    parser.add_argument(
        "--provider",
        default="cpu",
        help="Execution provider: cpu, dml, auto, or explicit ORT provider name (default: cpu).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional ORT intra_op_num_threads override.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    effective_quant = args.quant if args.quant is not None else ("fp16" if args.fp16 else "fp32")
    model, speakers = _load_model_and_speakers(args.checkpoint)
    out_dir = export_model_dir(
        model,
        args.out,
        bert_model_or_path=args.bert,
        speakers=speakers,
        opset=args.opset,
        fp16=effective_quant == "fp16",
        quant=effective_quant,
    )

    vits_path = out_dir / "vits_infer.onnx"
    bert_path = out_dir / "modernbert.onnx"
    report: dict[str, Any] = {
        "model_dir": str(out_dir),
        "vits_onnx": str(vits_path),
        "vits_size_mb": round(vits_path.stat().st_size / (1024.0 * 1024.0), 3),
        "modernbert_onnx": str(bert_path) if bert_path.is_file() else None,
        "fp16": bool(effective_quant == "fp16"),
        "quant": effective_quant,
        "opset": int(args.opset),
    }

    if args.verify:
        default_atol = {"fp32": 1e-4, "fp16": 2e-2, "int8-hybrid": 0.5}[effective_quant]
        atol = args.atol if args.atol is not None else default_atol
        drift = 2 if effective_quant == "int8-hybrid" else 0
        parity = verify_onnx_parity(model, vits_path, atol=atol, allow_duration_drift_frames=drift)
        parity_dict = dataclasses.asdict(parity)
        parity_dict["checked_lengths"] = list(parity.checked_lengths)
        report["parity"] = parity_dict

    if args.bench:
        bench = benchmark_onnx(
            out_dir,
            providers=_resolve_cli_providers(args.provider),
            runs=args.runs,
            warmup=args.warmup,
            phone_len=args.phone_len,
            seq_len=args.seq_len,
            intra_op_num_threads=args.threads,
            length_scale=args.length_scale,
        )
        report["benchmark"] = bench.to_dict()

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Exported model directory: {out_dir} (vits={report['vits_size_mb']:.2f} MB)")
        if "parity" in report:
            p = report["parity"]
            print(
                f"Parity: passed={p['passed']} max_abs_diff={p['max_abs_diff']:.3e} "
                f"mean_abs_diff={p['mean_abs_diff']:.3e}"
            )
        if "benchmark" in report:
            b = report["benchmark"]
            print(
                f"Benchmark ({', '.join(b['providers'])}): "
                f"RTF={b['rtf']:.4f} mean={b['mean_infer_sec'] * 1000:.1f}ms "
                f"p95={b['p95_infer_sec'] * 1000:.1f}ms audio={b['audio_seconds']:.2f}s "
                f"peak_rss={b['peak_memory_mb']:.1f}MB"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
