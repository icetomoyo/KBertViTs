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
from .cfm_onnx import (
    export_cfm_model_dir,
    load_cfm_checkpoint_for_export,
    verify_cfm_onnx_parity,
)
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
    parser.add_argument(
        "--hift",
        default=None,
        help="Path to Apache-2.0 Fun-CosyVoice3 hift.pt (required for v3 CFM checkpoints).",
    )
    parser.add_argument(
        "--speakers",
        default=None,
        help="Optional comma-separated list of speaker names to keep in speakers.json.",
    )
    parser.add_argument(
        "--default-voice",
        default=None,
        help="Optional default voice ID to store in config.json.",
    )
    parser.add_argument("--n-steps", type=int, default=10, help="Default v3 CFM ODE steps (default: 10).")
    parser.add_argument("--cfg-scale", type=float, default=0.7, help="Default v3 CFM CFG scale (default: 0.7).")
    parser.add_argument("--temperature", type=float, default=0.667, help="Default v3 CFM temperature (default: 0.667).")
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
    speaker_filter = (
        [s.strip() for s in args.speakers.split(",") if s.strip()] if args.speakers else None
    )

    is_cfm_ckpt = False
    if args.checkpoint is not None:
        raw_peek = torch.load(str(Path(args.checkpoint)), map_location="cpu", weights_only=True)
        is_cfm_ckpt = isinstance(raw_peek, dict) and raw_peek.get("format") == "kbertvits_cfm_v3"
        del raw_peek

    if is_cfm_ckpt:
        if not args.hift:
            parser.error("--hift <path/to/hift.pt> is required when exporting a v3 CFM checkpoint.")
        cfm_model, cfm_speakers = load_cfm_checkpoint_for_export(
            args.checkpoint, speaker_filter=speaker_filter, use_ema=True
        )
        out_dir = export_cfm_model_dir(
            cfm_model,
            args.out,
            hift_weights=args.hift,
            bert_model_or_path=args.bert,
            speakers=cfm_speakers,
            default_voice=args.default_voice,
            opset=args.opset,
            quant=effective_quant,
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
            temperature=args.temperature,
        )
        file_sizes = {
            name: round((out_dir / name).stat().st_size / (1024.0 * 1024.0), 3)
            for name in ("cfm_encoder.onnx", "cfm_estimator.onnx", "hift_vocoder.onnx", "modernbert.onnx")
            if (out_dir / name).is_file()
        }
        report = {
            "architecture": "cfm_hift_v3",
            "model_dir": str(out_dir),
            "voices": list(cfm_speakers.keys()),
            "file_sizes_mb": file_sizes,
            "total_onnx_mb": round(sum(file_sizes.values()), 3),
            "quant": effective_quant,
            "opset": int(args.opset),
        }
        if args.verify:
            max_l1 = args.atol if args.atol is not None else (0.02 if effective_quant == "fp32" else 0.15)
            parity = verify_cfm_onnx_parity(
                cfm_model,
                out_dir,
                n_steps=args.n_steps,
                cfg_scale=args.cfg_scale,
                temperature=args.temperature,
                max_mel_l1=max_l1,
            )
            report["parity"] = dataclasses.asdict(parity)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(
                f"Exported v3 CFM+HiFTNet model directory: {out_dir} "
                f"(total={report['total_onnx_mb']:.2f} MB, voices={report['voices']})"
            )
            for fname, sz in file_sizes.items():
                print(f"  - {fname}: {sz:.2f} MB")
            if "parity" in report:
                p = report["parity"]
                print(
                    f"CFM Parity: passed={p['passed']} mel_l1={p['mel_l1']:.4f} "
                    f"mel_max={p['mel_max_abs_diff']:.4f} dur_max={p['duration_max_diff']:.1f}"
                )
        return 0

    model, speakers = _load_model_and_speakers(args.checkpoint)
    if speaker_filter is not None and speakers is not None:
        speakers = {k: speakers[k] for k in speaker_filter if k in speakers}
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
        default_atol = {"fp32": 1e-4, "fp16": 5e-2, "int8-hybrid": 0.5}[effective_quant]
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
