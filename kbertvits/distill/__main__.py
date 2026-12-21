# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thin CLI for compliant synthetic distillation, ASR CER scoring, and 15s voice cloning.

Backwards compatible: running ``python -m kbertvits.distill --candidates ...`` without
a subcommand routes directly to ``filter``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from kbertvits.train.manifest import ComplianceError, resolve_audio_path

from .asr_scorer import score_candidates_with_asr
from .augment import (
    DEFAULT_ASR_MODEL,
    DEFAULT_TEACHER_LICENSE,
    DEFAULT_TEACHER_MODEL,
    augment_voice_corpus,
)
from .clone import DEFAULT_PREVIEW_TEXT, clone_voice
from .filter import filter_synthetic_corpus

_SUBCOMMANDS = frozenset({"filter", "score-asr", "augment", "clone"})


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--candidates", required=True, help="Input candidates JSONL path.")
    parser.add_argument("--out", required=True, help="Output compliant manifest.jsonl path.")
    parser.add_argument(
        "--teacher-model",
        required=True,
        help="Upstream open-source teacher model ID (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base).",
    )
    parser.add_argument(
        "--teacher-license",
        required=True,
        help="Teacher code/weights license (Apache-2.0 or MIT per DATA_POLICY.md §2.3.1).",
    )
    parser.add_argument(
        "--anti-distill-free",
        action="store_true",
        help="Confirm teacher license contains no anti-distillation / no-competing-model clause.",
    )
    parser.add_argument("--max-cer", type=float, default=0.02, help="Maximum allowed CER/WER.")
    parser.add_argument(
        "--min-speaker-sim",
        type=float,
        default=0.75,
        help="Minimum allowed speaker cosine similarity (when speaker_sim is present).",
    )
    parser.add_argument("--min-duration", type=float, default=0.3, help="Minimum audio seconds.")
    parser.add_argument("--max-duration", type=float, default=20.0, help="Maximum audio seconds.")
    parser.add_argument(
        "--max-clip-ratio",
        type=float,
        default=0.01,
        help="Maximum fraction of clipped samples (|x| >= 0.999).",
    )
    parser.add_argument("--min-rms", type=float, default=0.005, help="Minimum waveform RMS.")
    parser.add_argument(
        "--min-chars-per-sec",
        type=float,
        default=1.0,
        help="Minimum spoken units per second.",
    )
    parser.add_argument(
        "--max-chars-per-sec",
        type=float,
        default=12.0,
        help="Maximum spoken units per second.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kbertvits.distill",
        description=(
            "KBertViTs compliant open-teacher augmentation, zero-FFmpeg Whisper ASR scoring, "
            "synthetic corpus filtering, and 15s voice cloning."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # filter
    p_filter = sub.add_parser(
        "filter",
        help="Filter synthetic teacher candidates via signal quality, CER, and Best-of-K.",
    )
    _add_filter_args(p_filter)

    # score-asr
    p_asr = sub.add_parser(
        "score-asr",
        help="Transcribe candidate WAVs via zero-FFmpeg transformers Whisper (MIT) for CER gating.",
    )
    p_asr.add_argument("--candidates", required=True, help="Input candidates JSONL path.")
    p_asr.add_argument("--out", required=True, help="Output scored JSONL with asr_text.")
    p_asr.add_argument(
        "--asr-model",
        default=DEFAULT_ASR_MODEL,
        help=f"Whisper model ID or local dir (default: {DEFAULT_ASR_MODEL}).",
    )
    p_asr.add_argument("--device", default="auto", help="Device (auto / cuda / cpu).")
    p_asr.add_argument("--overwrite", action="store_true", help="Re-transcribe existing asr_text.")
    p_asr.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    # augment
    p_aug = sub.add_parser(
        "augment",
        help="Expand a 15s authorized reference clip via isolated open teacher + Whisper CER filter.",
    )
    p_aug.add_argument("--ref-audio", required=True, help="Clean 10-20s reference WAV path.")
    p_aug.add_argument(
        "--ref-text",
        default=None,
        help="Exact transcript of --ref-audio (falls back to sibling <stem>.txt).",
    )
    p_aug.add_argument("--speaker", required=True, help="Target voice / speaker ID.")
    p_aug.add_argument(
        "--consent",
        required=True,
        choices=("self", "licensed_actor"),
        help="Mandatory voice rights confirmation per DATA_POLICY.md.",
    )
    p_aug.add_argument("--out-dir", required=True, help="Working directory for augmented corpus.")
    p_aug.add_argument(
        "--teacher-model",
        default=DEFAULT_TEACHER_MODEL,
        help=f"Open-licensed Zero-Shot teacher model (default: {DEFAULT_TEACHER_MODEL}).",
    )
    p_aug.add_argument(
        "--teacher-license",
        default=DEFAULT_TEACHER_LICENSE,
        help=f"Teacher license (default: {DEFAULT_TEACHER_LICENSE}).",
    )
    p_aug.add_argument(
        "--teacher-python",
        default=None,
        help="Path to isolated teacher Python (default: auto-detect .venv-teacher).",
    )
    p_aug.add_argument(
        "--prompts-file",
        default=None,
        help="Optional custom .txt/.jsonl prompts file (default: built-in bilingual 150-prompt set).",
    )
    p_aug.add_argument("--count", type=int, default=120, help="Number of prompts to synthesize.")
    p_aug.add_argument(
        "--candidates-per-prompt",
        type=int,
        default=1,
        help="Synthesis takes per prompt for Best-of-K filtering (default: 1).",
    )
    p_aug.add_argument("--asr-model", default=DEFAULT_ASR_MODEL, help="Whisper ASR model.")
    p_aug.add_argument("--max-cer", type=float, default=0.10, help="Maximum allowed CER.")
    p_aug.add_argument(
        "--min-speaker-sim",
        type=float,
        default=0.65,
        help="Minimum allowed speaker cosine similarity when available.",
    )
    p_aug.add_argument(
        "--no-include-ref",
        action="store_true",
        help="Do not include the original human reference WAV in the output manifest.",
    )
    p_aug.add_argument("--device", default="auto", help="Device (auto / cuda:0 / cpu).")
    p_aug.add_argument("--dtype", default="bfloat16", help="Teacher dtype (bfloat16/float16/float32).")
    p_aug.add_argument("--overwrite", action="store_true", help="Re-synthesize existing WAVs.")
    p_aug.add_argument("--seed", type=int, default=1234, help="Base RNG seed.")
    p_aug.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    # clone
    p_cl = sub.add_parser(
        "clone",
        help="End-to-end 15s voice clone: (record) -> augment -> preprocess -> train-cfm -> export ONNX.",
    )
    p_cl.add_argument("--speaker", required=True, help="Target custom voice ID (e.g. my_voice).")
    p_cl.add_argument(
        "--consent",
        required=True,
        choices=("self", "licensed_actor"),
        help="Mandatory voice rights confirmation per DATA_POLICY.md.",
    )
    p_cl.add_argument("--work-dir", required=True, help="Working directory for intermediate artifacts.")
    p_cl.add_argument("--out-onnx", required=True, help="Output zero-Python ONNX bundle directory.")
    p_cl.add_argument("--ref-audio", default=None, help="Existing clean 10-20s reference WAV.")
    p_cl.add_argument("--ref-text", default=None, help="Transcript of --ref-audio (or sibling .txt).")
    p_cl.add_argument(
        "--record-dir",
        default=None,
        help="Existing directory produced by `node runtime/cli.mjs record`.",
    )
    p_cl.add_argument(
        "--record",
        action="store_true",
        help="Pop up the local 15s browser recorder before starting augmentation.",
    )
    p_cl.add_argument("--base-ckpt", default=None, help="Path to kbertvits-v3-base.pt.")
    p_cl.add_argument("--hift", default=None, help="Path to Apache-2.0 CosyVoice3 hift.pt.")
    p_cl.add_argument("--bert", default=None, help="Local ModernBERT-CJE-tiny dir or HF ID.")
    p_cl.add_argument("--runtime-dir", default=None, help="Optional path to runtime/ directory.")
    p_cl.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p_cl.add_argument("--teacher-license", default=DEFAULT_TEACHER_LICENSE)
    p_cl.add_argument("--teacher-python", default=None, help="Isolated .venv-teacher Python path.")
    p_cl.add_argument("--prompts-file", default=None)
    p_cl.add_argument("--count", type=int, default=120, help="Prompts to synthesize (default: 120).")
    p_cl.add_argument("--candidates-per-prompt", type=int, default=1)
    p_cl.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    p_cl.add_argument("--max-cer", type=float, default=0.10)
    p_cl.add_argument("--min-speaker-sim", type=float, default=0.65)
    p_cl.add_argument("--max-steps", type=int, default=1500, help="Fine-tuning steps (default: 1500).")
    p_cl.add_argument("--batch-size", type=int, default=16)
    p_cl.add_argument("--learning-rate", type=float, default=1e-4)
    p_cl.add_argument(
        "--quant",
        choices=("fp32", "fp16", "int8-hybrid"),
        default="int8-hybrid",
        help="ONNX quantization mode (default: int8-hybrid).",
    )
    p_cl.add_argument("--no-verify", action="store_true", help="Skip PyTorch vs ORT parity check.")
    p_cl.add_argument(
        "--preview-text",
        default=DEFAULT_PREVIEW_TEXT,
        help="Sentence to synthesize into preview_<speaker>.wav after export ('' to skip).",
    )
    p_cl.add_argument("--device", default="auto")
    p_cl.add_argument("--dtype", default="bfloat16")
    p_cl.add_argument("--overwrite", action="store_true")
    p_cl.add_argument("--seed", type=int, default=1234)
    p_cl.add_argument("--json", action="store_true")

    return parser


def _load_precomputed_metrics(
    candidates_path: Path,
) -> tuple[dict[Path, str], dict[Path, float] | None]:
    """Read precomputed ``asr_text`` and optional ``speaker_sim`` fields keyed by resolved audio."""
    asr_by_path: dict[Path, str] = {}
    sim_by_path: dict[Path, float] = {}
    has_speaker_sim = False

    if not candidates_path.is_file():
        return asr_by_path, None

    with candidates_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                continue
            raw_audio = row.get("audio_path")
            if not isinstance(raw_audio, str) or not raw_audio.strip():
                continue
            resolved = resolve_audio_path(raw_audio.strip(), candidates_path.parent).resolve()

            asr_text = row.get("asr_text")
            if isinstance(asr_text, str):
                asr_by_path[resolved] = asr_text

            raw_sim = row.get("speaker_sim")
            if raw_sim is not None:
                has_speaker_sim = True
                sim_by_path[resolved] = float(raw_sim)

    return asr_by_path, (sim_by_path if has_speaker_sim else None)


def _emit_compliance_error(exc: ComplianceError, *, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {"ok": False, "error": str(exc), "violations": exc.violations},
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(str(exc), file=sys.stderr)
    return 2


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        return ["--help"]
    if raw[0] in _SUBCOMMANDS or raw[0] in ("-h", "--help"):
        return raw
    # Backwards compatibility: legacy `python -m kbertvits.distill --candidates ...`
    return ["filter", *raw]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))

    if args.command == "filter":
        candidates_path = Path(args.candidates)
        asr_by_path, sim_by_path = _load_precomputed_metrics(candidates_path)

        def _asr_fn(audio_path: Path, _language: str) -> str:
            return asr_by_path.get(Path(audio_path).resolve(), "")

        speaker_sim_fn = (
            (lambda audio_path: sim_by_path.get(Path(audio_path).resolve(), 0.0))
            if sim_by_path is not None
            else None
        )

        try:
            summary = filter_synthetic_corpus(
                candidates_path,
                args.out,
                teacher_model_id=args.teacher_model,
                teacher_license=args.teacher_license,
                anti_distill_free=bool(args.anti_distill_free),
                asr_fn=_asr_fn,
                speaker_sim_fn=speaker_sim_fn,
                max_cer=args.max_cer,
                min_speaker_sim=args.min_speaker_sim,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                max_clip_ratio=args.max_clip_ratio,
                min_rms=args.min_rms,
                min_chars_per_sec=args.min_chars_per_sec,
                max_chars_per_sec=args.max_chars_per_sec,
            )
        except ComplianceError as exc:
            return _emit_compliance_error(exc, as_json=args.json)

        payload = {"ok": True, **dataclasses.asdict(summary)}
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Filtered {summary.kept_records}/{summary.total_candidates} records "
                f"(passed={summary.passed_candidates}, rejected={summary.rejected_counts}) -> "
                f"{summary.output_manifest}"
            )
        return 0

    if args.command == "score-asr":
        summary_asr = score_candidates_with_asr(
            args.candidates,
            args.out,
            asr_model=args.asr_model,
            device=args.device,
            overwrite=args.overwrite,
        )
        payload = {"ok": True, **dataclasses.asdict(summary_asr)}
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Scored {summary_asr.scored_records}/{summary_asr.total_records} candidates "
                f"(reused={summary_asr.reused_records}, missing={summary_asr.missing_audio}) -> "
                f"{summary_asr.output_jsonl}"
            )
        return 0

    if args.command == "augment":
        ref_audio_path = Path(args.ref_audio).resolve()
        ref_text = (args.ref_text or "").strip()
        if not ref_text:
            for ext in (".txt", ".lab"):
                sidecar = ref_audio_path.with_suffix(ext)
                if sidecar.is_file():
                    ref_text = sidecar.read_text(encoding="utf-8-sig").strip()
                    if ref_text:
                        break
        try:
            summary_aug = augment_voice_corpus(
                ref_audio=ref_audio_path,
                ref_text=ref_text,
                speaker_id=args.speaker,
                consent=args.consent,
                out_dir=args.out_dir,
                teacher_model=args.teacher_model,
                teacher_license=args.teacher_license,
                anti_distill_free=True,
                teacher_python=args.teacher_python,
                prompts_file=args.prompts_file,
                count=args.count,
                candidates_per_prompt=args.candidates_per_prompt,
                asr_model=args.asr_model,
                max_cer=args.max_cer,
                min_speaker_sim=args.min_speaker_sim,
                include_reference=not args.no_include_ref,
                device=args.device,
                dtype=args.dtype,
                overwrite=args.overwrite,
                seed=args.seed,
            )
        except ComplianceError as exc:
            return _emit_compliance_error(exc, as_json=args.json)

        payload = {"ok": True, **dataclasses.asdict(summary_aug)}
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Augmented speaker={summary_aug.speaker_id}: kept {summary_aug.total_manifest_records} "
                f"records (synthetic={summary_aug.kept_synthetic_records}, "
                f"ref={summary_aug.included_reference}, rejected={summary_aug.rejected_counts}) -> "
                f"{summary_aug.output_manifest}"
            )
        return 0

    if args.command == "clone":
        try:
            summary_clone = clone_voice(
                speaker_id=args.speaker,
                consent=args.consent,
                work_dir=args.work_dir,
                out_onnx_dir=args.out_onnx,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                record_dir=args.record_dir,
                launch_recorder=args.record,
                base_ckpt=args.base_ckpt,
                hift_path=args.hift,
                bert_model=args.bert,
                runtime_dir=args.runtime_dir,
                teacher_model=args.teacher_model,
                teacher_license=args.teacher_license,
                anti_distill_free=True,
                teacher_python=args.teacher_python,
                prompts_file=args.prompts_file,
                count=args.count,
                candidates_per_prompt=args.candidates_per_prompt,
                asr_model=args.asr_model,
                max_cer=args.max_cer,
                min_speaker_sim=args.min_speaker_sim,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                quant_mode=args.quant,
                verify_onnx=not args.no_verify,
                preview_text=args.preview_text,
                device=args.device,
                dtype=args.dtype,
                overwrite=args.overwrite,
                seed=args.seed,
            )
        except ComplianceError as exc:
            return _emit_compliance_error(exc, as_json=args.json)

        payload = {"ok": True, **dataclasses.asdict(summary_clone)}
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Cloned speaker={summary_clone.speaker_id} ({summary_clone.kept_records} training utterances) -> "
                f"{summary_clone.out_onnx_dir}"
                + (f" (preview: {summary_clone.preview_wav})" if summary_clone.preview_wav else "")
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
