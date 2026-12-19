# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thin CLI for compliant synthetic corpus filtering using precomputed ASR/speaker metrics."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from kbertvits.train.manifest import ComplianceError, resolve_audio_path

from .filter import filter_synthetic_corpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kbertvits.distill",
        description=(
            "Filter compliant synthetic TTS candidates using signal quality, precomputed "
            "asr_text CER, optional speaker_sim, and Best-of-K selection."
        ),
    )
    parser.add_argument("--candidates", required=True, help="Input candidates JSONL path.")
    parser.add_argument("--out", required=True, help="Output compliant manifest.jsonl path.")
    parser.add_argument(
        "--teacher-model",
        required=True,
        help="Upstream open-source teacher model ID (e.g. open-teacher-v1).",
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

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
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": str(exc),
                        "violations": exc.violations,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(str(exc), file=sys.stderr)
        return 2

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


if __name__ == "__main__":
    sys.exit(main())
