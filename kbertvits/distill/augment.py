# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""15-second voice cloning augmentation orchestrator (isolated open teacher + Whisper CER gate)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kbertvits.train.manifest import ComplianceError, validate_manifest
from kbertvits.train.voice_prep import detect_utterance_language

from .asr_scorer import canonicalize_asr_text, score_candidates_with_asr
from .filter import _validate_teacher_compliance, analyze_signal_quality, filter_synthetic_corpus
from .prompts import load_augmentation_prompts

ALLOWED_CONSENT: frozenset[str] = frozenset({"self", "licensed_actor"})
DEFAULT_TEACHER_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_TEACHER_LICENSE = "Apache-2.0"
DEFAULT_ASR_MODEL = "openai/whisper-small"


@dataclass(frozen=True)
class AugmentSummary:
    speaker_id: str
    consent: str
    teacher_model: str
    teacher_license: str
    total_jobs: int
    generated_candidates: int
    kept_synthetic_records: int
    included_reference: bool
    total_manifest_records: int
    rejected_counts: dict[str, int]
    output_manifest: str
    work_dir: str


def resolve_teacher_python(
    explicit: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Locate the isolated teacher Python interpreter (defaults to ``.venv-teacher``).

    Uses ``os.path.abspath`` instead of ``Path.resolve()`` so POSIX virtualenv
    ``bin/python`` symlinks are preserved and Python locates ``pyvenv.cfg``.
    """
    if explicit is not None and str(explicit).strip():
        candidate = Path(os.path.abspath(os.path.expanduser(str(explicit))))
        if not candidate.is_file():
            raise FileNotFoundError(f"Specified --teacher-python does not exist: {candidate}")
        return candidate

    roots = [repo_root] if repo_root is not None else [Path(__file__).resolve().parents[2], Path.cwd()]
    candidates = []
    for root in roots:
        candidates.append(root / ".venv-teacher" / "Scripts" / "python.exe")
        candidates.append(root / ".venv-teacher" / "bin" / "python")
    for path in candidates:
        if path.is_file():
            return Path(os.path.abspath(str(path)))

    raise FileNotFoundError(
        "Isolated teacher environment '.venv-teacher' not found.\n"
        "Create it without touching the main .venv:\n"
        "  uv venv .venv-teacher --python 3.12\n"
        "  uv pip install --python .venv-teacher/Scripts/python.exe qwen-tts soundfile\n"
        "Or pass --teacher-python <path-to-python> explicitly."
    )


def _run_teacher_subprocess(
    *,
    teacher_python: Path,
    worker_script: Path,
    jobs_jsonl: Path,
    ref_audio: Path,
    ref_text_file: Path,
    teacher_model: str,
    device: str,
    dtype: str,
    out_results: Path,
    overwrite: bool,
) -> None:
    cmd = [
        str(teacher_python),
        str(worker_script),
        "--jobs",
        str(jobs_jsonl),
        "--ref-audio",
        str(ref_audio),
        "--ref-text-file",
        str(ref_text_file),
        "--model",
        teacher_model,
        "--device",
        device,
        "--dtype",
        dtype,
        "--out-results",
        str(out_results),
    ]
    if overwrite:
        cmd.append("--overwrite")

    from collections import deque

    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    tail_lines: deque[str] = deque(maxlen=30)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, file=sys.stderr, end="", flush=True)
        tail_lines.append(line.rstrip("\r\n"))
    rc = proc.wait()
    if rc != 0:
        tail = "\n".join(tail_lines)
        raise RuntimeError(
            f"Isolated teacher worker failed with exit code {rc}: {' '.join(cmd)}\n"
            f"--- worker output tail ---\n{tail}"
        )


def augment_voice_corpus(
    *,
    ref_audio: str | Path,
    ref_text: str,
    speaker_id: str,
    consent: str,
    out_dir: str | Path,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_license: str = DEFAULT_TEACHER_LICENSE,
    anti_distill_free: bool = True,
    teacher_python: str | Path | None = None,
    prompts_file: str | Path | None = None,
    count: int = 120,
    candidates_per_prompt: int = 1,
    asr_model: str = DEFAULT_ASR_MODEL,
    max_cer: float = 0.10,
    min_speaker_sim: float = 0.65,
    include_reference: bool = True,
    device: str = "auto",
    dtype: str = "bfloat16",
    overwrite: bool = False,
    seed: int = 1234,
    teacher_runner: Callable[[dict[str, Any]], None] | None = None,
    asr_fn: Callable[[Path, str], str] | None = None,
) -> AugmentSummary:
    """Expand a 15-second authorized voice clip into a filtered, compliant bilingual manifest."""
    clean_consent = str(consent or "").strip().lower()
    if clean_consent not in ALLOWED_CONSENT:
        raise ComplianceError(
            f"Explicit voice authorization required via --consent ({sorted(ALLOWED_CONSENT)}), "
            f"got {consent!r} (DATA_POLICY.md §2.2 / §2.3.2)."
        )

    clean_model, clean_license = _validate_teacher_compliance(
        teacher_model_id=teacher_model,
        teacher_license=teacher_license,
        anti_distill_free=anti_distill_free,
    )

    spk = speaker_id.strip()
    if not spk:
        raise ValueError("speaker_id must be non-empty")

    ref_audio_path = Path(ref_audio).resolve()
    if not ref_audio_path.is_file():
        raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

    clean_ref_text = ref_text.strip()
    if not clean_ref_text:
        raise ValueError("ref_text must be non-empty")

    if candidates_per_prompt < 1:
        raise ValueError(f"candidates_per_prompt must be >= 1, got {candidates_per_prompt}")

    ref_quality = analyze_signal_quality(
        ref_audio_path,
        clean_ref_text,
        min_duration_sec=1.0,
        max_duration_sec=30.0,
        min_chars_per_sec=0.5,
        max_chars_per_sec=15.0,
    )
    if not ref_quality.passed:
        print(
            f"[augment] Warning: reference clip signal metrics flagged {ref_quality.reasons} "
            f"(dur={ref_quality.duration_sec:.2f}s, rms={ref_quality.rms:.4f}, "
            f"clip={ref_quality.clip_ratio:.4f})",
            file=sys.stderr,
        )

    work = Path(out_dir).resolve()
    wavs_dir = work / "synth_wavs"
    work.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    ref_text_file = work / "reference_prompt.txt"
    ref_text_file.write_text(clean_ref_text + "\n", encoding="utf-8")

    prompts = load_augmentation_prompts(prompts_file, count=count)
    jobs_jsonl = work / "teacher_jobs.jsonl"
    raw_candidates_jsonl = work / "raw_candidates.jsonl"
    scored_candidates_jsonl = work / "scored_candidates.jsonl"
    synth_manifest_jsonl = work / "manifest_synth.jsonl"
    final_manifest_jsonl = work / "manifest.jsonl"

    source_id = f"clone_{spk}_open_teacher"
    jobs: list[dict[str, Any]] = []
    for p_idx, item in enumerate(prompts):
        group_id = f"{spk}_p{p_idx:04d}"
        for k in range(candidates_per_prompt):
            rec_id = f"{spk}_{p_idx:04d}" if candidates_per_prompt == 1 else f"{spk}_{p_idx:04d}_k{k}"
            jobs.append(
                {
                    "id": rec_id,
                    "group_id": group_id,
                    "audio_path": str(wavs_dir / f"{rec_id}.wav"),
                    "text": item["text"],
                    "language": item["language"],
                    "speaker_id": spk,
                    "source_id": source_id,
                    "seed": int(seed + p_idx * 17 + k * 997),
                }
            )

    with jobs_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for job in jobs:
            fh.write(json.dumps(job, ensure_ascii=False) + "\n")

    worker_script = Path(__file__).resolve().with_name("teacher_worker.py")
    if teacher_runner is not None:
        teacher_runner(
            {
                "jobs_jsonl": jobs_jsonl,
                "ref_audio": ref_audio_path,
                "ref_text": clean_ref_text,
                "ref_text_file": ref_text_file,
                "teacher_model": clean_model,
                "device": device,
                "dtype": dtype,
                "out_results": raw_candidates_jsonl,
                "overwrite": overwrite,
                "jobs": jobs,
            }
        )
    else:
        py_exe = resolve_teacher_python(teacher_python)
        _run_teacher_subprocess(
            teacher_python=py_exe,
            worker_script=worker_script,
            jobs_jsonl=jobs_jsonl,
            ref_audio=ref_audio_path,
            ref_text_file=ref_text_file,
            teacher_model=clean_model,
            device=device,
            dtype=dtype,
            out_results=raw_candidates_jsonl,
            overwrite=overwrite,
        )

    score_candidates_with_asr(
        raw_candidates_jsonl,
        scored_candidates_jsonl,
        asr_model=asr_model,
        device=device,
        asr_fn=asr_fn,
        overwrite=overwrite,
    )

    # Load precomputed ASR text and optional teacher speaker_sim from scored_candidates.jsonl
    asr_map: dict[Path, str] = {}
    sim_map: dict[Path, float] = {}
    has_sim = False
    generated_count = 0
    with scored_candidates_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            generated_count += 1
            ap = Path(row["audio_path"]).resolve()
            asr_map[ap] = canonicalize_asr_text(str(row.get("asr_text") or ""))
            if row.get("speaker_sim") is not None:
                has_sim = True
                sim_map[ap] = float(row["speaker_sim"])

    def _lookup_asr(path: Path, _lang: str) -> str:
        return asr_map.get(Path(path).resolve(), "")

    sim_fn = (lambda p: sim_map.get(Path(p).resolve(), 0.0)) if has_sim else None

    filter_summary = filter_synthetic_corpus(
        scored_candidates_jsonl,
        synth_manifest_jsonl,
        teacher_model_id=clean_model,
        teacher_license=clean_license,
        anti_distill_free=True,
        asr_fn=_lookup_asr,
        speaker_sim_fn=sim_fn,
        max_cer=max_cer,
        min_speaker_sim=min_speaker_sim,
    )

    final_rows: list[dict[str, Any]] = []
    if synth_manifest_jsonl.is_file():
        with synth_manifest_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    row = json.loads(s)
                    row["voice_consent"] = clean_consent
                    final_rows.append(row)

    included_ref = False
    if include_reference and ref_quality.duration_sec >= 1.0 and ref_quality.duration_sec <= 25.0:
        final_rows.insert(
            0,
            {
                "id": f"{spk}_ref_0000",
                "audio_path": str(ref_audio_path),
                "text": clean_ref_text,
                "language": detect_utterance_language(clean_ref_text),
                "speaker_id": spk,
                "source_id": f"recording_{spk}_{clean_consent}",
                "license": "Commercial-Licensed",
                "provenance": "licensed_actor",
                "voice_consent": clean_consent,
            },
        )
        included_ref = True

    if not final_rows:
        raise RuntimeError(
            "No augmented utterances passed quality/CER filtering. "
            f"Rejected counts: {filter_summary.rejected_counts}. "
            "Check your reference audio cleanliness or adjust --max-cer."
        )

    with final_manifest_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for row in final_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    validate_manifest(final_manifest_jsonl, check_audio_exists=True)

    return AugmentSummary(
        speaker_id=spk,
        consent=clean_consent,
        teacher_model=clean_model,
        teacher_license=clean_license,
        total_jobs=len(jobs),
        generated_candidates=generated_count,
        kept_synthetic_records=filter_summary.kept_records,
        included_reference=included_ref,
        total_manifest_records=len(final_rows),
        rejected_counts=filter_summary.rejected_counts,
        output_manifest=str(final_manifest_jsonl),
        work_dir=str(work),
    )
