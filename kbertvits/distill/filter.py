# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Compliant synthetic speech corpus filtering and Best-of-K selection (zero FFmpeg)."""

from __future__ import annotations

import json
import re
import unicodedata
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kbertvits.train.manifest import (
    ALLOWED_LANGUAGES,
    ALLOWED_LICENSES,
    ComplianceError,
    find_blocked_keyword,
    resolve_audio_path,
    validate_manifest,
)

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional when only stdlib wave is used
    sf = None  # type: ignore[assignment]

_TOKEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[a-z0-9]+(?:[.'][a-z0-9]+)*"
)


@dataclass(frozen=True)
class SignalQuality:
    """Pure NumPy/wave signal health metrics for one candidate utterance."""

    duration_sec: float
    rms: float
    clip_ratio: float
    chars_per_sec: float
    passed: bool
    reasons: list[str]


@dataclass(frozen=True)
class FilterSummary:
    """Summary returned by ``filter_synthetic_corpus``."""

    total_candidates: int
    passed_candidates: int
    kept_records: int
    rejected_counts: dict[str, int]
    output_manifest: str


@dataclass(frozen=True)
class _PassedCandidate:
    order_idx: int
    id: str
    output_audio_path: str
    text: str
    language: str
    speaker_id: str
    source_id: str
    group_id: str | None
    cer: float
    speaker_sim: float | None
    quality: SignalQuality


def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    """Pure-stdlib PCM WAV reader fallback (8/16/24/32-bit PCM, zero FFmpeg)."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_bytes[:, 0].astype(np.int32)
            | (raw_bytes[:, 1].astype(np.int32) << 8)
            | (raw_bytes[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width {sampwidth} bytes in '{path}'")

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return data, int(sample_rate)


def _load_audio_native_mono(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Read audio as 1D float32 mono at its native sample rate using soundfile/wave only."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if sf is not None:
        try:
            audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        except (sf.SoundFileError, RuntimeError, OSError):
            audio, sample_rate = _read_wav_stdlib(path)
    else:
        audio, sample_rate = _read_wav_stdlib(path)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array from '{path}', got shape {arr.shape}")

    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError(f"Audio file '{path}' contains NaN or Inf samples")

    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)


def _tokenize_spoken_units(text: str, *, language: str = "mix") -> list[str]:
    """Tokenize text into spoken units: CJK chars individually, ASCII words/versions as single units."""
    del language  # Unified CJK-char + ASCII-word tokenizer handles zh, en, and mix cleanly.
    normalized = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")
    return _TOKEN_RE.findall(normalized)


def _levenshtein_distance(ref: list[str], hyp: list[str]) -> int:
    """Pure-Python O(min(m, n)) space Levenshtein edit distance over token sequences."""
    m = len(ref)
    n = len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m

    prev = list(range(n + 1))
    for i, tok_ref in enumerate(ref, start=1):
        curr = [i] + [0] * n
        for j, tok_hyp in enumerate(hyp, start=1):
            cost = 0 if tok_ref == tok_hyp else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[n]


def compute_cer(reference: str, hypothesis: str, *, language: str = "zh") -> float:
    """Compute normalized token edit rate (CER for zh, WER for en, hybrid CJK+word for mix)."""
    ref_tokens = _tokenize_spoken_units(reference, language=language)
    hyp_tokens = _tokenize_spoken_units(hypothesis, language=language)

    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    if not hyp_tokens:
        return 1.0

    dist = _levenshtein_distance(ref_tokens, hyp_tokens)
    return float(dist) / float(len(ref_tokens))


def analyze_signal_quality(
    audio_path: str | Path,
    text: str,
    *,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 20.0,
    max_clip_ratio: float = 0.01,
    min_rms: float = 0.005,
    min_chars_per_sec: float = 1.0,
    max_chars_per_sec: float = 12.0,
) -> SignalQuality:
    """Analyze duration, RMS energy, clipping ratio, and speaking rate without FFmpeg."""
    audio, sample_rate = _load_audio_native_mono(audio_path)
    reasons: list[str] = []

    if audio.size == 0 or sample_rate <= 0:
        return SignalQuality(
            duration_sec=0.0,
            rms=0.0,
            clip_ratio=0.0,
            chars_per_sec=0.0,
            passed=False,
            reasons=["empty_audio"],
        )

    duration_sec = float(audio.size) / float(sample_rate)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    clip_ratio = float(np.mean(np.abs(audio) >= 0.999))
    unit_count = len(_tokenize_spoken_units(text))
    chars_per_sec = float(unit_count) / duration_sec if duration_sec > 0.0 else 0.0

    if duration_sec < min_duration_sec:
        reasons.append("duration_too_short")
    if duration_sec > max_duration_sec:
        reasons.append("duration_too_long")
    if rms < min_rms:
        reasons.append("rms_too_low")
    if clip_ratio > max_clip_ratio:
        reasons.append("clip_ratio_too_high")
    if unit_count == 0:
        reasons.append("empty_text")
    else:
        if chars_per_sec < min_chars_per_sec:
            reasons.append("speaking_rate_too_slow")
        if chars_per_sec > max_chars_per_sec:
            reasons.append("speaking_rate_too_fast")

    return SignalQuality(
        duration_sec=duration_sec,
        rms=rms,
        clip_ratio=clip_ratio,
        chars_per_sec=chars_per_sec,
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def _validate_teacher_compliance(
    teacher_model_id: str,
    teacher_license: str,
    anti_distill_free: bool,
) -> tuple[str, str]:
    """Enforce DATA_POLICY.md Section 2.3 before touching candidate audio or writing output."""
    violations: list[str] = []

    clean_model_id = teacher_model_id.strip() if isinstance(teacher_model_id, str) else ""
    if not clean_model_id:
        violations.append("teacher_model_id must be a non-empty string")
    else:
        blocked_model = find_blocked_keyword(clean_model_id)
        if blocked_model is not None:
            violations.append(
                f"blocked teacher_model_id '{clean_model_id}' "
                f"(matched prohibited keyword '{blocked_model}')"
            )

    clean_license = teacher_license.strip() if isinstance(teacher_license, str) else ""
    if not clean_license:
        violations.append("teacher_license must be a non-empty string")
    else:
        blocked_lic = find_blocked_keyword(clean_license)
        if clean_license not in ALLOWED_LICENSES:
            hint = f" (prohibited pattern '{blocked_lic}')" if blocked_lic else ""
            violations.append(
                f"disallowed teacher_license '{clean_license}'{hint}; "
                f"allowed licenses: {sorted(ALLOWED_LICENSES)}"
            )
        elif blocked_lic is not None:
            violations.append(
                f"blocked teacher_license '{clean_license}' "
                f"(matched prohibited keyword '{blocked_lic}')"
            )

    if anti_distill_free is not True:
        violations.append(
            f"anti_distill_free must be boolean True for synthetic distillation "
            f"(got {anti_distill_free!r})"
        )

    if violations:
        raise ComplianceError(
            "Synthetic distillation teacher failed DATA_POLICY.md compliance check "
            f"({len(violations)} violation(s))",
            violations=violations,
        )

    return clean_model_id, clean_license


def _format_output_audio_path(
    raw_audio_path: str,
    resolved_audio: Path,
    candidates_dir: Path,
    output_dir: Path,
) -> str:
    raw_path = Path(raw_audio_path)
    if raw_path.is_absolute():
        return raw_audio_path
    if output_dir.resolve() == candidates_dir.resolve():
        return raw_audio_path
    return str(resolved_audio.resolve())


def filter_synthetic_corpus(
    candidates_jsonl: str | Path,
    output_manifest: str | Path,
    *,
    teacher_model_id: str,
    teacher_license: str,
    anti_distill_free: bool,
    asr_fn: Callable[[Path, str], str],
    speaker_sim_fn: Callable[[Path], float] | None = None,
    max_cer: float = 0.02,
    min_speaker_sim: float = 0.75,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 20.0,
    max_clip_ratio: float = 0.01,
    min_rms: float = 0.005,
    min_chars_per_sec: float = 1.0,
    max_chars_per_sec: float = 12.0,
) -> FilterSummary:
    """Filter synthetic teacher candidates and keep Best-of-K per group in a compliant manifest."""
    clean_model_id, clean_license = _validate_teacher_compliance(
        teacher_model_id=teacher_model_id,
        teacher_license=teacher_license,
        anti_distill_free=anti_distill_free,
    )

    candidates_path = Path(candidates_jsonl)
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidates JSONL file not found: {candidates_path}")

    output_path = Path(output_manifest)
    default_source_id = f"synthetic:{clean_model_id}"

    raw_rows: list[tuple[int, dict[str, Any]]] = []
    source_violations: list[str] = []
    with candidates_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise TypeError(f"Line {line_no} in '{candidates_path}' must be a JSON object")
            raw_source = parsed.get("source_id")
            if isinstance(raw_source, str) and raw_source.strip():
                blocked_src = find_blocked_keyword(raw_source)
                if blocked_src is not None:
                    source_violations.append(
                        f"Line {line_no}: blocked source_id '{raw_source.strip()}' "
                        f"(matched prohibited keyword '{blocked_src}')"
                    )
            raw_rows.append((line_no, parsed))

    if source_violations:
        raise ComplianceError(
            f"Candidate corpus '{candidates_path}' failed DATA_POLICY.md compliance check "
            f"({len(source_violations)} violation(s))",
            violations=source_violations,
        )

    total_candidates = len(raw_rows)
    passed_candidates = 0
    rejected_counts: dict[str, int] = {}
    groups: dict[tuple[str, ...], list[_PassedCandidate]] = {}

    def _reject(reason: str) -> None:
        rejected_counts[reason] = rejected_counts.get(reason, 0) + 1

    for order_idx, (_line_no, row) in enumerate(raw_rows):
        req_values: dict[str, str] = {}
        invalid = False
        for key in ("id", "audio_path", "text", "language", "speaker_id"):
            val = row.get(key)
            if not isinstance(val, str) or not val.strip():
                invalid = True
                break
            req_values[key] = val.strip()

        if invalid or req_values["language"] not in ALLOWED_LANGUAGES:
            _reject("invalid_record")
            continue

        resolved_audio = resolve_audio_path(req_values["audio_path"], candidates_path.parent)
        if not resolved_audio.is_file():
            _reject("missing_audio")
            continue

        quality = analyze_signal_quality(
            resolved_audio,
            req_values["text"],
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            max_clip_ratio=max_clip_ratio,
            min_rms=min_rms,
            min_chars_per_sec=min_chars_per_sec,
            max_chars_per_sec=max_chars_per_sec,
        )
        if not quality.passed:
            _reject(quality.reasons[0])
            continue

        hypothesis = asr_fn(resolved_audio, req_values["language"])
        cer = compute_cer(req_values["text"], str(hypothesis or ""), language=req_values["language"])
        if cer > max_cer:
            _reject("cer_too_high")
            continue

        speaker_sim: float | None = None
        if speaker_sim_fn is not None:
            speaker_sim = float(speaker_sim_fn(resolved_audio))
            if speaker_sim < min_speaker_sim:
                _reject("speaker_sim_too_low")
                continue

        passed_candidates += 1

        raw_source = row.get("source_id")
        source_id = (
            raw_source.strip()
            if isinstance(raw_source, str) and raw_source.strip()
            else default_source_id
        )
        raw_group = row.get("group_id")
        group_id = (
            raw_group.strip()
            if isinstance(raw_group, str) and raw_group.strip()
            else None
        )
        group_key: tuple[str, ...] = (
            ("group", group_id)
            if group_id is not None
            else ("spk_text", req_values["speaker_id"], req_values["text"])
        )

        out_audio_path = _format_output_audio_path(
            req_values["audio_path"],
            resolved_audio,
            candidates_path.parent,
            output_path.parent,
        )

        groups.setdefault(group_key, []).append(
            _PassedCandidate(
                order_idx=order_idx,
                id=req_values["id"],
                output_audio_path=out_audio_path,
                text=req_values["text"],
                language=req_values["language"],
                speaker_id=req_values["speaker_id"],
                source_id=source_id,
                group_id=group_id,
                cer=cer,
                speaker_sim=speaker_sim,
                quality=quality,
            )
        )

    ideal_cps = 0.5 * (min_chars_per_sec + max_chars_per_sec)

    def _rank_key(cand: _PassedCandidate) -> tuple[float, float, float, float, int]:
        sim_neg = -(cand.speaker_sim if cand.speaker_sim is not None else 0.0)
        return (
            round(cand.cer, 6),
            round(sim_neg, 6),
            round(cand.quality.clip_ratio, 6),
            round(abs(cand.quality.chars_per_sec - ideal_cps), 6),
            cand.order_idx,
        )

    winners = [min(bucket, key=_rank_key) for bucket in groups.values()]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_fh:
        for winner in winners:
            manifest_row: dict[str, Any] = {
                "id": winner.id,
                "audio_path": winner.output_audio_path,
                "text": winner.text,
                "language": winner.language,
                "speaker_id": winner.speaker_id,
                "source_id": winner.source_id,
                "license": clean_license,
                "provenance": "synthetic_open",
                "teacher_model_id": clean_model_id,
                "anti_distill_free": True,
                "cer": round(winner.cer, 6),
                "duration_sec": round(winner.quality.duration_sec, 6),
                "rms": round(winner.quality.rms, 6),
                "clip_ratio": round(winner.quality.clip_ratio, 6),
                "chars_per_sec": round(winner.quality.chars_per_sec, 6),
            }
            if winner.speaker_sim is not None:
                manifest_row["speaker_sim"] = round(winner.speaker_sim, 6)
            if winner.group_id is not None:
                manifest_row["group_id"] = winner.group_id
            out_fh.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

    if winners:
        validate_manifest(output_path, check_audio_exists=True)

    return FilterSummary(
        total_candidates=total_candidates,
        passed_candidates=passed_candidates,
        kept_records=len(winners),
        rejected_counts=rejected_counts,
        output_manifest=str(output_path),
    )
