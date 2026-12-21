# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""AI-native voice preparation helpers: folder -> compliant manifest & v3 base checkpoint stripping."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .manifest import ComplianceError, validate_manifest

SUPPORTED_AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".ogg"})
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def detect_utterance_language(text: str) -> str:
    """Detect ``zh``, ``en``, or ``mix`` for a ZH/EN utterance."""
    has_zh = bool(_CJK_RE.search(text))
    has_en = bool(_LATIN_RE.search(text))
    if has_zh and has_en:
        return "mix"
    if has_zh:
        return "zh"
    if has_en:
        return "en"
    return "zh"


def _sanitize_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw.strip()).strip("._-")
    return cleaned or "utt"


def _load_transcript_map(transcripts_path: Path) -> dict[str, str]:
    """Load filename/stem -> text mapping from TSV, pipe-delimited, CSV, or JSONL."""
    if not transcripts_path.is_file():
        raise FileNotFoundError(f"Transcripts file not found: {transcripts_path}")

    suffix = transcripts_path.suffix.lower()
    mapping: dict[str, str] = {}

    if suffix == ".jsonl":
        with transcripts_path.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if not isinstance(row, dict):
                    continue
                key = str(
                    row.get("audio_path")
                    or row.get("file")
                    or row.get("filename")
                    or row.get("id")
                    or ""
                ).strip()
                text = str(row.get("text") or "").strip()
                if key and text:
                    mapping[Path(key).name] = text
                    mapping[Path(key).stem] = text
        return mapping

    if suffix == ".csv":
        with transcripts_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row:
                    continue
                key = str(
                    row.get("audio_path")
                    or row.get("file")
                    or row.get("filename")
                    or row.get("id")
                    or ""
                ).strip()
                text = str(row.get("text") or row.get("transcript") or "").strip()
                if key and text:
                    mapping[Path(key).name] = text
                    mapping[Path(key).stem] = text
        return mapping

    # Default: TSV or pipe-delimited (`file.wav\ttext` or `file.wav|text`)
    with transcripts_path.open("r", encoding="utf-8-sig") as fh:
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if "\t" in s:
                key, text = s.split("\t", 1)
            elif "|" in s:
                key, text = s.split("|", 1)
            else:
                continue
            key = key.strip()
            text = text.strip()
            if key and text:
                mapping[Path(key).name] = text
                mapping[Path(key).stem] = text
    return mapping


@dataclass(frozen=True)
class PrepareVoiceSummary:
    manifest: str
    speaker_id: str
    total_audio_files: int
    written_records: int
    skipped_missing_transcript: int
    language_counts: dict[str, int]
    license: str
    provenance: str


def prepare_voice_manifest(
    audio_dir: str | Path,
    out_manifest: str | Path,
    *,
    speaker_id: str,
    source_id: str,
    license_name: str,
    provenance: str,
    language: str = "auto",
    transcripts: str | Path | None = None,
    teacher_model_id: str | None = None,
    anti_distill_free: bool = False,
    relative_paths: bool = False,
) -> PrepareVoiceSummary:
    """Scan an authorized voice folder into a DATA_POLICY.md-validated manifest.jsonl.

    Matches each ``.wav`` / ``.flac`` / ``.ogg`` file against either a sibling
    ``<stem>.txt`` / ``<stem>.lab`` transcript or an explicit ``transcripts`` file
    (TSV, pipe-delimited, CSV, or JSONL), then runs ``validate_manifest`` before
    returning. Removes the output file if compliance validation fails.
    """
    src_dir = Path(audio_dir).resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {src_dir}")

    spk = speaker_id.strip()
    if not spk:
        raise ValueError("speaker_id must be non-empty")

    lang_mode = language.strip().lower()
    if lang_mode not in ("auto", "zh", "en", "mix"):
        raise ValueError(f"Unsupported language mode {language!r}; expected auto|zh|en|mix")

    t_map = _load_transcript_map(Path(transcripts)) if transcripts is not None else {}

    audio_files = sorted(
        p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
    )
    if not audio_files:
        raise ValueError(
            f"No supported audio files ({sorted(SUPPORTED_AUDIO_EXTS)}) found in {src_dir}"
        )

    out_path = Path(out_manifest).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    skipped = 0
    seen_ids: set[str] = set()
    lang_counts: dict[str, int] = {}

    for audio_file in audio_files:
        text = t_map.get(audio_file.name) or t_map.get(audio_file.stem)
        if not text:
            for ext in (".txt", ".lab"):
                sidecar = audio_file.with_suffix(ext)
                if sidecar.is_file():
                    text = sidecar.read_text(encoding="utf-8-sig").strip()
                    if text:
                        break
        if not text:
            skipped += 1
            continue

        utt_lang = detect_utterance_language(text) if lang_mode == "auto" else lang_mode
        lang_counts[utt_lang] = lang_counts.get(utt_lang, 0) + 1

        rel_stem = audio_file.relative_to(src_dir).with_suffix("").as_posix()
        base_id = _sanitize_id(f"{spk}_{rel_stem}")
        rec_id = base_id
        suffix_idx = 1
        while rec_id in seen_ids:
            suffix_idx += 1
            rec_id = f"{base_id}_{suffix_idx}"
        seen_ids.add(rec_id)

        audio_field = str(audio_file)
        if relative_paths:
            try:
                audio_field = audio_file.relative_to(out_path.parent).as_posix()
            except ValueError:
                audio_field = str(audio_file)

        row: dict[str, Any] = {
            "id": rec_id,
            "audio_path": audio_field,
            "text": text,
            "language": utt_lang,
            "speaker_id": spk,
            "source_id": source_id.strip(),
            "license": license_name.strip(),
            "provenance": provenance.strip(),
        }
        if provenance.strip() == "synthetic_open":
            if teacher_model_id:
                row["teacher_model_id"] = teacher_model_id.strip()
            row["anti_distill_free"] = bool(anti_distill_free)
        records.append(row)

    if not records:
        raise ValueError(
            f"Found {len(audio_files)} audio files in {src_dir}, but none had matching "
            "transcripts (<stem>.txt/.lab or --transcripts)."
        )

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    try:
        validate_manifest(out_path, check_audio_exists=True)
    except ComplianceError:
        out_path.unlink(missing_ok=True)
        raise

    return PrepareVoiceSummary(
        manifest=str(out_path),
        speaker_id=spk,
        total_audio_files=len(audio_files),
        written_records=len(records),
        skipped_missing_transcript=skipped,
        language_counts=lang_counts,
        license=license_name.strip(),
        provenance=provenance.strip(),
    )


@dataclass(frozen=True)
class StripBaseSummary:
    source_checkpoint: str
    out_checkpoint: str
    step: int
    dtype: str
    num_speakers: int
    speaker_ids: list[str]
    source_mb: float
    out_mb: float


def strip_cfm_base_checkpoint(
    checkpoint_path: str | Path,
    out_path: str | Path,
    *,
    dtype: str = "fp16",
    speakers: Sequence[str] | None = None,
    use_ema: bool = True,
) -> StripBaseSummary:
    """Strip optimizer/scheduler states from a v3 CFM checkpoint into a compact fine-tune base.

    Stores EMA weights in ``model`` (compatible with ``train-cfm --finetune-from`` and
    ``python -m kbertvits.export``). Keeps ``mel_mean`` and ``mel_std`` in FP32 even when
    ``dtype='fp16'`` for numerical stability.
    """
    src_path = Path(checkpoint_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"CFM checkpoint not found: {src_path}")

    dtype_norm = dtype.strip().lower()
    if dtype_norm not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'fp16' or 'fp32'")

    ckpt = torch.load(str(src_path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "kbertvits_cfm_v3":
        raise ValueError(f"Not a valid kbertvits_cfm_v3 checkpoint: {src_path}")

    raw_state: dict[str, torch.Tensor] = (
        ckpt.get("ema_model") if use_ema else None
    ) or ckpt["model"]
    model_config = dict(ckpt["model_config"])
    spk_map: dict[str, int] = {str(k): int(v) for k, v in ckpt["speaker_to_id"].items()}

    if speakers is not None:
        keep_names = [str(s).strip() for s in speakers if str(s).strip()]
        if not keep_names:
            raise ValueError("speakers filter must contain at least one speaker name")
        missing = [n for n in keep_names if n not in spk_map]
        if missing:
            raise KeyError(f"Speakers not found in checkpoint: {missing}")
        new_spk_map = {name: idx for idx, name in enumerate(keep_names)}
        row_indices = [spk_map[name] for name in keep_names]
    else:
        ordered = [name for name, _ in sorted(spk_map.items(), key=lambda kv: kv[1])]
        new_spk_map = {name: idx for idx, name in enumerate(ordered)}
        row_indices = [spk_map[name] for name in ordered]

    stripped_state: dict[str, torch.Tensor] = {}
    keep_fp32_keys = {"mel_mean", "mel_std"}
    for key, tensor in raw_state.items():
        t = tensor.detach().cpu()
        if key == "speaker_emb.weight":
            t = t[row_indices].contiguous()
        if dtype_norm == "fp16" and t.is_floating_point() and key not in keep_fp32_keys:
            t = t.to(dtype=torch.float16).contiguous()
        else:
            t = t.contiguous()
        stripped_state[key] = t

    model_config["num_speakers"] = len(new_spk_map)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "kbertvits_cfm_v3",
        "stripped_base": True,
        "weight_dtype": dtype_norm,
        "step": int(ckpt.get("step", 0)),
        "model_config": model_config,
        "speaker_to_id": new_spk_map,
        "model": stripped_state,
    }
    torch.save(payload, dest)

    return StripBaseSummary(
        source_checkpoint=str(src_path),
        out_checkpoint=str(dest),
        step=int(ckpt.get("step", 0)),
        dtype=dtype_norm,
        num_speakers=len(new_spk_map),
        speaker_ids=list(new_spk_map.keys()),
        source_mb=round(src_path.stat().st_size / (1024.0 * 1024.0), 2),
        out_mb=round(dest.stat().st_size / (1024.0 * 1024.0), 2),
    )
