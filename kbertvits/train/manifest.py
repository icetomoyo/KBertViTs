# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""DATA_POLICY.md compliance gate for JSONL training manifests."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
        "Public-Domain",
        "Commercial-Licensed",
    }
)

ALLOWED_TEACHER_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT"})

ALLOWED_PROVENANCE: frozenset[str] = frozenset(
    {
        "real_public",
        "licensed_actor",
        "synthetic_open",
    }
)

ALLOWED_LANGUAGES: frozenset[str] = frozenset({"zh", "en", "mix"})

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "audio_path",
    "text",
    "language",
    "speaker_id",
    "source_id",
    "license",
    "provenance",
)

_BLOCKED_SUBSTRINGS: tuple[str, ...] = (
    "game_rip",
    "gamerip",
    "anime_rip",
    "film_rip",
    "livestream_rip",
    "commercial_tts",
    "openai_tts",
    "elevenlabs",
    "azure_tts",
    "volcengine",
    "aliyun_tts",
    "minimax",
    "cosyvoice_cloud",
    "doubao_tts",
    "cc_by_nc",
    "cc_by_sa",
    "non_commercial",
    "noncommercial",
    "share_alike",
    "sharealike",
    "unlicensed",
    "all_rights_reserved",
    "research_only",
    "academic_only",
    "bertvits2pp_finetuned",
    "bertvits2pp_pretrained",
)

_BLOCKED_COPYLEFT_RE = re.compile(r"(?:^|_)(?:a?gpl|l?gpl|sspl)(?:_|$|\d)")
_SEP_NORMALIZE_RE = re.compile(r"[\s\-/.]+")


class ComplianceError(ValueError):
    """Raised when a training manifest or synthetic corpus violates DATA_POLICY.md."""

    def __init__(self, message: str, violations: Sequence[str] | None = None) -> None:
        self.violations: list[str] = list(violations) if violations is not None else [message]
        if violations:
            detail = "\n".join(f"  - {item}" for item in self.violations)
            full_message = f"{message}:\n{detail}"
        else:
            full_message = message
        super().__init__(full_message)


@dataclass(frozen=True)
class ManifestRecord:
    """Validated training manifest entry."""

    id: str
    audio_path: str
    text: str
    language: str
    speaker_id: str
    source_id: str
    license: str
    provenance: str
    teacher_model_id: str | None = None
    anti_distill_free: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationSummary:
    """Summary returned when a manifest passes all DATA_POLICY.md checks."""

    total_records: int
    speaker_ids: list[str]
    provenance_counts: dict[str, int]
    records: list[ManifestRecord]


def find_blocked_keyword(value: str) -> str | None:
    """Return the matched prohibited keyword if ``value`` references a blocked source/license."""
    normalized = _SEP_NORMALIZE_RE.sub("_", value.strip().lower()).strip("_")
    if not normalized:
        return None
    for kw in _BLOCKED_SUBSTRINGS:
        if kw in normalized:
            return kw
    match = _BLOCKED_COPYLEFT_RE.search(normalized)
    if match is not None:
        return match.group(0).strip("_")
    return None


def resolve_audio_path(audio_path: str, manifest_dir: Path) -> Path:
    """Resolve ``audio_path`` relative to ``manifest_dir`` when not absolute."""
    path = Path(audio_path)
    if path.is_absolute():
        return path
    candidate = manifest_dir / path
    if candidate.exists():
        return candidate
    return path


def validate_manifest(
    manifest_path: str | Path,
    *,
    check_audio_exists: bool = False,
) -> ValidationSummary:
    """Validate a JSONL training manifest against ``DATA_POLICY.md``.

    Every violation across the entire manifest is collected and reported with its
    1-based line number via ``ComplianceError.violations``.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    manifest_dir = path.parent
    violations: list[str] = []
    records: list[ManifestRecord] = []
    seen_ids: dict[str, int] = {}
    speaker_set: set[str] = set()
    provenance_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                violations.append(f"Line {line_no}: invalid JSON ({exc.msg})")
                continue

            if not isinstance(data, dict):
                violations.append(f"Line {line_no}: expected a JSON object")
                continue

            line_has_error = False

            # 1. Required non-empty string fields
            fields: dict[str, str] = {}
            for key in REQUIRED_FIELDS:
                val = data.get(key)
                if not isinstance(val, str) or not val.strip():
                    violations.append(f"Line {line_no}: missing or empty required field '{key}'")
                    line_has_error = True
                else:
                    fields[key] = val.strip()

            # 2. Duplicate ID check
            record_id = fields.get("id")
            if record_id is not None:
                if record_id in seen_ids:
                    violations.append(
                        f"Line {line_no}: duplicate id '{record_id}' "
                        f"(first seen on line {seen_ids[record_id]})"
                    )
                    line_has_error = True
                else:
                    seen_ids[record_id] = line_no

            # 3. Language check
            language = fields.get("language")
            if language is not None and language not in ALLOWED_LANGUAGES:
                violations.append(
                    f"Line {line_no}: unsupported language '{language}' "
                    f"(allowed: {sorted(ALLOWED_LANGUAGES)})"
                )
                line_has_error = True

            # 4. License allowlist check
            license_val = fields.get("license")
            if license_val is not None and license_val not in ALLOWED_LICENSES:
                blocked = find_blocked_keyword(license_val)
                hint = f" (prohibited pattern '{blocked}')" if blocked else ""
                violations.append(
                    f"Line {line_no}: disallowed license '{license_val}'{hint}; "
                    f"allowed licenses: {sorted(ALLOWED_LICENSES)}"
                )
                line_has_error = True

            # 5. Provenance allowlist + blocked keyword check
            provenance = fields.get("provenance")
            if provenance is not None and provenance not in ALLOWED_PROVENANCE:
                blocked = find_blocked_keyword(provenance)
                hint = f" (prohibited pattern '{blocked}')" if blocked else ""
                violations.append(
                    f"Line {line_no}: disallowed provenance '{provenance}'{hint}; "
                    f"allowed provenance: {sorted(ALLOWED_PROVENANCE)}"
                )
                line_has_error = True

            # 6. Source ID blocked keyword check
            source_id = fields.get("source_id")
            if source_id is not None:
                blocked_src = find_blocked_keyword(source_id)
                if blocked_src is not None:
                    violations.append(
                        f"Line {line_no}: blocked source_id '{source_id}' "
                        f"(matched prohibited keyword '{blocked_src}')"
                    )
                    line_has_error = True

            # 7. Strict synthetic_open rules (DATA_POLICY.md Section 2.3)
            raw_teacher = data.get("teacher_model_id")
            teacher_model_id = (
                raw_teacher.strip()
                if isinstance(raw_teacher, str) and raw_teacher.strip()
                else None
            )
            if teacher_model_id is not None:
                blocked_teacher = find_blocked_keyword(teacher_model_id)
                if blocked_teacher is not None:
                    violations.append(
                        f"Line {line_no}: blocked teacher_model_id '{teacher_model_id}' "
                        f"(matched prohibited keyword '{blocked_teacher}')"
                    )
                    line_has_error = True

            raw_anti_distill = data.get("anti_distill_free")
            anti_distill_free = raw_anti_distill if isinstance(raw_anti_distill, bool) else None

            if provenance == "synthetic_open":
                if license_val is not None and license_val not in ALLOWED_TEACHER_LICENSES:
                    violations.append(
                        f"Line {line_no}: provenance 'synthetic_open' requires teacher license in "
                        f"{sorted(ALLOWED_TEACHER_LICENSES)} per DATA_POLICY.md §2.3.1 "
                        f"(got {license_val!r})"
                    )
                    line_has_error = True
                if teacher_model_id is None:
                    violations.append(
                        f"Line {line_no}: provenance 'synthetic_open' requires non-empty "
                        "'teacher_model_id'"
                    )
                    line_has_error = True
                if raw_anti_distill is not True:
                    violations.append(
                        f"Line {line_no}: provenance 'synthetic_open' requires "
                        f"'anti_distill_free' to be boolean true (got {raw_anti_distill!r})"
                    )
                    line_has_error = True

            # 8. Optional audio file existence check
            audio_path_str = fields.get("audio_path")
            if check_audio_exists and audio_path_str is not None:
                resolved = resolve_audio_path(audio_path_str, manifest_dir)
                if not resolved.is_file():
                    violations.append(
                        f"Line {line_no}: audio_path does not exist: '{audio_path_str}'"
                    )
                    line_has_error = True

            if line_has_error:
                continue

            known_keys = set(REQUIRED_FIELDS) | {"teacher_model_id", "anti_distill_free"}
            extra = {k: v for k, v in data.items() if k not in known_keys}
            record = ManifestRecord(
                id=fields["id"],
                audio_path=fields["audio_path"],
                text=fields["text"],
                language=fields["language"],
                speaker_id=fields["speaker_id"],
                source_id=fields["source_id"],
                license=fields["license"],
                provenance=fields["provenance"],
                teacher_model_id=teacher_model_id,
                anti_distill_free=anti_distill_free,
                extra=extra,
            )
            records.append(record)
            speaker_set.add(record.speaker_id)
            provenance_counts[record.provenance] = provenance_counts.get(record.provenance, 0) + 1

    if violations:
        raise ComplianceError(
            f"Manifest '{path}' failed DATA_POLICY.md compliance check "
            f"({len(violations)} violation(s))",
            violations=violations,
        )

    if not records:
        raise ComplianceError(
            f"Manifest '{path}' contains no valid records",
            violations=[f"Manifest '{path}' is empty"],
        )

    return ValidationSummary(
        total_records=len(records),
        speaker_ids=sorted(speaker_set),
        provenance_counts=dict(sorted(provenance_counts.items())),
        records=records,
    )
