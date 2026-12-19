# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-FFmpeg audio conditioning, single-source JS G2P batching, and ModernBERT caching."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly
from torch import Tensor, nn

from kbertvits.model.config import VITSConfig, tiny_24k_config
from kbertvits.model.spectral import SpecExtractor

from .manifest import ManifestRecord, resolve_audio_path, validate_manifest


@dataclass(frozen=True)
class PreprocessSummary:
    """Summary of offline dataset preprocessing and feature caching."""

    total_records: int
    kept_records: int
    skipped_duration: int
    skipped_silent: int
    skipped_g2p: int
    num_speakers: int
    sample_rate: int
    cache_dir: str
    index_path: str
    meta_path: str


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


def load_audio_mono(audio_path: str | Path, target_sample_rate: int = 24000) -> np.ndarray:
    """Load an audio file as 1D float32 mono resampled to ``target_sample_rate`` (zero FFmpeg)."""
    if target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive, got {target_sample_rate}")

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, src_sr = sf.read(str(path), dtype="float32", always_2d=False)
    except (sf.SoundFileError, RuntimeError, OSError):
        audio, src_sr = _read_wav_stdlib(path)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array from '{path}', got shape {arr.shape}")

    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"Audio file '{path}' contains NaN or Inf samples")

    if int(src_sr) != int(target_sample_rate):
        gcd = math.gcd(int(target_sample_rate), int(src_sr))
        up = int(target_sample_rate) // gcd
        down = int(src_sr) // gcd
        arr = resample_poly(arr, up, down).astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)


def trim_leading_trailing_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    top_db: float = 35.0,
    pad_ms: float = 60.0,
) -> np.ndarray:
    """Trim long leading/trailing silence while preserving ``pad_ms`` natural breath margins."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = np.asarray(audio, dtype=np.float32)
    n_samples = arr.size
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    frame_length = max(1, round(sample_rate * 0.02))  # 20 ms window
    hop_length = max(1, frame_length // 4)  # 5 ms hop
    pad_samples = max(0, round(sample_rate * pad_ms / 1000.0))

    if n_samples < frame_length:
        abs_arr = np.abs(arr)
        ref = float(np.max(abs_arr))
        if ref <= 1e-8:
            return arr.copy()
        threshold = ref * (10.0 ** (-top_db / 20.0))
        active = np.flatnonzero(abs_arr >= threshold)
        if active.size == 0:
            return arr.copy()
        trim_start = max(0, int(active[0]) - pad_samples)
        trim_end = min(n_samples, int(active[-1]) + 1 + pad_samples)
        return np.ascontiguousarray(arr[trim_start:trim_end], dtype=np.float32)

    frames = sliding_window_view(arr, frame_length)[::hop_length]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    ref = float(np.max(frame_rms))
    if ref <= 1e-8:
        return arr.copy()

    threshold = ref * (10.0 ** (-top_db / 20.0))
    active_frames = np.flatnonzero(frame_rms >= threshold)
    if active_frames.size == 0:
        return arr.copy()

    first_frame_idx = int(active_frames[0])
    last_frame_idx = int(active_frames[-1])

    first_start = first_frame_idx * hop_length
    first_slice = np.abs(arr[first_start : min(n_samples, first_start + frame_length)])
    first_hits = np.flatnonzero(first_slice >= threshold)
    onset = first_start + (int(first_hits[0]) if first_hits.size > 0 else 0)

    last_start = last_frame_idx * hop_length
    last_end = min(n_samples, last_start + frame_length)
    last_slice = np.abs(arr[last_start:last_end])
    last_hits = np.flatnonzero(last_slice >= threshold)
    offset = last_start + int(last_hits[-1]) + 1 if last_hits.size > 0 else last_end

    trim_start = max(0, onset - pad_samples)
    trim_end = min(n_samples, offset + pad_samples)
    if trim_end <= trim_start:
        return arr.copy()
    return np.ascontiguousarray(arr[trim_start:trim_end], dtype=np.float32)


def normalize_loudness(
    audio: np.ndarray,
    *,
    target_dbfs: float = -20.0,
    peak_limit: float = 0.95,
) -> np.ndarray:
    """Normalize RMS loudness to ``target_dbfs`` and attenuate cleanly to ``peak_limit``."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms <= 1e-8:
        return arr.copy()

    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = arr.astype(np.float64) * (target_rms / rms)

    if peak_limit > 0.0:
        peak = float(np.max(np.abs(scaled)))
        if peak > peak_limit:
            scaled *= peak_limit / peak
        scaled = np.clip(scaled, -peak_limit, peak_limit)

    return np.ascontiguousarray(scaled, dtype=np.float32)


def _default_runtime_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "runtime"


def run_g2p_batch(
    records: Sequence[ManifestRecord],
    *,
    runtime_dir: str | Path | None = None,
    timeout_sec: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """Invoke single-source ``runtime/g2p-batch.mjs`` once in a single Node subprocess."""
    if not records:
        return {}

    rt_dir = Path(runtime_dir) if runtime_dir is not None else _default_runtime_dir()
    g2p_script = rt_dir / "g2p-batch.mjs"
    if not g2p_script.is_file():
        raise FileNotFoundError(f"Single-source JS G2P script not found: {g2p_script}")

    stdin_lines = [
        json.dumps({"id": rec.id, "text": rec.text}, ensure_ascii=False) for rec in records
    ]
    payload = "\n".join(stdin_lines) + "\n"

    proc = subprocess.run(
        ["node", str(g2p_script)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"g2p-batch.mjs failed with exit code {proc.returncode}:\n{proc.stderr.strip()}"
        )

    out_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(out_lines) != len(records):
        raise RuntimeError(
            f"g2p-batch.mjs returned {len(out_lines)} lines for {len(records)} input records"
        )

    results: dict[str, dict[str, Any]] = {}
    for rec, raw_line in zip(records, out_lines, strict=True):
        parsed = json.loads(raw_line)
        if parsed.get("id") != rec.id:
            raise RuntimeError(
                f"g2p-batch.mjs id mismatch: expected {rec.id!r}, got {parsed.get('id')!r}"
            )
        phone_ids = parsed.get("phoneIds", [])
        word2ph = parsed.get("word2ph", [])
        if phone_ids and sum(word2ph) != len(phone_ids):
            raise ValueError(
                f"G2P invariant violated for '{rec.id}': "
                f"sum(word2ph)={sum(word2ph)} != len(phoneIds)={len(phone_ids)}"
            )
        results[rec.id] = parsed
    return results


def build_bert_text_and_spans(
    segments: Sequence[dict[str, Any]] | None,
    units: Sequence[dict[str, Any]] | None = None,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Build BERT input string and per-unit character spans matching ``runtime/src/tokenizer.mjs``."""
    parts: list[str] = []
    cur_len = 0
    spans: list[tuple[int, int, str]] = []

    def _ends_ascii_alpha() -> bool:
        if not parts:
            return False
        last_ch = parts[-1][-1]
        return ("a" <= last_ch <= "z") or ("A" <= last_ch <= "Z")

    if segments:
        for seg in segments:
            lang = str(seg.get("language", ""))
            seg_text = str(seg.get("text", ""))
            if lang == "zh":
                if cur_len > 0 and _ends_ascii_alpha():
                    parts.append(" ")
                    cur_len += 1
                for ch in seg_text:
                    start = cur_len
                    parts.append(ch)
                    cur_len += len(ch)
                    spans.append((start, cur_len, "zh"))
            elif lang == "en":
                for word in seg_text.split():
                    if cur_len > 0:
                        parts.append(" ")
                        cur_len += 1
                    start = cur_len
                    parts.append(word)
                    cur_len += len(word)
                    spans.append((start, cur_len, "en"))
            else:
                start = cur_len
                parts.append(seg_text)
                cur_len += len(seg_text)
                spans.append((start, cur_len, lang))
    elif units:
        for unit in units:
            lang = str(unit.get("language", ""))
            u_text = str(unit.get("text", ""))
            if lang == "zh":
                if cur_len > 0 and _ends_ascii_alpha():
                    parts.append(" ")
                    cur_len += 1
                start = cur_len
                parts.append(u_text)
                cur_len += len(u_text)
                spans.append((start, cur_len, "zh"))
            elif lang == "en":
                if cur_len > 0:
                    parts.append(" ")
                    cur_len += 1
                start = cur_len
                parts.append(u_text)
                cur_len += len(u_text)
                spans.append((start, cur_len, "en"))
            else:
                start = cur_len
                parts.append(u_text)
                cur_len += len(u_text)
                spans.append((start, cur_len, lang))

    return "".join(parts), spans


def map_offsets_to_unit_groups(
    offsets: Sequence[Sequence[int]],
    specials: Sequence[int | bool],
    spans: Sequence[tuple[int, int, str]],
) -> list[list[int]]:
    """Map tokenizer character offsets onto unit index groups matching ``runtime/src/tokenizer.mjs``."""
    groups: list[list[int]] = [[] for _ in spans]
    for tok_idx, (offset, is_special) in enumerate(zip(offsets, specials, strict=True)):
        if is_special:
            continue
        t_start, t_end = int(offset[0]), int(offset[1])
        if t_end <= t_start:
            continue

        best_en_unit = -1
        best_en_overlap = 0
        for u_idx, (u_start, u_end, u_lang) in enumerate(spans):
            overlap = min(t_end, u_end) - max(t_start, u_start)
            if overlap <= 0:
                continue
            if u_lang == "zh":
                groups[u_idx].append(tok_idx)
            elif u_lang == "en" and overlap > best_en_overlap:
                best_en_overlap = overlap
                best_en_unit = u_idx

        if best_en_unit >= 0:
            groups[best_en_unit].append(tok_idx)
    return groups


def align_bert_features(
    hidden_states: Tensor,
    groups: Sequence[Sequence[int]],
    word2ph: Sequence[int],
) -> Tensor:
    """Pool token hidden states per unit group and expand by ``word2ph`` with zero sentinels."""
    if hidden_states.ndim != 2:
        raise ValueError(
            f"Expected 2D hidden_states (seq_len, hidden_size), got shape {tuple(hidden_states.shape)}"
        )
    seq_len, hidden_size = hidden_states.shape

    if len(groups) == len(word2ph) - 2:
        full_groups: list[Sequence[int]] = [[], *groups, []]
    elif len(groups) == len(word2ph):
        full_groups = list(groups)
    else:
        raise ValueError(
            f"groups length ({len(groups)}) must match word2ph length - 2 ({len(word2ph) - 2}) "
            f"or word2ph length ({len(word2ph)})"
        )

    total_phones = sum(int(c) for c in word2ph)
    out = torch.zeros((total_phones, hidden_size), dtype=torch.float32)

    cursor = 0
    for repeat_raw, token_indices in zip(word2ph, full_groups, strict=True):
        repeat = int(repeat_raw)
        if repeat < 0:
            raise ValueError(f"word2ph counts must be non-negative, got {repeat}")
        if repeat > 0 and token_indices:
            valid = [int(i) for i in token_indices if 0 <= int(i) < seq_len]
            if valid:
                if len(valid) == 1:
                    vec = hidden_states[valid[0]].float()
                else:
                    vec = hidden_states[valid].float().mean(dim=0)
                out[cursor : cursor + repeat] = vec
        cursor += repeat

    return out


class _FallbackOffsetTokenizer:
    """Minimal character/word offset tokenizer used when a bare ``nn.Module`` stub is provided."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.pad_token_id = 0

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = True,
        return_special_tokens_mask: bool = True,
        truncation: bool = False,
    ) -> dict[str, Any]:
        del truncation
        input_ids: list[int] = [1]
        offsets: list[tuple[int, int]] = [(0, 0)]
        specials: list[int] = [1]

        for idx, ch in enumerate(text):
            if ch.isspace():
                continue
            tok_id = 4 + (ord(ch) % (self.vocab_size - 4))
            input_ids.append(tok_id)
            offsets.append((idx, idx + 1))
            specials.append(0)

        input_ids.append(2)
        offsets.append((0, 0))
        specials.append(1)

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        if return_special_tokens_mask:
            out["special_tokens_mask"] = specials
        return out


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _tokenize_with_offsets(
    tokenizer: Any,
    text: str,
) -> tuple[list[int], list[int], list[tuple[int, int]], list[int]]:
    if hasattr(tokenizer, "encode_with_offsets"):
        encoded = tokenizer.encode_with_offsets(text)
        input_ids = [int(x) for x in encoded["input_ids"]]
        attention_mask = [int(x) for x in encoded["attention_mask"]]
        offsets_raw = encoded.get("offset_mapping", encoded.get("offsets", []))
        specials_raw = encoded.get("special_tokens_mask", encoded.get("specials", []))
    else:
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=False,
        )
        input_ids = [int(x) for x in encoded["input_ids"]]
        attention_mask = [int(x) for x in encoded["attention_mask"]]
        offsets_raw = encoded["offset_mapping"]
        specials_raw = encoded["special_tokens_mask"]

    offsets = [(int(o[0]), int(o[1])) for o in offsets_raw]
    specials = [int(bool(s)) for s in specials_raw]
    return input_ids, attention_mask, offsets, specials


def _extract_hidden_states(output: Any) -> Tensor:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        return output[0]
    if isinstance(output, Tensor):
        return output
    raise TypeError(f"Unsupported BERT encoder output type: {type(output).__name__}")


def _resolve_bert_backend(
    bert_model_or_path: Any,
    *,
    device: str = "auto",
) -> tuple[nn.Module, Any, torch.device] | None:
    if bert_model_or_path is None:
        return None

    target_device = _resolve_device(device)

    if isinstance(bert_model_or_path, tuple) and len(bert_model_or_path) == 2:
        model, tokenizer = bert_model_or_path
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"Expected (nn.Module, tokenizer) tuple, got {type(model).__name__} as first element"
            )
        model = model.eval().to(target_device)
        return model, tokenizer, target_device

    if isinstance(bert_model_or_path, nn.Module):
        model = bert_model_or_path.eval().to(target_device)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 256))
            tokenizer = _FallbackOffsetTokenizer(vocab_size=vocab_size)
        return model, tokenizer, target_device

    if isinstance(bert_model_or_path, (str, Path)):
        from transformers import AutoModel, AutoTokenizer

        model_ref = str(bert_model_or_path)
        tokenizer = AutoTokenizer.from_pretrained(model_ref, use_fast=True)
        model = AutoModel.from_pretrained(model_ref)
        if hasattr(model, "config") and hasattr(model.config, "reference_compile"):
            model.config.reference_compile = False
        model = model.eval().to(target_device)
        return model, tokenizer, target_device

    raise TypeError(
        "bert_model_or_path must be None, str, pathlib.Path, nn.Module, or (nn.Module, tokenizer), "
        f"got {type(bert_model_or_path).__name__}"
    )


@torch.inference_mode()
def _compute_bert_features_batch(
    g2p_rows: Sequence[dict[str, Any]],
    *,
    bert_channels: int,
    backend: tuple[nn.Module, Any, torch.device] | None,
    batch_size: int = 16,
) -> list[Tensor]:
    """Compute aligned ``[T_phone, bert_channels]`` float16 BERT tensors for each G2P row."""
    if backend is None:
        return [
            torch.zeros((len(row["phoneIds"]), bert_channels), dtype=torch.float16)
            for row in g2p_rows
        ]

    model, tokenizer, device = backend
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    prepared: list[tuple[list[int], list[int], list[list[int]], list[int]]] = []
    for row in g2p_rows:
        bert_text, spans = build_bert_text_and_spans(row.get("segments"), row.get("units"))
        word2ph = [int(c) for c in row["word2ph"]]
        if len(spans) != len(word2ph) - 2:
            raise ValueError(
                f"Unit span count ({len(spans)}) does not match word2ph - 2 ({len(word2ph) - 2}) "
                f"for id={row.get('id')!r}"
            )
        if not bert_text:
            prepared.append(([], [], [[] for _ in spans], word2ph))
            continue
        input_ids, attention_mask, offsets, specials = _tokenize_with_offsets(tokenizer, bert_text)
        groups = map_offsets_to_unit_groups(offsets, specials, spans)
        prepared.append((input_ids, attention_mask, groups, word2ph))

    results: list[Tensor] = [
        torch.zeros((sum(word2ph), bert_channels), dtype=torch.float16)
        for _, _, _, word2ph in prepared
    ]

    non_empty_indices = [idx for idx, item in enumerate(prepared) if len(item[0]) > 0]
    for start in range(0, len(non_empty_indices), max(1, batch_size)):
        chunk_indices = non_empty_indices[start : start + max(1, batch_size)]
        max_len = max(len(prepared[i][0]) for i in chunk_indices)
        batch_ids = torch.full((len(chunk_indices), max_len), pad_id, dtype=torch.long)
        batch_mask = torch.zeros((len(chunk_indices), max_len), dtype=torch.long)

        for b_idx, item_idx in enumerate(chunk_indices):
            ids, mask, _, _ = prepared[item_idx]
            seq_len = len(ids)
            batch_ids[b_idx, :seq_len] = torch.tensor(ids, dtype=torch.long)
            batch_mask[b_idx, :seq_len] = torch.tensor(mask, dtype=torch.long)

        out = model(
            input_ids=batch_ids.to(device),
            attention_mask=batch_mask.to(device),
        )
        hidden = _extract_hidden_states(out).float().cpu()
        if hidden.ndim != 3 or hidden.shape[-1] != bert_channels:
            raise ValueError(
                f"BERT encoder returned hidden states of shape {tuple(hidden.shape)}, "
                f"expected last dimension {bert_channels}"
            )

        for b_idx, item_idx in enumerate(chunk_indices):
            ids, _, groups, word2ph = prepared[item_idx]
            seq_len = len(ids)
            aligned = align_bert_features(hidden[b_idx, :seq_len], groups, word2ph)
            results[item_idx] = aligned.to(dtype=torch.float16).contiguous()

    return results


def _validate_safe_item_id(record_id: str) -> str:
    if not record_id or "/" in record_id or "\\" in record_id or ".." in record_id or "\x00" in record_id:
        raise ValueError(f"Unsafe manifest record id for cache filename: {record_id!r}")
    return record_id


def preprocess_dataset(
    manifest_path: str | Path,
    cache_dir: str | Path,
    *,
    config: VITSConfig | None = None,
    bert_model_or_path: Any = None,
    runtime_dir: str | Path | None = None,
    trim_silence: bool = True,
    trim_top_db: float = 35.0,
    trim_pad_ms: float = 60.0,
    target_dbfs: float | None = -20.0,
    peak_limit: float = 0.95,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 20.0,
    min_rms: float = 1e-4,
    device: str = "auto",
    bert_batch_size: int = 16,
    g2p_timeout_sec: float = 120.0,
) -> PreprocessSummary:
    """Validate compliance, condition audio, run single-source JS G2P, and cache training features.

    Non-compliant manifests fail immediately via ``ComplianceError`` before ``cache_dir`` is created.
    """
    manifest_file = Path(manifest_path)
    validation = validate_manifest(manifest_file, check_audio_exists=True)

    cfg = copy.deepcopy(config) if config is not None else tiny_24k_config()
    cfg.resolve_dimensions()
    sample_rate = int(cfg.mel.sample_rate)
    hop_length = int(cfg.mel.hop_length)
    bert_channels = int(cfg.text_encoder.bert_channels)

    for rec in validation.records:
        _validate_safe_item_id(rec.id)

    # 1. Condition audio (mono resample, silence check, optional trim, duration filter, loudness norm)
    conditioned: list[tuple[ManifestRecord, np.ndarray]] = []
    skipped_silent = 0
    skipped_duration = 0

    for rec in validation.records:
        audio_file = resolve_audio_path(rec.audio_path, manifest_file.parent)
        audio = load_audio_mono(audio_file, target_sample_rate=sample_rate)
        if audio.size == 0:
            skipped_silent += 1
            continue

        raw_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if raw_rms < min_rms:
            skipped_silent += 1
            continue

        if trim_silence:
            audio = trim_leading_trailing_silence(
                audio,
                sample_rate,
                top_db=trim_top_db,
                pad_ms=trim_pad_ms,
            )

        duration_sec = audio.size / float(sample_rate)
        if duration_sec < min_duration_sec or duration_sec > max_duration_sec:
            skipped_duration += 1
            continue

        trimmed_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if trimmed_rms < min_rms:
            skipped_silent += 1
            continue

        if target_dbfs is not None:
            audio = normalize_loudness(audio, target_dbfs=target_dbfs, peak_limit=peak_limit)

        n_frames = audio.size // hop_length
        if n_frames <= 0:
            skipped_duration += 1
            continue
        audio = np.ascontiguousarray(audio[: n_frames * hop_length], dtype=np.float32)
        conditioned.append((rec, audio))

    # 2. Single-subprocess batch G2P via runtime/g2p-batch.mjs
    g2p_by_id = run_g2p_batch(
        [rec for rec, _ in conditioned],
        runtime_dir=runtime_dir,
        timeout_sec=g2p_timeout_sec,
    )

    kept_entries: list[tuple[ManifestRecord, np.ndarray, dict[str, Any]]] = []
    skipped_g2p = 0
    for rec, audio in conditioned:
        g2p_row = g2p_by_id[rec.id]
        phone_ids = g2p_row.get("phoneIds", [])
        if not phone_ids:
            skipped_g2p += 1
            continue
        kept_entries.append((rec, audio, g2p_row))

    # 3. Extract aligned ModernBERT features
    backend = _resolve_bert_backend(bert_model_or_path, device=device)
    bert_features = _compute_bert_features_batch(
        [g2p_row for _, _, g2p_row in kept_entries],
        bert_channels=bert_channels,
        backend=backend,
        batch_size=bert_batch_size,
    )

    # 4. Compute linear spectrograms and write cache artifacts
    out_dir = Path(cache_dir)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    kept_speakers = sorted({rec.speaker_id for rec, _, _ in kept_entries})
    speaker_to_id = {spk: idx for idx, spk in enumerate(kept_speakers)}
    if kept_speakers:
        cfg.speaker_encoder.num_speakers = len(kept_speakers)
        cfg.resolve_dimensions()

    spec_extractor = SpecExtractor(cfg.mel).eval()
    index_path = out_dir / "index.jsonl"
    meta_path = out_dir / "meta.json"

    with index_path.open("w", encoding="utf-8") as index_handle:
        for (rec, audio_np, g2p_row), bert_t in zip(kept_entries, bert_features, strict=True):
            audio_t = torch.from_numpy(audio_np).float().contiguous()
            with torch.inference_mode():
                spec_t = spec_extractor(audio_t.unsqueeze(0)).squeeze(0).float().contiguous()

            phone_ids_t = torch.tensor(g2p_row["phoneIds"], dtype=torch.int64)
            num_frames = int(spec_t.shape[1])
            speaker_index = speaker_to_id[rec.speaker_id]

            item_rel_path = f"items/{rec.id}.pt"
            item_path = out_dir / item_rel_path
            torch.save(
                {
                    "id": rec.id,
                    "audio": audio_t,
                    "spec": spec_t,
                    "phone_ids": phone_ids_t,
                    "bert": bert_t,
                    "speaker_index": speaker_index,
                    "speaker_id": rec.speaker_id,
                    "num_frames": num_frames,
                    "text": rec.text,
                    "norm_text": str(g2p_row.get("normText", "")),
                },
                item_path,
            )

            index_row = {
                "id": rec.id,
                "item_path": item_rel_path,
                "speaker_id": rec.speaker_id,
                "speaker_index": speaker_index,
                "language": rec.language,
                "source_id": rec.source_id,
                "license": rec.license,
                "provenance": rec.provenance,
                "num_frames": num_frames,
                "num_phones": int(phone_ids_t.numel()),
                "duration_sec": round(audio_t.numel() / float(sample_rate), 6),
                "text": rec.text,
                "norm_text": str(g2p_row.get("normText", "")),
            }
            index_handle.write(json.dumps(index_row, ensure_ascii=False) + "\n")

    meta_payload = {
        "speaker_to_id": speaker_to_id,
        "num_speakers": len(speaker_to_id),
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "bert_channels": bert_channels,
        "n_fft": int(cfg.mel.n_fft),
        "config": asdict(cfg),
    }
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreprocessSummary(
        total_records=validation.total_records,
        kept_records=len(kept_entries),
        skipped_duration=skipped_duration,
        skipped_silent=skipped_silent,
        skipped_g2p=skipped_g2p,
        num_speakers=len(speaker_to_id),
        sample_rate=sample_rate,
        cache_dir=str(out_dir),
        index_path=str(index_path),
        meta_path=str(meta_path),
    )
