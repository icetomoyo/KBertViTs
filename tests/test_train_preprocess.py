# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 6 tests: DATA_POLICY manifest compliance gate and zero-FFmpeg preprocessing."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from kbertvits.model import tiny_24k_config
from kbertvits.train import (
    ALLOWED_LICENSES,
    ALLOWED_PROVENANCE,
    ALLOWED_TEACHER_LICENSES,
    ComplianceError,
    ManifestRecord,
    PreprocessSummary,
    ValidationSummary,
    load_audio_mono,
    normalize_loudness,
    preprocess_dataset,
    trim_leading_trailing_silence,
    validate_manifest,
)


def _write_pcm16_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    """Write a pure PCM-16 WAV using stdlib wave (zero FFmpeg)."""
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_sine_with_silence(
    sample_rate: int,
    *,
    lead_sec: float = 0.0,
    tone_sec: float = 0.8,
    trail_sec: float = 0.0,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
) -> np.ndarray:
    lead = np.zeros(round(lead_sec * sample_rate), dtype=np.float32)
    n_tone = round(tone_sec * sample_rate)
    t = np.arange(n_tone, dtype=np.float32) / float(sample_rate)
    tone = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    trail = np.zeros(round(trail_sec * sample_rate), dtype=np.float32)
    return np.concatenate([lead, tone, trail])


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class _StubOffsetTokenizer:
    """Deterministic offline tokenizer splitting English words into 2-char subwords."""

    pad_token_id = 0

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = True,
        return_special_tokens_mask: bool = True,
        truncation: bool = False,
    ) -> dict[str, Any]:
        del truncation
        input_ids: list[int] = [1]  # [CLS]
        offsets: list[tuple[int, int]] = [(0, 0)]
        specials: list[int] = [1]

        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isascii() and ch.isalnum():
                start = i
                while i < n and text[i].isascii() and text[i].isalnum():
                    i += 1
                # Split word into chunks of up to 2 chars to exercise multi-subword pooling.
                pos = start
                while pos < i:
                    end = min(pos + 2, i)
                    chunk = text[pos:end]
                    tok_id = 10 + (sum(ord(c) for c in chunk) % 100)
                    input_ids.append(tok_id)
                    offsets.append((pos, end))
                    specials.append(0)
                    pos = end
            else:
                tok_id = 10 + (ord(ch) % 100)
                input_ids.append(tok_id)
                offsets.append((i, i + 1))
                specials.append(0)
                i += 1

        input_ids.append(2)  # [SEP]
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


class _StubBertEncoder(nn.Module):
    """Lightweight deterministic BERT encoder stub returning last_hidden_state."""

    def __init__(self, hidden_size: int = 256, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = type(
            "StubConfig",
            (),
            {"hidden_size": hidden_size, "vocab_size": vocab_size},
        )()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            # Deterministic non-zero rows keyed by token ID.
            arange = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)
            dims = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0)
            self.emb.weight.copy_(torch.sin(0.1 * (arange + 1.0) + 0.05 * (dims + 1.0)))

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Any:
        del attention_mask
        hidden = self.emb(input_ids % self.config.vocab_size)
        return type("StubOutput", (), {"last_hidden_state": hidden})()


# ---------------------------------------------------------------------------
# Compliance Gate Tests (validate_manifest)
# ---------------------------------------------------------------------------


def test_validate_manifest_accepts_valid_mixed_provenance(tmp_path: Path) -> None:
    wav_a = _write_pcm16_wav(tmp_path / "a.wav", _make_sine_with_silence(24000, tone_sec=0.5))
    wav_b = _write_pcm16_wav(tmp_path / "b.wav", _make_sine_with_silence(24000, tone_sec=0.5))
    _write_pcm16_wav(tmp_path / "c.wav", _make_sine_with_silence(24000, tone_sec=0.5))

    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        [
            {
                "id": "utt_001",
                "audio_path": str(wav_a),
                "text": "你好世界。",
                "language": "zh",
                "speaker_id": "spk_zh",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            },
            {
                "id": "utt_002",
                "audio_path": str(wav_b),
                "text": "Hello from studio.",
                "language": "en",
                "speaker_id": "spk_actor",
                "source_id": "kodax_contract_001",
                "license": "Commercial-Licensed",
                "provenance": "licensed_actor",
            },
            {
                "id": "utt_003",
                "audio_path": "c.wav",  # relative to manifest directory
                "text": "帮我合并 API PR。",
                "language": "mix",
                "speaker_id": "spk_actor",
                "source_id": "kodax_distill_v1",
                "license": "MIT",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/open-tts-apache2",
                "anti_distill_free": True,
            },
        ],
    )

    assert "Apache-2.0" in ALLOWED_LICENSES
    assert "synthetic_open" in ALLOWED_PROVENANCE

    summary = validate_manifest(manifest, check_audio_exists=True)
    assert isinstance(summary, ValidationSummary)
    assert summary.total_records == 3
    assert summary.speaker_ids == ["spk_actor", "spk_zh"]
    assert summary.provenance_counts == {
        "licensed_actor": 1,
        "real_public": 1,
        "synthetic_open": 1,
    }
    assert all(isinstance(r, ManifestRecord) for r in summary.records)


def test_validate_manifest_rejects_disallowed_licenses_missing_fields_and_duplicates(
    tmp_path: Path,
) -> None:
    manifest = _write_jsonl(
        tmp_path / "bad_licenses.jsonl",
        [
            {
                # line 1: missing text and speaker_id
                "id": "utt_1",
                "audio_path": "a.wav",
                "text": "",
                "language": "zh",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            },
            {
                # line 2: CC-BY-NC-SA-4.0
                "id": "utt_2",
                "audio_path": "b.wav",
                "text": "测试",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "public_nc",
                "license": "CC-BY-NC-SA-4.0",
                "provenance": "real_public",
            },
            {
                # line 3: GPL-3.0
                "id": "utt_3",
                "audio_path": "c.wav",
                "text": "test",
                "language": "en",
                "speaker_id": "spk1",
                "source_id": "gpl_corpus",
                "license": "GPL-3.0",
                "provenance": "real_public",
            },
            {
                # line 4: duplicate id + unsupported language
                "id": "utt_2",
                "audio_path": "d.wav",
                "text": "hello",
                "language": "ja",
                "speaker_id": "spk1",
                "source_id": "aishell3",
                "license": "MIT",
                "provenance": "real_public",
            },
        ],
    )

    with pytest.raises(ComplianceError) as exc_info:
        validate_manifest(manifest)

    violations = exc_info.value.violations
    joined = "\n".join(violations)
    assert "line 1" in joined.lower()
    assert "line 2" in joined.lower()
    assert "line 3" in joined.lower()
    assert "line 4" in joined.lower()
    assert "CC-BY-NC-SA-4.0" in joined
    assert "GPL-3.0" in joined
    assert "duplicate" in joined.lower()


def test_validate_manifest_rejects_non_compliant_synthetic_open(tmp_path: Path) -> None:
    manifest = _write_jsonl(
        tmp_path / "bad_synth.jsonl",
        [
            {
                # line 1: anti_distill_free is False
                "id": "s1",
                "audio_path": "s1.wav",
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "Apache-2.0",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/teacher",
                "anti_distill_free": False,
            },
            {
                # line 2: missing teacher_model_id
                "id": "s2",
                "audio_path": "s2.wav",
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "Apache-2.0",
                "provenance": "synthetic_open",
                "anti_distill_free": True,
            },
            {
                # line 3: anti_distill_free is truthy string, not boolean True
                "id": "s3",
                "audio_path": "s3.wav",
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "MIT",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/teacher",
                "anti_distill_free": "true",
            },
        ],
    )

    with pytest.raises(ComplianceError) as exc_info:
        validate_manifest(manifest)

    joined = "\n".join(exc_info.value.violations)
    joined_lower = joined.lower()
    assert "line 1" in joined_lower
    assert "line 2" in joined_lower
    assert "line 3" in joined_lower
    assert "anti_distill_free" in joined_lower
    assert "teacher_model_id" in joined_lower
    assert "{raw_anti_distill" not in joined
    assert "got False" in joined
    assert "got 'true'" in joined


def test_validate_manifest_enforces_teacher_license_allowlist_for_synthetic_open(
    tmp_path: Path,
) -> None:
    assert ALLOWED_TEACHER_LICENSES == frozenset({"Apache-2.0", "MIT"})

    ok_manifest = _write_jsonl(
        tmp_path / "ok_synth.jsonl",
        [
            {
                "id": "ok_apache",
                "audio_path": "a.wav",
                "text": "你好世界。",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "Apache-2.0",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/open-teacher-apache",
                "anti_distill_free": True,
            },
            {
                "id": "ok_mit",
                "audio_path": "b.wav",
                "text": "Hello world.",
                "language": "en",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "MIT",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/open-teacher-mit",
                "anti_distill_free": True,
            },
        ],
    )
    summary = validate_manifest(ok_manifest)
    assert summary.total_records == 2

    bad_manifest = _write_jsonl(
        tmp_path / "bad_synth_license.jsonl",
        [
            {
                "id": "bad_ccby",
                "audio_path": "c.wav",
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "CC-BY-4.0",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/teacher-ccby",
                "anti_distill_free": True,
            },
            {
                "id": "bad_commercial",
                "audio_path": "d.wav",
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk1",
                "source_id": "open_synth",
                "license": "Commercial-Licensed",
                "provenance": "synthetic_open",
                "teacher_model_id": "org/teacher-comm",
                "anti_distill_free": True,
            },
        ],
    )
    with pytest.raises(ComplianceError) as exc_info:
        validate_manifest(bad_manifest)

    joined = "\n".join(exc_info.value.violations)
    assert "Line 1" in joined
    assert "Line 2" in joined
    assert "DATA_POLICY.md §2.3.1" in joined
    assert "CC-BY-4.0" in joined
    assert "Commercial-Licensed" in joined


def test_validate_manifest_rejects_blocked_commercial_and_game_rip_sources(
    tmp_path: Path,
) -> None:
    blocked_sources = [
        "game_rip_char01",
        "commercial_tts_batch",
        "openai_tts_alloy",
        "elevenlabs_clone",
        "azure_tts_xiaoxiao",
        "volcengine_doubao",
        "minimax_speech",
        "cosyvoice_cloud_api",
        "unlicensed_scrape",
        "cc-by-nc_dataset",
        "cc-by-sa_dataset",
    ]
    rows = [
        {
            "id": f"blk_{idx}",
            "audio_path": f"{idx}.wav",
            "text": "测试文本",
            "language": "zh",
            "speaker_id": "spk0",
            "source_id": src,
            "license": "Apache-2.0",
            "provenance": "real_public",
        }
        for idx, src in enumerate(blocked_sources, start=1)
    ]
    manifest = _write_jsonl(tmp_path / "blocked.jsonl", rows)

    with pytest.raises(ComplianceError) as exc_info:
        validate_manifest(manifest)

    joined = "\n".join(exc_info.value.violations).lower()
    for line_no in range(1, len(blocked_sources) + 1):
        assert f"line {line_no}" in joined


def test_validate_manifest_checks_audio_existence_and_rejects_empty(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "empty.jsonl"
    empty_manifest.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ComplianceError):
        validate_manifest(empty_manifest)

    missing_audio_manifest = _write_jsonl(
        tmp_path / "missing_audio.jsonl",
        [
            {
                "id": "m1",
                "audio_path": str(tmp_path / "does_not_exist.wav"),
                "text": "你好",
                "language": "zh",
                "speaker_id": "spk0",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            }
        ],
    )
    with pytest.raises(ComplianceError) as exc_info:
        validate_manifest(missing_audio_manifest, check_audio_exists=True)
    assert "line 1" in "\n".join(exc_info.value.violations).lower()


# ---------------------------------------------------------------------------
# Audio Conditioning Tests
# ---------------------------------------------------------------------------


def test_load_audio_mono_resamples_stereo_to_target_sample_rate(tmp_path: Path) -> None:
    sr_in = 48000
    mono = _make_sine_with_silence(sr_in, tone_sec=0.5, amplitude=0.4)
    stereo = np.stack([mono, mono * 0.5], axis=1)
    wav_path = _write_pcm16_wav(tmp_path / "stereo_48k.wav", stereo, sample_rate=sr_in, channels=2)

    out = load_audio_mono(wav_path, target_sample_rate=24000)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert abs(len(out) - 12000) <= 4
    assert np.isfinite(out).all()


def test_trim_leading_trailing_silence_preserves_breath_margin_and_non_silent_speech() -> None:
    sr = 24000
    padded = _make_sine_with_silence(
        sr, lead_sec=0.5, tone_sec=0.8, trail_sec=0.5, amplitude=0.3
    )
    trimmed = trim_leading_trailing_silence(padded, sr, top_db=35.0, pad_ms=60.0)

    expected_sec = 0.8 + 2.0 * 0.06  # 0.92 s
    actual_sec = len(trimmed) / sr
    assert actual_sec < len(padded) / sr - 0.7
    assert abs(actual_sec - expected_sec) < 0.03

    # Speech with no leading/trailing silence must not be cut.
    no_silence = _make_sine_with_silence(sr, lead_sec=0.0, tone_sec=0.6, trail_sec=0.0)
    kept = trim_leading_trailing_silence(no_silence, sr, top_db=35.0, pad_ms=60.0)
    assert len(kept) == len(no_silence)


def test_normalize_loudness_hits_target_dbfs_and_respects_peak_limit() -> None:
    sr = 24000
    quiet = _make_sine_with_silence(sr, tone_sec=0.5, amplitude=0.02)
    loud = _make_sine_with_silence(sr, tone_sec=0.5, amplitude=0.8)

    for wav in (quiet, loud):
        norm = normalize_loudness(wav, target_dbfs=-20.0, peak_limit=0.95)
        rms = float(np.sqrt(np.mean(np.square(norm, dtype=np.float64))))
        dbfs = 20.0 * math.log10(rms)
        assert abs(dbfs - (-20.0)) < 0.1
        assert float(np.max(np.abs(norm))) <= 0.95

    # High crest-factor spike must be peak-limited without exceeding 0.95.
    spiky = np.zeros(24000, dtype=np.float32)
    spiky[1000] = 0.8
    spiky[1001] = -0.8
    norm_spiky = normalize_loudness(spiky, target_dbfs=-20.0, peak_limit=0.95)
    assert float(np.max(np.abs(norm_spiky))) <= 0.95 + 1e-6


# ---------------------------------------------------------------------------
# Full Preprocessing Cache Tests (Real runtime/g2p-batch.mjs + BERT Stub)
# ---------------------------------------------------------------------------


def test_preprocess_dataset_end_to_end_with_real_g2p_and_bert_stub(tmp_path: Path) -> None:
    cfg = tiny_24k_config(num_speakers=4)
    # 1. Mixed ZH/EN utterance with 0.45s leading & trailing silence at 16 kHz, quiet amplitude.
    wav_mix = _write_pcm16_wav(
        tmp_path / "mix_16k.wav",
        _make_sine_with_silence(16000, lead_sec=0.45, tone_sec=0.9, trail_sec=0.45, amplitude=0.04),
        sample_rate=16000,
    )
    # 2. English utterance with 0.35s leading & trailing silence at 44.1 kHz, loud amplitude.
    wav_en = _write_pcm16_wav(
        tmp_path / "en_44k.wav",
        _make_sine_with_silence(44100, lead_sec=0.35, tone_sec=0.7, trail_sec=0.35, amplitude=0.7),
        sample_rate=44100,
    )
    # 3. Near-silent clip -> should be skipped cleanly.
    wav_silent = _write_pcm16_wav(
        tmp_path / "silent.wav",
        np.zeros(24000, dtype=np.float32),
        sample_rate=24000,
    )
    # 4. Too-short clip (0.1 s < 0.3 s) -> should be skipped cleanly.
    wav_short = _write_pcm16_wav(
        tmp_path / "short.wav",
        _make_sine_with_silence(24000, tone_sec=0.1, amplitude=0.3),
        sample_rate=24000,
    )

    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        [
            {
                "id": "utt_mix",
                "audio_path": str(wav_mix),
                "text": "你好，帮我把 API v0.1.39 的 PR 合并一下",
                "language": "mix",
                "speaker_id": "spk_b",
                "source_id": "kodax_actor_001",
                "license": "Commercial-Licensed",
                "provenance": "licensed_actor",
            },
            {
                "id": "utt_en",
                "audio_path": str(wav_en),
                "text": "Hello world, welcome to KBertViTs.",
                "language": "en",
                "speaker_id": "spk_a",
                "source_id": "libritts_r",
                "license": "CC-BY-4.0",
                "provenance": "real_public",
            },
            {
                "id": "utt_silent",
                "audio_path": str(wav_silent),
                "text": "静音测试",
                "language": "zh",
                "speaker_id": "spk_a",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            },
            {
                "id": "utt_short",
                "audio_path": str(wav_short),
                "text": "短音频",
                "language": "zh",
                "speaker_id": "spk_b",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            },
        ],
    )

    cache_dir = tmp_path / "cache"
    stub_encoder = _StubBertEncoder(hidden_size=cfg.text_encoder.bert_channels)
    stub_tokenizer = _StubOffsetTokenizer()

    summary = preprocess_dataset(
        manifest,
        cache_dir,
        config=cfg,
        bert_model_or_path=(stub_encoder, stub_tokenizer),
        trim_silence=True,
        target_dbfs=-20.0,
    )

    assert isinstance(summary, PreprocessSummary)
    assert summary.total_records == 4
    assert summary.kept_records == 2
    assert summary.skipped_silent == 1
    assert summary.skipped_duration == 1
    assert summary.skipped_g2p == 0
    assert summary.num_speakers == 2
    assert summary.sample_rate == 24000

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["speaker_to_id"] == {"spk_a": 0, "spk_b": 1}
    assert meta["sample_rate"] == 24000
    assert meta["hop_length"] == cfg.mel.hop_length
    assert meta["config"]["mel"]["sample_rate"] == 24000
    assert meta["config"]["text_encoder"]["bert_channels"] == 256

    index_lines = [
        json.loads(line)
        for line in (cache_dir / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(index_lines) == 2
    by_id = {row["id"]: row for row in index_lines}
    assert set(by_id) == {"utt_mix", "utt_en"}
    for row in index_lines:
        for field_name in (
            "audio_path",
            "source_id",
            "license",
            "provenance",
            "teacher_model_id",
            "anti_distill_free",
            "language",
            "text",
        ):
            assert field_name in row
    # index.jsonl must itself pass DATA_POLICY.md validation (without re-requiring source audio).
    index_validation = validate_manifest(cache_dir / "index.jsonl", check_audio_exists=False)
    assert index_validation.total_records == 2

    # Inspect utt_mix cached .pt item
    mix_item = torch.load(cache_dir / "items" / "utt_mix.pt", weights_only=True)
    audio = mix_item["audio"]
    spec = mix_item["spec"]
    phone_ids = mix_item["phone_ids"]
    bert = mix_item["bert"]

    # Trimmed from 1.8 s down to ~0.9s + 2*0.06s = ~1.02s
    dur_sec = audio.numel() / 24000.0
    assert 0.95 <= dur_sec <= 1.12, f"Expected trimmed duration ~1.02s, got {dur_sec:.3f}s"

    # Loudness normalized to ~-20 dBFS and peak <= 0.95
    rms = float(torch.sqrt(torch.mean(audio.float() ** 2)).item())
    dbfs = 20.0 * math.log10(rms)
    assert abs(dbfs - (-20.0)) < 0.2, f"Expected ~-20 dBFS, got {dbfs:.2f} dBFS"
    assert float(audio.abs().max().item()) <= 0.95 + 1e-6

    # Exact tensor shapes, dtypes, finiteness
    assert spec.shape == (cfg.mel.n_fft // 2 + 1, mix_item["num_frames"])
    assert audio.numel() == mix_item["num_frames"] * cfg.mel.hop_length
    assert phone_ids.ndim == 1 and phone_ids.dtype == torch.int64 and len(phone_ids) > 10
    assert bert.shape == (len(phone_ids), cfg.text_encoder.bert_channels)
    assert bert.dtype == torch.float16
    assert torch.isfinite(spec).all()
    assert torch.isfinite(bert).all()
    assert mix_item["speaker_id"] == "spk_b"
    assert mix_item["speaker_index"] == 1
    assert mix_item["text"] == "你好，帮我把 API v0.1.39 的 PR 合并一下"

    # Outer [sop] and [eop] sentinels must be exact zero vectors; interior tokens non-zero.
    assert torch.all(bert[0] == 0)
    assert torch.all(bert[-1] == 0)
    assert float(bert[1:-1].abs().sum().item()) > 0.0

    # Verify exact subword-averaging & punctuation-zeroing on utt_en ("Hello world, welcome to KBertViTs.")
    en_item = torch.load(cache_dir / "items" / "utt_en.pt", weights_only=True)
    en_bert = en_item["bert"]
    assert en_bert.shape == (len(en_item["phone_ids"]), cfg.text_encoder.bert_channels)
    assert torch.all(en_bert[0] == 0)
    assert torch.all(en_bert[-1] == 0)
    # Interior must contain both non-zero word vectors and zero punctuation vectors (',' and '.')
    row_norms = en_bert[1:-1].float().abs().sum(dim=-1)
    assert int((row_norms > 0).sum().item()) > 0
    assert int((row_norms == 0).sum().item()) > 0


def test_preprocess_dataset_supports_none_and_bare_nn_module_bert(tmp_path: Path) -> None:
    cfg = tiny_24k_config(num_speakers=2)
    wav = _write_pcm16_wav(
        tmp_path / "sample.wav",
        _make_sine_with_silence(24000, tone_sec=0.6, amplitude=0.2),
        sample_rate=24000,
    )
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        [
            {
                "id": "u1",
                "audio_path": str(wav),
                "text": "你好 KBertViTs",
                "language": "mix",
                "speaker_id": "spk0",
                "source_id": "aishell3",
                "license": "Apache-2.0",
                "provenance": "real_public",
            }
        ],
    )

    # 1. None -> exact zero float16 BERT tensor
    cache_none = tmp_path / "cache_none"
    summary_none = preprocess_dataset(manifest, cache_none, config=cfg, bert_model_or_path=None)
    assert summary_none.kept_records == 1
    item_none = torch.load(cache_none / "items" / "u1.pt", weights_only=True)
    assert item_none["bert"].shape == (len(item_none["phone_ids"]), cfg.text_encoder.bert_channels)
    assert item_none["bert"].dtype == torch.float16
    assert torch.all(item_none["bert"] == 0)

    # 2. Bare nn.Module -> uses built-in fallback offset tokenizer and populates interior rows
    cache_mod = tmp_path / "cache_mod"
    stub_mod = _StubBertEncoder(hidden_size=cfg.text_encoder.bert_channels)
    summary_mod = preprocess_dataset(manifest, cache_mod, config=cfg, bert_model_or_path=stub_mod)
    assert summary_mod.kept_records == 1
    item_mod = torch.load(cache_mod / "items" / "u1.pt", weights_only=True)
    assert item_mod["bert"].shape == (len(item_mod["phone_ids"]), cfg.text_encoder.bert_channels)
    assert item_mod["bert"].dtype == torch.float16
    assert torch.all(item_mod["bert"][0] == 0)
    assert torch.all(item_mod["bert"][-1] == 0)
    assert float(item_mod["bert"][1:-1].abs().sum().item()) > 0.0


def test_preprocess_dataset_rejects_non_compliant_manifest_without_touching_cache(
    tmp_path: Path,
) -> None:
    wav = _write_pcm16_wav(
        tmp_path / "rip.wav",
        _make_sine_with_silence(24000, tone_sec=0.6),
        sample_rate=24000,
    )
    manifest = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            {
                "id": "bad_1",
                "audio_path": str(wav),
                "text": "违规样本",
                "language": "zh",
                "speaker_id": "spk0",
                "source_id": "game_rip_01",
                "license": "CC-BY-NC-SA-4.0",
                "provenance": "real_public",
            }
        ],
    )
    cache_dir = tmp_path / "never_created_cache"

    with pytest.raises(ComplianceError):
        preprocess_dataset(manifest, cache_dir)

    assert not cache_dir.exists()


def test_train_preprocess_never_imports_forbidden_audio_libraries() -> None:
    script = """
import sys
import kbertvits.train

forbidden = ("torchaudio", "av", "torchcodec", "monotonic_align")
loaded = [
    name
    for name in sys.modules
    if any(name == pkg or name.startswith(pkg + ".") for pkg in forbidden)
]
assert not loaded, f"Forbidden modules loaded by kbertvits.train: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
