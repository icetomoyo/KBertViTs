# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 7 tests: compliant synthetic distillation filter, Best-of-K selector, and CLI."""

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

from kbertvits.distill import (
    FilterSummary,
    SignalQuality,
    analyze_signal_quality,
    compute_cer,
    filter_synthetic_corpus,
)
from kbertvits.train import ComplianceError, validate_manifest


def _write_pcm16_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int = 24000,
) -> Path:
    """Write a mono PCM-16 WAV using stdlib wave only (zero FFmpeg)."""
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_sine(
    duration_sec: float,
    *,
    sample_rate: int = 24000,
    amplitude: float = 0.2,
    freq_hz: float = 220.0,
) -> np.ndarray:
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    return (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class TestComplianceGate:
    """DATA_POLICY.md teacher compliance gate must reject violations before writing output."""

    @pytest.mark.parametrize(
        ("teacher_model_id", "teacher_license", "anti_distill_free"),
        [
            ("open-tts-v1", "CC-BY-NC-4.0", True),
            ("open-tts-v1", "CC-BY-SA-4.0", True),
            ("open-tts-v1", "GPL-3.0", True),
            ("open-tts-v1", "CC-BY-4.0", True),
            ("open-tts-v1", "Commercial-Licensed", True),
            ("open-tts-v1", "BSD-3-Clause", True),
            ("open-tts-v1", "CC0-1.0", True),
            ("open-tts-v1", "Apache-2.0", False),
            ("openai_tts_hd", "Apache-2.0", True),
            ("elevenlabs-v2", "MIT", True),
            ("", "Apache-2.0", True),
            ("   ", "MIT", True),
        ],
    )
    def test_rejects_non_compliant_teacher_without_writing_output(
        self,
        tmp_path: Path,
        teacher_model_id: str,
        teacher_license: str,
        anti_distill_free: bool,
    ) -> None:
        wav = _write_pcm16_wav(tmp_path / "u1.wav", _make_sine(2.0))
        candidates = _write_jsonl(
            tmp_path / "candidates.jsonl",
            [
                {
                    "id": "u1",
                    "audio_path": str(wav),
                    "text": "你好世界今天天气真不错",
                    "language": "zh",
                    "speaker_id": "spk_a",
                }
            ],
        )
        out_manifest = tmp_path / "out" / "manifest.jsonl"

        with pytest.raises(ComplianceError) as exc_info:
            filter_synthetic_corpus(
                candidates,
                out_manifest,
                teacher_model_id=teacher_model_id,
                teacher_license=teacher_license,
                anti_distill_free=anti_distill_free,
                asr_fn=lambda _p, _l: "你好世界今天天气真不错",
            )

        assert exc_info.value.violations
        if teacher_license not in ("Apache-2.0", "MIT"):
            assert "DATA_POLICY.md §2.3.1" in "\n".join(exc_info.value.violations)
        assert not out_manifest.exists()

    def test_rejects_blocked_candidate_source_id(self, tmp_path: Path) -> None:
        wav = _write_pcm16_wav(tmp_path / "u1.wav", _make_sine(2.0))
        candidates = _write_jsonl(
            tmp_path / "candidates.jsonl",
            [
                {
                    "id": "u1",
                    "audio_path": str(wav),
                    "text": "你好世界今天天气真不错",
                    "language": "zh",
                    "speaker_id": "spk_a",
                    "source_id": "game_rip_pack_01",
                }
            ],
        )
        out_manifest = tmp_path / "manifest.jsonl"

        with pytest.raises(ComplianceError):
            filter_synthetic_corpus(
                candidates,
                out_manifest,
                teacher_model_id="open-teacher-v1",
                teacher_license="Apache-2.0",
                anti_distill_free=True,
                asr_fn=lambda _p, _l: "你好世界今天天气真不错",
            )
        assert not out_manifest.exists()


class TestSignalQuality:
    """Pure NumPy/wave signal health checks (duration, RMS, clipping, speaking rate)."""

    def test_clean_clip_passes(self, tmp_path: Path) -> None:
        wav = _write_pcm16_wav(tmp_path / "clean.wav", _make_sine(2.0, amplitude=0.2))
        q = analyze_signal_quality(wav, "你好世界，今天天气真不错。")

        assert isinstance(q, SignalQuality)
        assert q.passed is True
        assert q.reasons == []
        assert q.duration_sec == pytest.approx(2.0, abs=1e-3)
        assert q.rms > 0.1
        assert q.clip_ratio == 0.0
        assert q.chars_per_sec == pytest.approx(11.0 / 2.0, abs=0.05)

    def test_rejects_near_silent_clip(self, tmp_path: Path) -> None:
        wav = _write_pcm16_wav(tmp_path / "silent.wav", _make_sine(2.0, amplitude=0.001))
        q = analyze_signal_quality(wav, "你好世界今天天气真不错")

        assert q.passed is False
        assert "rms_too_low" in q.reasons

    def test_rejects_clipped_audio(self, tmp_path: Path) -> None:
        samples = _make_sine(2.0, amplitude=0.2)
        # Force 5% of samples to full-scale +/-1.0 clipping.
        clip_count = int(samples.size * 0.05)
        samples[:clip_count] = 1.0
        wav = _write_pcm16_wav(tmp_path / "clipped.wav", samples)
        q = analyze_signal_quality(wav, "你好世界今天天气真不错", max_clip_ratio=0.01)

        assert q.passed is False
        assert q.clip_ratio >= 0.045
        assert "clip_ratio_too_high" in q.reasons

    def test_rejects_too_fast_and_too_slow_speaking_rates(self, tmp_path: Path) -> None:
        fast_wav = _write_pcm16_wav(tmp_path / "fast.wav", _make_sine(0.5, amplitude=0.2))
        fast_q = analyze_signal_quality(
            fast_wav,
            "这是一段语速严重过快的测试句子一共二十个汉字",
            max_chars_per_sec=12.0,
        )
        assert fast_q.passed is False
        assert "speaking_rate_too_fast" in fast_q.reasons

        slow_wav = _write_pcm16_wav(tmp_path / "slow.wav", _make_sine(4.0, amplitude=0.2))
        slow_q = analyze_signal_quality(slow_wav, "你好", min_chars_per_sec=1.0)
        assert slow_q.passed is False
        assert "speaking_rate_too_slow" in slow_q.reasons

    def test_rejects_out_of_range_duration(self, tmp_path: Path) -> None:
        short_wav = _write_pcm16_wav(tmp_path / "short.wav", _make_sine(0.15, amplitude=0.2))
        q = analyze_signal_quality(short_wav, "你好", min_duration_sec=0.3)
        assert q.passed is False
        assert "duration_too_short" in q.reasons


class TestComputeCer:
    """Pure-Python normalized Levenshtein CER/WER for zh, en, and mixed ZH/EN text."""

    def test_mixed_zh_en_technical_normalization(self) -> None:
        ref = "帮我把 API v0.1.39 的 PR 合并一下"
        hyp_same = "帮我把api v0.1.39的pr合并一下！"
        assert compute_cer(ref, hyp_same, language="mix") == 0.0

        # 11 units total: 帮 我 把 api v0.1.39 的 pr 合 并 一 下
        hyp_one_wrong = "帮我把 API v0.1.39 的 MR 合并一下"
        assert compute_cer(ref, hyp_one_wrong, language="mix") == pytest.approx(1.0 / 11.0)

        # Changing version token counts as 1 unit error out of 11.
        hyp_ver_wrong = "帮我把 API v0.1.40 的 PR 合并一下"
        assert compute_cer(ref, hyp_ver_wrong, language="mix") == pytest.approx(1.0 / 11.0)

    def test_english_wer_and_edge_cases(self) -> None:
        assert compute_cer("Hello, world! API v0.1.39.", "hello world api v0.1.39", language="en") == 0.0
        assert compute_cer("Hello world", "Hello earth", language="en") == pytest.approx(0.5)
        assert compute_cer("Hello world", "", language="en") == 1.0
        assert compute_cer("", "", language="zh") == 0.0
        assert compute_cer("你好世界", "", language="zh") == 1.0


class TestFilterSyntheticCorpus:
    """Multi-dimensional filtering, Best-of-K selection, and manifest compliance parity."""

    def test_filters_and_selects_best_of_k_and_passes_manifest_gate(self, tmp_path: Path) -> None:
        wav_dir = tmp_path / "wavs"
        text_g1 = "帮我把 API v0.1.39 的 PR 合并一下。"
        text_g2 = "今天天气真不错，我们去散步吧。"

        # Group 1 candidates (explicit group_id="g1")
        w_silent = _write_pcm16_wav(wav_dir / "g1_silent.wav", _make_sine(2.5, amplitude=0.0005))
        clipped = _make_sine(2.5, amplitude=0.2)
        clipped[: int(clipped.size * 0.05)] = 1.0
        w_clip = _write_pcm16_wav(wav_dir / "g1_clip.wav", clipped)
        w_high_cer = _write_pcm16_wav(wav_dir / "g1_high_cer.wav", _make_sine(2.5, amplitude=0.2))
        w_low_sim = _write_pcm16_wav(wav_dir / "g1_low_sim.wav", _make_sine(2.5, amplitude=0.2))
        w_ok_a = _write_pcm16_wav(wav_dir / "g1_ok_a.wav", _make_sine(2.5, amplitude=0.2))
        w_ok_b = _write_pcm16_wav(wav_dir / "g1_ok_b.wav", _make_sine(2.5, amplitude=0.2))

        # Group 2 candidates (no group_id -> falls back to (speaker_id, text))
        w_g2_higher_cer = _write_pcm16_wav(wav_dir / "g2_a.wav", _make_sine(2.8, amplitude=0.2))
        w_g2_lower_cer = _write_pcm16_wav(wav_dir / "g2_b.wav", _make_sine(2.8, amplitude=0.2))

        candidates_path = _write_jsonl(
            tmp_path / "candidates.jsonl",
            [
                {
                    "id": "g1_silent",
                    "audio_path": str(w_silent),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g1_clip",
                    "audio_path": str(w_clip),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g1_high_cer",
                    "audio_path": str(w_high_cer),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g1_low_sim",
                    "audio_path": str(w_low_sim),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g1_ok_a",
                    "audio_path": str(w_ok_a),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g1_ok_b",
                    "audio_path": str(w_ok_b),
                    "text": text_g1,
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "g1",
                },
                {
                    "id": "g2_higher_cer",
                    "audio_path": str(w_g2_higher_cer),
                    "text": text_g2,
                    "language": "zh",
                    "speaker_id": "voice_01",
                },
                {
                    "id": "g2_lower_cer",
                    "audio_path": str(w_g2_lower_cer),
                    "text": text_g2,
                    "language": "zh",
                    "speaker_id": "voice_01",
                },
            ],
        )

        asr_map = {
            "g1_high_cer.wav": "帮我把别的分支删掉",
            "g1_low_sim.wav": "帮我把 api v0.1.39 的 pr 合并一下",
            "g1_ok_a.wav": "帮我把 api v0.1.39 的 pr 合并一下",
            "g1_ok_b.wav": "帮我把 API v0.1.39 的 PR 合并一下！",
            # 1 char wrong out of 13 -> ~0.0769; use max_cer=0.10 to test CER > sim tie-break
            "g2_a.wav": "今天天气真不好我们去散步吧",
            "g2_b.wav": "今天天气真不错我们去散步吧",
        }
        sim_map = {
            "g1_high_cer.wav": 0.95,
            "g1_low_sim.wav": 0.60,
            "g1_ok_a.wav": 0.82,
            "g1_ok_b.wav": 0.91,
            "g2_a.wav": 0.96,
            "g2_b.wav": 0.80,
        }

        out_manifest = tmp_path / "filtered" / "manifest.jsonl"
        summary = filter_synthetic_corpus(
            candidates_path,
            out_manifest,
            teacher_model_id="open-teacher-zh-en-v1",
            teacher_license="Apache-2.0",
            anti_distill_free=True,
            asr_fn=lambda p, _lang: asr_map[Path(p).name],
            speaker_sim_fn=lambda p: sim_map[Path(p).name],
            max_cer=0.10,
            min_speaker_sim=0.75,
        )

        assert isinstance(summary, FilterSummary)
        assert summary.total_candidates == 8
        assert summary.passed_candidates == 4
        assert summary.kept_records == 2
        assert summary.rejected_counts == {
            "rms_too_low": 1,
            "clip_ratio_too_high": 1,
            "cer_too_high": 1,
            "speaker_sim_too_low": 1,
        }
        assert Path(summary.output_manifest).is_file()

        # Generated manifest must pass DATA_POLICY.md validate_manifest with audio check!
        validated = validate_manifest(out_manifest, check_audio_exists=True)
        assert validated.total_records == 2
        assert validated.provenance_counts == {"synthetic_open": 2}

        by_id = {rec.id: rec for rec in validated.records}
        assert set(by_id) == {"g1_ok_b", "g2_lower_cer"}

        rec_g1 = by_id["g1_ok_b"]
        assert rec_g1.provenance == "synthetic_open"
        assert rec_g1.license == "Apache-2.0"
        assert rec_g1.teacher_model_id == "open-teacher-zh-en-v1"
        assert rec_g1.anti_distill_free is True
        assert rec_g1.source_id == "synthetic:open-teacher-zh-en-v1"
        assert rec_g1.extra["cer"] == 0.0
        assert rec_g1.extra["speaker_sim"] == pytest.approx(0.91)

        rec_g2 = by_id["g2_lower_cer"]
        assert rec_g2.extra["cer"] == 0.0
        assert rec_g2.extra["speaker_sim"] == pytest.approx(0.80)

    def test_best_of_k_prefers_cleaner_signal_when_cer_ties_without_speaker_sim(
        self, tmp_path: Path
    ) -> None:
        text = "Hello world, this is a clean test."
        # Candidate A has slight clipping (0.4% <= 1% max_clip_ratio).
        slightly_clipped = _make_sine(2.0, amplitude=0.2)
        slightly_clipped[: int(slightly_clipped.size * 0.004)] = 1.0
        _write_pcm16_wav(tmp_path / "a.wav", slightly_clipped)
        # Candidate B has zero clipping.
        _write_pcm16_wav(tmp_path / "b.wav", _make_sine(2.0, amplitude=0.2))

        candidates_path = _write_jsonl(
            tmp_path / "cands.jsonl",
            [
                {
                    "id": "cand_a",
                    "audio_path": "a.wav",
                    "text": text,
                    "language": "en",
                    "speaker_id": "en_spk",
                },
                {
                    "id": "cand_b",
                    "audio_path": "b.wav",
                    "text": text,
                    "language": "en",
                    "speaker_id": "en_spk",
                },
            ],
        )
        out_manifest = tmp_path / "out.jsonl"
        summary = filter_synthetic_corpus(
            candidates_path,
            out_manifest,
            teacher_model_id="open-en-teacher",
            teacher_license="MIT",
            anti_distill_free=True,
            asr_fn=lambda _p, _l: "hello world this is a clean test",
            speaker_sim_fn=None,
        )

        assert summary.total_candidates == 2
        assert summary.passed_candidates == 2
        assert summary.kept_records == 1
        validated = validate_manifest(out_manifest, check_audio_exists=True)
        assert validated.records[0].id == "cand_b"
        assert "speaker_sim" not in validated.records[0].extra


class TestDistillCli:
    """Thin module CLI `python -m kbertvits.distill` with precomputed JSONL metrics."""

    def test_cli_offline_precomputed_json_success(self, tmp_path: Path) -> None:
        w1 = _write_pcm16_wav(tmp_path / "cand1.wav", _make_sine(2.2, amplitude=0.2))
        w2 = _write_pcm16_wav(tmp_path / "cand2.wav", _make_sine(2.2, amplitude=0.2))
        candidates_path = _write_jsonl(
            tmp_path / "candidates.jsonl",
            [
                {
                    "id": "c1",
                    "audio_path": str(w1),
                    "text": "帮我把 API v0.1.39 的 PR 合并一下",
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "grp_1",
                    "asr_text": "帮我把 api v0.1.39 的 pr 合并一下",
                    "speaker_sim": 0.81,
                },
                {
                    "id": "c2",
                    "audio_path": str(w2),
                    "text": "帮我把 API v0.1.39 的 PR 合并一下",
                    "language": "mix",
                    "speaker_id": "voice_01",
                    "group_id": "grp_1",
                    "asr_text": "帮我把 API v0.1.39 的 PR 合并一下。",
                    "speaker_sim": 0.93,
                },
            ],
        )
        out_manifest = tmp_path / "out_manifest.jsonl"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kbertvits.distill",
                "--candidates",
                str(candidates_path),
                "--out",
                str(out_manifest),
                "--teacher-model",
                "open-teacher-v1",
                "--teacher-license",
                "Apache-2.0",
                "--anti-distill-free",
                "--max-cer",
                "0.02",
                "--min-speaker-sim",
                "0.75",
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )

        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        assert payload["total_candidates"] == 2
        assert payload["passed_candidates"] == 2
        assert payload["kept_records"] == 1
        assert payload["rejected_counts"] == {}

        validated = validate_manifest(out_manifest, check_audio_exists=True)
        assert validated.total_records == 1
        assert validated.records[0].id == "c2"

    def test_cli_compliance_failure_returns_exit_code_2(self, tmp_path: Path) -> None:
        w1 = _write_pcm16_wav(tmp_path / "cand1.wav", _make_sine(2.0, amplitude=0.2))
        candidates_path = _write_jsonl(
            tmp_path / "candidates.jsonl",
            [
                {
                    "id": "c1",
                    "audio_path": str(w1),
                    "text": "你好世界今天天气真不错",
                    "language": "zh",
                    "speaker_id": "voice_01",
                    "asr_text": "你好世界今天天气真不错",
                }
            ],
        )
        out_manifest = tmp_path / "should_not_exist.jsonl"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kbertvits.distill",
                "--candidates",
                str(candidates_path),
                "--out",
                str(out_manifest),
                "--teacher-model",
                "open-teacher-v1",
                "--teacher-license",
                "CC-BY-NC-4.0",
                "--anti-distill-free",
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )

        assert proc.returncode == 2
        payload = json.loads(proc.stdout)
        assert payload["ok"] is False
        assert payload["violations"]
        assert not out_manifest.exists()
