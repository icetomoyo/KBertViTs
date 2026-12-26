# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for 15s voice cloning augmentation, Whisper T2S canonicalization, and clone CLI."""

from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from kbertvits.distill import (
    BILINGUAL_CLONE_PROMPTS,
    MULTISENTENCE_PROSODY_PROMPTS,
    augment_voice_corpus,
    canonicalize_asr_text,
    clone_voice,
    compute_cer,
    load_augmentation_prompts,
    load_prosody_prompts,
    resolve_teacher_python,
    score_candidates_with_asr,
)
from kbertvits.distill.__main__ import main as distill_main
from kbertvits.train.manifest import ComplianceError, validate_manifest


def _write_clean_wav(path: Path, duration_sec: float = 3.0, sr: int = 24000) -> Path:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    wav = 0.2 * np.sin(2.0 * math.pi * 220.0 * t)
    pcm16 = np.round(np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def test_bilingual_prompt_corpus_is_balanced_and_supports_custom_files(tmp_path: Path) -> None:
    assert len(BILINGUAL_CLONE_PROMPTS) >= 150
    assert len(MULTISENTENCE_PROSODY_PROMPTS) >= 90
    prosody = load_prosody_prompts(count=30)
    assert len(prosody) == 30
    assert {item["language"] for item in prosody} == {"zh", "en", "mix"}
    assert all(any(p in item["text"][:-1] for p in "。！？.!?；;：:") for item in prosody)
    assert sum(any(p in item["text"][:-1] for p in "。！？.!?") for item in prosody) >= 20

    sample = load_augmentation_prompts(count=30)
    assert len(sample) == 30
    langs = {item["language"] for item in sample}
    assert langs == {"zh", "en", "mix"}

    custom_txt = tmp_path / "custom.txt"
    custom_txt.write_text("# header\n你好，测试一下。\nHello world!\n", encoding="utf-8")
    loaded = load_augmentation_prompts(custom_txt, count=10)
    assert [r["language"] for r in loaded] == ["zh", "en"]


def test_traditional_to_simplified_canonicalization_fixes_whisper_cer() -> None:
    ref = "你好，我是你的本地离线语音助手，所有计算都在本机完成，隐私更安心。"
    hyp_trad = "你好，我是你的本地離線語音助手，所有計算都在本機完成，隱私更安心。"
    # Without canonicalization, CER would be high; with canonicalization it drops to 0.0
    assert compute_cer(ref, canonicalize_asr_text(hyp_trad), language="zh") == 0.0


def test_augment_voice_corpus_enforces_consent_and_teacher_compliance(tmp_path: Path) -> None:
    ref_wav = _write_clean_wav(tmp_path / "ref.wav", duration_sec=4.0)

    with pytest.raises(ComplianceError):
        augment_voice_corpus(
            ref_audio=ref_wav,
            ref_text="你好，这是一段测试参考音频。",
            speaker_id="alice",
            consent="unknown_third_party",
            out_dir=tmp_path / "out_bad_consent",
        )

    with pytest.raises(ComplianceError):
        augment_voice_corpus(
            ref_audio=ref_wav,
            ref_text="你好，这是一段测试参考音频。",
            speaker_id="alice",
            consent="self",
            out_dir=tmp_path / "out_bad_lic",
            teacher_license="CC-BY-NC-SA-4.0",
        )


def test_augment_voice_corpus_end_to_end_with_stub_teacher_and_asr(tmp_path: Path) -> None:
    ref_wav = _write_clean_wav(tmp_path / "ref.wav", duration_sec=4.0)
    ref_text = "你好，今天天气很不错，我们来测试声音克隆流程。"

    def _stub_teacher(ctx: dict) -> None:
        out_results: Path = ctx["out_results"]
        with out_results.open("w", encoding="utf-8", newline="\n") as fh:
            for idx, job in enumerate(ctx["jobs"]):
                _write_clean_wav(Path(job["audio_path"]), duration_sec=3.0)
                row = dict(job)
                # Simulate one low speaker_sim candidate so filter rejects it cleanly
                row["speaker_sim"] = 0.30 if idx == 1 else 0.91
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _stub_asr(audio_path: Path, _lang: str) -> str:
        # Match text cleanly for all except job 2 (simulate high CER rejection)
        if audio_path.stem.endswith("0002"):
            return "完全无关的错误识别文本"
        # Look up expected text from jobs file
        jobs_path = tmp_path / "aug" / "teacher_jobs.jsonl"
        for line in jobs_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if Path(row["audio_path"]).resolve() == audio_path.resolve():
                return row["text"]
        return ""

    summary = augment_voice_corpus(
        ref_audio=ref_wav,
        ref_text=ref_text,
        speaker_id="my_voice",
        consent="self",
        out_dir=tmp_path / "aug",
        count=5,
        candidates_per_prompt=1,
        max_cer=0.05,
        min_speaker_sim=0.70,
        include_reference=True,
        teacher_runner=_stub_teacher,
        asr_fn=_stub_asr,
    )

    assert summary.total_jobs == 5
    assert summary.generated_candidates == 5
    assert summary.kept_synthetic_records == 3  # 5 - 1 low speaker_sim - 1 high CER
    assert summary.included_reference is True
    assert summary.total_manifest_records == 4
    assert summary.rejected_counts.get("speaker_sim_too_low") == 1
    assert summary.rejected_counts.get("cer_too_high") == 1

    # Output manifest must strictly pass DATA_POLICY.md validation
    val = validate_manifest(summary.output_manifest, check_audio_exists=True)
    assert val.total_records == 4
    assert val.speaker_ids == ["my_voice"]
    assert val.provenance_counts == {"licensed_actor": 1, "synthetic_open": 3}


def test_score_candidates_with_asr_resumes_existing_scores(tmp_path: Path) -> None:
    wav0 = _write_clean_wav(tmp_path / "u0.wav", duration_sec=2.0)
    wav1 = _write_clean_wav(tmp_path / "u1.wav", duration_sec=2.0)
    cands = tmp_path / "cands.jsonl"
    out_scored = tmp_path / "scored.jsonl"
    cands.write_text(
        "\n".join(
            [
                json.dumps({"id": "u0", "audio_path": str(wav0), "text": "你好", "language": "zh"}),
                json.dumps({"id": "u1", "audio_path": str(wav1), "text": "世界", "language": "zh"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    calls: list[str] = []

    def _asr(path: Path, _lang: str) -> str:
        calls.append(path.name)
        return "你好" if path.name == "u0.wav" else "世界"

    s1 = score_candidates_with_asr(cands, out_scored, asr_fn=_asr)
    assert s1.scored_records == 2
    assert calls == ["u0.wav", "u1.wav"]

    # Second run without overwrite reuses cached asr_text without calling asr_fn
    calls.clear()
    s2 = score_candidates_with_asr(cands, out_scored, asr_fn=_asr)
    assert s2.scored_records == 0
    assert s2.reused_records == 2
    assert calls == []


def test_resolve_teacher_python_finds_explicit_and_errors_cleanly(tmp_path: Path) -> None:
    assert resolve_teacher_python(sys.executable) == Path(sys.executable).resolve()
    with pytest.raises(FileNotFoundError, match=r"\.venv-teacher"):
        resolve_teacher_python(repo_root=tmp_path)


def test_clone_voice_orchestrates_all_stages_from_record_dir(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec"
    ref_wav = _write_clean_wav(rec_dir / "reference_merged.wav", duration_sec=4.0)
    (rec_dir / "reference_merged.txt").write_text("你好，这是录制好的参考音。\n", encoding="utf-8")
    (rec_dir / "recording_session.json").write_text(
        json.dumps(
            {
                "referenceAudio": str(ref_wav),
                "referenceText": "你好，这是录制好的参考音。",
                "consent": "self",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    stages_called: list[str] = []

    def _stub_aug(**kwargs):
        stages_called.append("augment")
        manifest = Path(kwargs["out_dir"]) / "manifest.jsonl"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n", encoding="utf-8")
        from kbertvits.distill.augment import AugmentSummary

        return AugmentSummary(
            speaker_id=kwargs["speaker_id"],
            consent=kwargs["consent"],
            teacher_model=kwargs["teacher_model"],
            teacher_license=kwargs["teacher_license"],
            total_jobs=5,
            generated_candidates=5,
            kept_synthetic_records=4,
            included_reference=True,
            total_manifest_records=5,
            rejected_counts={},
            output_manifest=str(manifest),
            work_dir=str(kwargs["out_dir"]),
        )

    def _stub_pre(**_kwargs):
        stages_called.append("preprocess")

    def _stub_train(**kwargs):
        stages_called.append("train")
        ckpt = Path(kwargs["output_dir"]) / "checkpoint_latest.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"stub")
        return ckpt

    def _stub_export(**kwargs):
        stages_called.append("export")
        Path(kwargs["out_onnx_dir"]).mkdir(parents=True, exist_ok=True)

    def _stub_preview(_onnx: Path, _spk: str, _txt: str, out_wav: Path) -> Path:
        stages_called.append("preview")
        return _write_clean_wav(out_wav, duration_sec=2.0)

    res = clone_voice(
        speaker_id="cloned_me",
        consent="self",
        record_dir=rec_dir,
        work_dir=tmp_path / "work",
        out_onnx_dir=tmp_path / "onnx_out",
        augment_fn=_stub_aug,
        preprocess_fn=_stub_pre,
        train_fn=_stub_train,
        export_fn=_stub_export,
        preview_fn=_stub_preview,
    )

    assert stages_called == ["augment", "preprocess", "train", "export", "preview"]
    assert res.speaker_id == "cloned_me"
    assert res.kept_records == 5
    assert res.preview_wav is not None and Path(res.preview_wav).is_file()


def test_distill_cli_preserves_legacy_filter_invocation(tmp_path: Path) -> None:
    wav = _write_clean_wav(tmp_path / "u0.wav", duration_sec=2.5)
    cands = tmp_path / "cands.jsonl"
    out_manifest = tmp_path / "manifest.jsonl"
    cands.write_text(
        json.dumps(
            {
                "id": "u0",
                "audio_path": str(wav),
                "text": "你好世界",
                "asr_text": "你好世界",
                "language": "zh",
                "speaker_id": "spk0",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Legacy invocation without explicit `filter` subcommand still exits 0
    rc = distill_main(
        [
            "--candidates",
            str(cands),
            "--out",
            str(out_manifest),
            "--teacher-model",
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "--teacher-license",
            "Apache-2.0",
            "--anti-distill-free",
            "--json",
        ]
    )
    assert rc == 0
    assert validate_manifest(out_manifest, check_audio_exists=True).total_records == 1
