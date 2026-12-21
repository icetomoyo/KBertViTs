# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for AI-native prepare-voice & strip-base CLI helpers."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from kbertvits.model.cfm import CFMAcousticModel, CFMConfig
from kbertvits.train.__main__ import main as train_cli_main
from kbertvits.train.manifest import ComplianceError
from kbertvits.train.voice_prep import (
    detect_utterance_language,
    prepare_voice_manifest,
    strip_cfm_base_checkpoint,
)


def _write_dummy_wav(path: Path, sr: int = 24000, sec: float = 0.2) -> None:
    samples = np.zeros(int(sr * sec), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_detect_utterance_language() -> None:
    assert detect_utterance_language("你好世界") == "zh"
    assert detect_utterance_language("Hello world") == "en"
    assert detect_utterance_language("你好 API v3.0") == "mix"


def test_prepare_voice_manifest_sidecars_and_cli(tmp_path: Path) -> None:
    wav_dir = tmp_path / "voice"
    wav_dir.mkdir()
    _write_dummy_wav(wav_dir / "001.wav")
    (wav_dir / "001.txt").write_text("你好，欢迎使用离线语音。", encoding="utf-8")
    _write_dummy_wav(wav_dir / "002.wav")
    (wav_dir / "002.txt").write_text("Hello local TTS engine.", encoding="utf-8")
    _write_dummy_wav(wav_dir / "003.wav")
    (wav_dir / "003.txt").write_text("API v3.0 准备完毕。", encoding="utf-8")
    _write_dummy_wav(wav_dir / "004_no_txt.wav")

    manifest_path = tmp_path / "out" / "manifest.jsonl"
    rc = train_cli_main(
        [
            "prepare-voice",
            "--audio-dir",
            str(wav_dir),
            "--out",
            str(manifest_path),
            "--speaker",
            "demo_spk",
            "--source-id",
            "studio_demo_v1",
            "--license",
            "Commercial-Licensed",
            "--provenance",
            "licensed_actor",
            "--language",
            "auto",
            "--relative-paths",
            "--json",
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 3
    langs = {r["text"]: r["language"] for r in rows}
    assert langs == {
        "你好，欢迎使用离线语音。": "zh",
        "Hello local TTS engine.": "en",
        "API v3.0 准备完毕。": "mix",
    }
    assert all(r["speaker_id"] == "demo_spk" for r in rows)


def test_prepare_voice_manifest_rejects_prohibited_license(tmp_path: Path) -> None:
    wav_dir = tmp_path / "bad_voice"
    wav_dir.mkdir()
    _write_dummy_wav(wav_dir / "clip.wav")
    (wav_dir / "clip.txt").write_text("测试音频", encoding="utf-8")

    out_path = tmp_path / "bad_manifest.jsonl"
    with pytest.raises(ComplianceError):
        prepare_voice_manifest(
            wav_dir,
            out_path,
            speaker_id="bad_spk",
            source_id="game_rip_source",
            license_name="CC-BY-NC-4.0",
            provenance="real_public",
        )
    assert not out_path.exists()


def test_prepare_voice_manifest_tsv_transcripts(tmp_path: Path) -> None:
    wav_dir = tmp_path / "tsv_voice"
    wav_dir.mkdir()
    _write_dummy_wav(wav_dir / "a.wav")
    _write_dummy_wav(wav_dir / "b.wav")
    tsv = tmp_path / "transcripts.tsv"
    tsv.write_text("a.wav\t第一句中文\nb\tSecond English line\n", encoding="utf-8")

    summary = prepare_voice_manifest(
        wav_dir,
        tmp_path / "m.jsonl",
        speaker_id="tsv_spk",
        source_id="clean_tsv_v1",
        license_name="Apache-2.0",
        provenance="real_public",
        transcripts=tsv,
    )
    assert summary.written_records == 2
    assert summary.language_counts == {"zh": 1, "en": 1}


def test_strip_cfm_base_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = CFMConfig(num_speakers=3)
    cfg.text_encoder.n_layers = 2
    cfg.cfm_layers = 2
    model = CFMAcousticModel(cfg)

    full_ckpt = tmp_path / "full.pt"
    torch.save(
        {
            "format": "kbertvits_cfm_v3",
            "step": 4200,
            "model_config": {
                "n_mels": cfg.n_mels,
                "sample_rate": cfg.sample_rate,
                "n_fft": cfg.n_fft,
                "win_length": cfg.win_length,
                "hop_length": cfg.hop_length,
                "num_speakers": 3,
                "speaker_channels": cfg.speaker_channels,
                "text_encoder": vars(cfg.text_encoder),
                "dp_channels": cfg.dp_channels,
                "dp_kernel_size": cfg.dp_kernel_size,
                "dp_layers": cfg.dp_layers,
                "dp_dropout": cfg.dp_dropout,
                "cfm_dim": cfg.cfm_dim,
                "cfm_layers": cfg.cfm_layers,
                "cfm_heads": cfg.cfm_heads,
                "cfm_intermediate_size": cfg.cfm_intermediate_size,
                "cfm_mlp_kernel_size": cfg.cfm_mlp_kernel_size,
                "cfm_dropout": cfg.cfm_dropout,
                "sigma_min": cfg.sigma_min,
                "cfg_dropout": cfg.cfg_dropout,
            },
            "speaker_to_id": {"spk_a": 0, "spk_b": 1, "spk_c": 2},
            "model": model.state_dict(),
            "ema_model": model.state_dict(),
            "optimizer": {"dummy": torch.zeros(10000)},
            "scheduler": {"last_epoch": 4200},
        },
        full_ckpt,
    )

    base_out = tmp_path / "base_fp16.pt"
    summary = strip_cfm_base_checkpoint(
        full_ckpt, base_out, dtype="fp16", speakers=["spk_c", "spk_a"]
    )
    assert summary.num_speakers == 2
    assert summary.speaker_ids == ["spk_c", "spk_a"]
    assert summary.out_mb < summary.source_mb

    loaded = torch.load(base_out, map_location="cpu", weights_only=True)
    assert loaded["format"] == "kbertvits_cfm_v3"
    assert "optimizer" not in loaded
    assert loaded["speaker_to_id"] == {"spk_c": 0, "spk_a": 1}
    assert loaded["model"]["speaker_emb.weight"].shape[0] == 2
    assert loaded["model"]["speaker_emb.weight"].dtype == torch.float16
    assert loaded["model"]["mel_mean"].dtype == torch.float32
    assert loaded["model"]["mel_std"].dtype == torch.float32
