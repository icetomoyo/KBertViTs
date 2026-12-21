# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 6 tests: single-GPU AMP training loop, EMA, bucketing, finetune, eval WAV, ONNX bridge."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
from torch import Tensor, nn

from kbertvits.export import export_model_dir
from kbertvits.model import VITSConfig, tiny_24k_config
from kbertvits.train import (
    BucketSampler,
    CachedSpeechDataset,
    ComplianceError,
    ModelEMA,
    TrainConfig,
    TrainSummary,
    collate_speech_batch,
    load_checkpoint_for_export,
    preprocess_dataset,
    train_model,
)


def _fast_vits_config(*, num_speakers: int = 2) -> VITSConfig:
    """Compact tiny-24k-compatible VITSConfig (24 kHz, hop=256, bert=256, spk=512)."""
    cfg = tiny_24k_config(num_speakers=num_speakers, n_vocab=512)
    cfg.text_encoder.out_channels = 32
    cfg.text_encoder.hidden_channels = 32
    cfg.text_encoder.filter_channels = 64
    cfg.text_encoder.n_heads = 2
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.posterior_encoder.hidden_channels = 32
    cfg.posterior_encoder.n_layers = 2
    cfg.flow.hidden_channels = 32
    cfg.flow.filter_channels = 64
    cfg.flow.n_heads = 2
    cfg.flow.n_layers = 2
    cfg.flow.n_flows = 2
    cfg.duration_predictor.hidden_channels = 32
    cfg.duration_predictor.filter_channels = 64
    cfg.duration_predictor.n_heads = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.generator.channels = 16
    cfg.segment_size = 8
    cfg.resolve_dimensions()
    return cfg


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 24000) -> Path:
    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_tone(
    sample_rate: int = 24000,
    duration_sec: float = 0.55,
    freq_hz: float = 220.0,
    amplitude: float = 0.25,
) -> np.ndarray:
    n = round(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    return (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


class _StubBertEncoder(nn.Module):
    """Lightweight deterministic BERT stub returning [B, T, 256] hidden states."""

    def __init__(self, hidden_size: int = 256, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = type("StubConfig", (), {"vocab_size": vocab_size, "hidden_size": hidden_size})()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            rows = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)
            cols = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0)
            self.embed.weight.copy_(torch.sin(rows * 0.13 + cols * 0.07))

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        return self.embed(input_ids) * attention_mask.unsqueeze(-1).float()


def _build_preprocessed_corpus(
    root: Path,
    *,
    speakers: list[str],
    cfg: VITSConfig,
    durations: list[float] | None = None,
) -> Path:
    """Create a compliant WAV corpus + manifest and run real preprocess_dataset."""
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    texts = [
        ("你好世界。", "zh"),
        ("Hello world.", "en"),
        ("今天天气真好。", "zh"),
        ("Testing KBertViTs.", "mix"),
        ("我们一起出发吧。", "zh"),
        ("Audio synthesis works.", "en"),
    ]
    if durations is None:
        n_items = max(len(speakers) * 2, 4)
        durations = [0.45, 0.52, 0.60, 0.48, 0.68, 0.56]
    else:
        n_items = len(durations)

    rows: list[dict[str, Any]] = []
    for idx in range(n_items):
        spk = speakers[idx % len(speakers)]
        text, lang = texts[idx % len(texts)]
        dur = durations[idx % len(durations)]
        wav_path = wav_dir / f"utt_{idx:02d}.wav"
        _write_pcm16_wav(wav_path, _make_tone(duration_sec=dur, freq_hz=200.0 + 30.0 * idx))
        rows.append(
            {
                "id": f"utt_{idx:02d}",
                "audio_path": str(wav_path),
                "text": text,
                "language": lang,
                "speaker_id": spk,
                "source_id": "unit_test_clean",
                "license": "MIT",
                "provenance": "licensed_actor",
            }
        )

    manifest_path = root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    cache_dir = root / "cache"
    preprocess_dataset(
        manifest_path,
        cache_dir,
        config=cfg,
        bert_model_or_path=_StubBertEncoder(hidden_size=cfg.text_encoder.bert_channels),
        trim_silence=False,
        device="cpu",
    )
    return cache_dir


def test_bucket_sampler_dataset_filtering_and_collate(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path,
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
        durations=[0.40, 0.50, 0.65, 0.80, 0.45, 0.72],
    )

    # Filtering with high segment_size should drop shorter utterances cleanly.
    full_ds = CachedSpeechDataset(cache_dir, segment_size=8, val_ratio=0.0, split="all")
    assert len(full_ds) == 6
    assert full_ds.num_speakers == 2

    filtered_ds = CachedSpeechDataset(cache_dir, segment_size=55, val_ratio=0.0, split="all")
    assert 0 < len(filtered_ds) < len(full_ds)
    assert all(length >= 55 for length in filtered_ds.lengths)

    # Deterministic train/val split with no overlap.
    train_ds = CachedSpeechDataset(cache_dir, segment_size=8, val_ratio=0.25, split="train", seed=42)
    val_ds = CachedSpeechDataset(cache_dir, segment_size=8, val_ratio=0.25, split="val", seed=42)
    train_ids = {r["id"] for r in train_ds.rows}
    val_ids = {r["id"] for r in val_ds.rows}
    assert len(train_ids) + len(val_ids) == len(full_ds)
    assert len(val_ids) >= 1
    assert train_ids.isdisjoint(val_ids)

    # BucketSampler groups similar lengths and is deterministic for a given epoch/seed.
    lengths = [10, 12, 11, 100, 105, 98, 50, 52, 48]
    sampler_a = BucketSampler(lengths, batch_size=3, num_buckets=3, seed=7)
    sampler_b = BucketSampler(lengths, batch_size=3, num_buckets=3, seed=7)
    batches_ep0_a = list(sampler_a)
    batches_ep0_b = list(sampler_b)
    assert batches_ep0_a == batches_ep0_b
    assert len(batches_ep0_a) == len(sampler_a) == 3
    for batch_indices in batches_ep0_a:
        batch_lens = [lengths[i] for i in batch_indices]
        assert max(batch_lens) - min(batch_lens) <= 10

    sampler_a.set_epoch(1)
    batches_ep1 = list(sampler_a)
    assert sorted(i for b in batches_ep1 for i in b) == list(range(len(lengths)))

    # Collate pads phone, bert (cast to float32), spec, audio cleanly.
    batch = collate_speech_batch([full_ds[0], full_ds[1]])
    assert set(batch.keys()) == {
        "phone",
        "phone_lengths",
        "bert",
        "spec",
        "spec_lengths",
        "audio",
        "speaker_id",
    }
    assert batch["phone"].dtype == torch.int64
    assert batch["bert"].dtype == torch.float32
    assert batch["spec"].dtype == torch.float32
    assert batch["audio"].ndim == 3 and batch["audio"].shape[1] == 1
    assert batch["speaker_id"].shape == (2,)

    # Verify ModelEMA update/roundtrip/apply_to and TrainConfig validation.
    lin_a = nn.Linear(4, 2)
    lin_b = nn.Linear(4, 2)
    with torch.no_grad():
        lin_a.weight.fill_(1.0)
        lin_a.bias.zero_()
    ema = ModelEMA(lin_a, decay=0.5, warmup=False)
    with torch.no_grad():
        lin_a.weight.fill_(3.0)
    ema.update(lin_a)
    ema_clone = ModelEMA(lin_b, decay=0.5, warmup=False)
    ema_clone.load_state_dict(ema.state_dict())
    ema_clone.apply_to(lin_b)
    assert torch.allclose(lin_b.weight, torch.full_like(lin_b.weight, 2.0))
    assert TrainConfig(max_steps=10).ema_decay == 0.999
    with pytest.raises(ValueError):
        TrainConfig(ema_decay=1.0)


def test_model_ema_warmup_eliminates_random_init_leakage() -> None:
    """Regression: default EMA(decay=0.999) must warm up so early steps don't leak random init."""
    lin = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    ema = ModelEMA(lin, decay=0.999)

    with torch.no_grad():
        lin.weight.fill_(1.0)
    for _ in range(100):
        ema.update(lin)

    out = nn.Linear(4, 2, bias=False)
    ema.apply_to(out)
    # Without warmup decay, 1 - 0.999**100 = 0.095 (90.5% random init leakage!).
    # With standard (1 + n)/(10 + n) warmup, residual init weight after 100 steps is < 0.001.
    assert float(out.weight.mean().item()) > 0.99
    assert ema.num_updates == 100


def test_end_to_end_train_ema_eval_resume_and_onnx_export(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
    )
    out_dir = tmp_path / "run_train"

    # Snapshot initial weights via identical seed to confirm EMA moved away from init.
    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=2,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=1,
        ema_decay=0.9,
        vocoder_lr_scale=0.5,
        val_ratio=0.25,
        eval_interval=2,
        eval_samples=1,
        save_interval=2,
        device="cpu",
        amp=False,
        seed=1234,
    )
    assert isinstance(summary, TrainSummary)
    assert summary.steps_completed == 2
    assert summary.device == "cpu"
    assert summary.amp_dtype is None
    assert summary.num_speakers == 2
    assert summary.val_items >= 1
    for metric in (
        summary.final_g_loss,
        summary.final_d_loss,
        summary.final_mel_loss,
        summary.final_kl_loss,
        summary.final_duration_loss,
    ):
        assert math.isfinite(metric)

    assert summary.val_mel_l1 is not None and math.isfinite(summary.val_mel_l1)
    assert len(summary.eval_wavs) == 1
    eval_wav = Path(summary.eval_wavs[0])
    assert eval_wav.is_file()
    raw_header = eval_wav.read_bytes()[:12]
    assert raw_header[:4] == b"RIFF" and raw_header[8:12] == b"WAVE"
    with wave.open(str(eval_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() > 0

    # Check checkpoint contents and EMA update.
    ckpt_step2 = out_dir / "checkpoint_step_2.pt"
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    assert ckpt_step2.is_file()
    assert ckpt_latest.is_file()
    payload = torch.load(str(ckpt_step2), map_location="cpu", weights_only=True)
    assert payload["step"] == 2
    assert "generator" in payload and "ema_generator" in payload and payload["ema_generator"] is not None
    assert "discriminator" in payload and "optimizers" in payload and "schedulers" in payload
    assert "model_config" in payload and "speaker_to_id" in payload and "train_config" in payload
    # EMA shadow should differ from raw generator weights after gradient steps with decay=0.9.
    diffs = [
        (payload["generator"][k].float() - payload["ema_generator"][k].float()).abs().max().item()
        for k in payload["generator"]
        if payload["generator"][k].is_floating_point()
    ]
    assert max(diffs) > 0.0

    # Check speakers.json written with exact speaker names & 512-dim embeddings matching EMA.
    speakers_path = out_dir / "speakers.json"
    assert speakers_path.is_file()
    speakers_json = json.loads(speakers_path.read_text(encoding="utf-8"))
    assert set(speakers_json.keys()) == {"spk_a", "spk_b"}
    for name, vec in speakers_json.items():
        assert len(vec) == 512
        idx = payload["speaker_to_id"][name]
        expected_vec = payload["ema_generator"]["speaker_encoder.embedding.weight"][idx].float()
        assert torch.allclose(torch.tensor(vec), expected_vec, atol=1e-5)

    # Resume training from step 2 -> step 4.
    resumed = train_model(
        cache_dir,
        out_dir,
        max_steps=4,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=1,
        ema_decay=0.9,
        vocoder_lr_scale=0.5,
        val_ratio=0.25,
        eval_interval=0,
        save_interval=2,
        resume_from=ckpt_latest,
        device="cpu",
        amp=False,
        seed=1234,
    )
    assert resumed.steps_completed == 4
    ckpt_step4 = out_dir / "checkpoint_step_4.pt"
    assert ckpt_step4.is_file()
    assert math.isfinite(resumed.final_g_loss)
    assert math.isfinite(resumed.final_d_loss)

    # Bridge to FEATURE_002 ONNX export using EMA weights and validate via onnx.checker.
    export_model, export_speakers = load_checkpoint_for_export(ckpt_step4, use_ema=True)
    assert set(export_speakers.keys()) == {"spk_a", "spk_b"}
    assert all(len(v) == 512 for v in export_speakers.values())

    onnx_dir = tmp_path / "exported_onnx"
    export_model_dir(export_model, onnx_dir, speakers=export_speakers)
    vits_onnx = onnx_dir / "vits_infer.onnx"
    assert vits_onnx.is_file()
    assert (onnx_dir / "config.json").is_file()
    assert (onnx_dir / "speakers.json").is_file()
    proto = onnx.load(str(vits_onnx))
    onnx.checker.check_model(proto)


def test_finetune_different_speakers_preserves_weights_and_zeroes_mas_noise(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    base_cache = _build_preprocessed_corpus(
        tmp_path / "base_data",
        speakers=["base_a", "base_b"],
        cfg=cfg,
    )
    base_out = tmp_path / "base_run"
    train_model(
        base_cache,
        base_out,
        config=cfg,
        max_steps=1,
        batch_size=2,
        save_interval=1,
        val_ratio=0.0,
        device="cpu",
        amp=False,
        seed=101,
    )
    base_ckpt = base_out / "checkpoint_latest.pt"
    base_payload = torch.load(str(base_ckpt), map_location="cpu", weights_only=True)
    base_weights = base_payload["ema_generator"]

    # Create finetune dataset with a DIFFERENT number of speakers (3 instead of 2).
    ft_cache = _build_preprocessed_corpus(
        tmp_path / "ft_data",
        speakers=["ft_0", "ft_1", "ft_2"],
        cfg=cfg,
    )
    ft_out = tmp_path / "ft_run"
    ft_summary = train_model(
        ft_cache,
        ft_out,
        max_steps=1,
        batch_size=2,
        learning_rate=1e-8,
        weight_decay=0.0,
        warmup_steps=0,
        ema_decay=0.0,
        vocoder_lr_scale=0.25,
        save_interval=1,
        val_ratio=0.0,
        finetune_from=base_ckpt,
        device="cpu",
        amp=False,
        seed=202,
    )
    assert ft_summary.steps_completed == 1
    assert ft_summary.num_speakers == 3
    assert math.isfinite(ft_summary.final_g_loss)

    ft_ckpt = ft_out / "checkpoint_latest.pt"
    ft_payload = torch.load(str(ft_ckpt), map_location="cpu", weights_only=True)
    assert ft_payload["step"] == 1
    assert ft_payload["model_config"]["aligner_noise_scale_initial"] == 0.0

    # Non-speaker weights must have been loaded from the base checkpoint (not re-initialized).
    ft_gen = ft_payload["generator"]
    assert torch.allclose(
        ft_gen["enc_p.bert_proj.weight"].float(),
        base_weights["enc_p.bert_proj.weight"].float(),
        atol=1e-5,
    )
    assert ft_gen["speaker_encoder.embedding.weight"].shape == (3, 512)

    # Reconstructed model's aligner also has noise_scale_initial == 0.0.
    ft_model, ft_speakers = load_checkpoint_for_export(ft_ckpt, use_ema=True)
    assert set(ft_speakers.keys()) == {"ft_0", "ft_1", "ft_2"}
    assert ft_model._get_aligner().config.noise_scale_initial == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_bf16_amp_training_step(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "cuda_data",
        speakers=["gpu_a", "gpu_b"],
        cfg=cfg,
    )
    out_dir = tmp_path / "cuda_run"
    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=2,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=1,
        ema_decay=0.95,
        val_ratio=0.25,
        eval_interval=2,
        eval_samples=1,
        save_interval=2,
        device="cuda",
        amp=True,
        seed=777,
    )
    assert summary.steps_completed == 2
    assert summary.device.startswith("cuda")
    expected_amp = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    assert summary.amp_dtype == expected_amp
    assert math.isfinite(summary.final_g_loss)
    assert math.isfinite(summary.final_d_loss)
    assert math.isfinite(summary.final_mel_loss)
    assert summary.val_mel_l1 is not None and math.isfinite(summary.val_mel_l1)
    assert len(summary.eval_wavs) == 1 and Path(summary.eval_wavs[0]).is_file()


def test_train_cli_audit_json(tmp_path: Path) -> None:
    valid_manifest = tmp_path / "valid.jsonl"
    valid_manifest.write_text(
        json.dumps(
            {
                "id": "ok_01",
                "audio_path": "a.wav",
                "text": "你好。",
                "language": "zh",
                "speaker_id": "spk_1",
                "source_id": "aishell3_clean",
                "license": "Apache-2.0",
                "provenance": "real_public",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, "-m", "kbertvits.train", "audit", "--manifest", str(valid_manifest), "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["total_records"] == 1
    assert report["speaker_ids"] == ["spk_1"]

    bad_manifest = tmp_path / "bad.jsonl"
    bad_manifest.write_text(
        json.dumps(
            {
                "id": "bad_01",
                "audio_path": "b.wav",
                "text": "Bad data.",
                "language": "en",
                "speaker_id": "spk_bad",
                "source_id": "game_rip_xyz",
                "license": "CC-BY-NC-SA-4.0",
                "provenance": "real_public",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    bad_proc = subprocess.run(
        [sys.executable, "-m", "kbertvits.train", "audit", "--manifest", str(bad_manifest), "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert bad_proc.returncode != 0
    bad_report = json.loads(bad_proc.stdout)
    assert bad_report["ok"] is False
    assert len(bad_report["violations"]) >= 1


def test_train_model_enforces_index_compliance_gate(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
    )
    index_path = cache_dir / "index.jsonl"
    orig_lines = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 1. Tamper license to prohibited CC-BY-NC-SA-4.0
    tampered_license = [dict(row) for row in orig_lines]
    tampered_license[0]["license"] = "CC-BY-NC-SA-4.0"
    index_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tampered_license) + "\n",
        encoding="utf-8",
    )
    out_nc = tmp_path / "out_nc"
    with pytest.raises(ComplianceError) as exc_nc:
        train_model(
            cache_dir,
            out_nc,
            config=cfg,
            max_steps=1,
            batch_size=2,
            device="cpu",
            amp=False,
        )
    assert "CC-BY-NC-SA-4.0" in "\n".join(exc_nc.value.violations)
    assert not out_nc.exists()

    # 2. Strip provenance field
    tampered_prov = [dict(row) for row in orig_lines]
    tampered_prov[0].pop("provenance", None)
    index_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tampered_prov) + "\n",
        encoding="utf-8",
    )
    out_prov = tmp_path / "out_prov"
    with pytest.raises(ComplianceError) as exc_prov:
        train_model(
            cache_dir,
            out_prov,
            config=cfg,
            max_steps=1,
            batch_size=2,
            device="cpu",
            amp=False,
        )
    assert "provenance" in "\n".join(exc_prov.value.violations).lower()
    assert not out_prov.exists()


def test_resume_from_with_different_vocoder_lr_scale(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
    )
    out_dir = tmp_path / "resume_scale_run"

    # Initial run with vocoder_lr_scale=1.0
    train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=1,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=0,
        vocoder_lr_scale=1.0,
        val_ratio=0.0,
        save_interval=1,
        device="cpu",
        amp=False,
        seed=42,
    )
    ckpt_step1 = out_dir / "checkpoint_step_1.pt"
    payload1 = torch.load(str(ckpt_step1), map_location="cpu", weights_only=True)
    assert len(payload1["optimizers"]["generator"]["param_groups"]) == 2
    assert "grad_scalers" in payload1

    # Resume with different vocoder_lr_scale=0.5
    resumed = train_model(
        cache_dir,
        out_dir,
        max_steps=2,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=0,
        vocoder_lr_scale=0.5,
        val_ratio=0.0,
        save_interval=1,
        resume_from=ckpt_step1,
        device="cpu",
        amp=False,
        seed=42,
    )
    assert resumed.steps_completed == 2
    assert math.isfinite(resumed.final_g_loss)
    assert math.isfinite(resumed.final_d_loss)

    ckpt_step2 = out_dir / "checkpoint_step_2.pt"
    payload2 = torch.load(str(ckpt_step2), map_location="cpu", weights_only=True)
    groups2 = payload2["optimizers"]["generator"]["param_groups"]
    assert len(groups2) == 2
    assert groups2[1]["lr"] == pytest.approx(groups2[0]["lr"] * 0.5, rel=1e-5)


def test_train_model_eval_prompts_synthesizes_valid_wav(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
    )
    out_dir = tmp_path / "prompt_eval_run"

    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=1,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=0,
        val_ratio=0.25,
        eval_interval=1,
        eval_prompts=["你好，测试一下。"],
        save_interval=1,
        device="cpu",
        amp=False,
        seed=99,
    )
    assert summary.steps_completed == 1
    assert len(summary.eval_wavs) == 1
    prompt_wav = Path(summary.eval_wavs[0])
    assert prompt_wav == out_dir / "eval" / "step_1_prompt_0.wav"
    assert prompt_wav.is_file()
    raw_header = prompt_wav.read_bytes()[:12]
    assert raw_header[:4] == b"RIFF" and raw_header[8:12] == b"WAVE"
    with wave.open(str(prompt_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() > 0


def test_train_model_segment_size_override_and_checkpoint_pruning(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
        durations=[0.60, 0.65, 0.70, 0.75],
    )
    out_dir = tmp_path / "prune_run"

    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=3,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=1,
        keep_last_checkpoints=1,
        segment_size=12,
        device="cpu",
        amp=False,
        seed=7,
    )
    assert summary.steps_completed == 3
    step_ckpts = sorted(p.name for p in out_dir.glob("checkpoint_step_*.pt"))
    assert step_ckpts == ["checkpoint_step_3.pt"]
    assert (out_dir / "checkpoint_latest.pt").is_file()
    payload = torch.load(str(out_dir / "checkpoint_latest.pt"), map_location="cpu", weights_only=True)
    assert payload["model_config"]["segment_size"] == 12


def test_train_model_supports_v2_flow_layers_and_vocoder_channels_overrides(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
        durations=[0.60, 0.65, 0.70, 0.75],
    )
    out_dir = tmp_path / "v2_arch_run"
    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=1,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=1,
        generator_activation="snake",
        vocoder_channels=24,
        flow_n_layers=3,
        device="cpu",
        amp=False,
        seed=11,
    )
    assert summary.steps_completed == 1
    payload = torch.load(str(out_dir / "checkpoint_latest.pt"), map_location="cpu", weights_only=True)
    assert payload["model_config"]["generator"]["activation"] == "snake"
    assert payload["model_config"]["generator"]["channels"] == 24
    assert payload["model_config"]["flow"]["n_layers"] == 3


def test_train_vocoder_only_hotswap_oobleck_to_vocos_preserves_backbone(tmp_path: Path) -> None:
    cfg = _fast_vits_config(num_speakers=2)
    cfg.segment_size = 8
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
        durations=[0.60, 0.65, 0.70, 0.75],
    )
    base_dir = tmp_path / "oobleck_base"
    train_model(
        cache_dir,
        base_dir,
        config=cfg,
        max_steps=1,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=1,
        device="cpu",
        amp=False,
        seed=13,
    )
    base_payload = torch.load(str(base_dir / "checkpoint_latest.pt"), map_location="cpu", weights_only=True)
    orig_enc_p_w = base_payload["ema_generator"]["enc_p.phone_emb.weight"].clone()

    vocos_dir = tmp_path / "vocos_swap"
    summary = train_model(
        cache_dir,
        vocos_dir,
        finetune_from=base_dir / "checkpoint_latest.pt",
        max_steps=2,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=2,
        vocoder_type="vocos",
        vocos_dim=64,
        vocos_layers=2,
        vocoder_only=True,
        device="cpu",
        amp=False,
        seed=17,
    )
    assert summary.steps_completed == 2
    assert math.isfinite(summary.final_g_loss)
    assert math.isfinite(summary.final_mel_loss)
    swapped = torch.load(str(vocos_dir / "checkpoint_latest.pt"), map_location="cpu", weights_only=True)
    assert swapped["model_config"]["generator"]["vocoder_type"] == "vocos"
    # Frozen backbone weights must remain bit-exact to base checkpoint EMA!
    assert torch.equal(swapped["generator"]["enc_p.phone_emb.weight"], orig_enc_p_w)


def test_train_clean_phase_recipe_hinge_magnitude_mrd_and_ola(tmp_path: Path) -> None:
    """End-to-end CPU smoke test for v2.2 clean speech24k + Hinge + magnitude MRD + OLA recipe."""
    cfg = _fast_vits_config(num_speakers=2)
    cfg.segment_size = 8
    cache_dir = _build_preprocessed_corpus(
        tmp_path / "data",
        speakers=["spk_a", "spk_b"],
        cfg=cfg,
        durations=[0.60, 0.65, 0.70, 0.75],
    )
    out_dir = tmp_path / "clean_vocos"
    summary = train_model(
        cache_dir,
        out_dir,
        config=cfg,
        max_steps=2,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=2,
        vocoder_type="vocos",
        vocos_dim=64,
        vocos_layers=2,
        mel_loss_preset="speech24k",
        gan_loss="hinge",
        mrd_mode="magnitude",
        mrd_loss_coeff=0.1,
        mpd_periods=(2, 3, 5, 7, 11),
        ola_loss_factor=2.0,
        device="cpu",
        amp=False,
        seed=23,
    )
    assert summary.steps_completed == 2
    assert math.isfinite(summary.final_g_loss)
    assert math.isfinite(summary.final_d_loss)
    assert math.isfinite(summary.final_mel_loss)
    metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(metrics_lines[-1])
    assert last["ola"] > 0.0 and math.isfinite(last["ola"])
    assert math.isfinite(last["fm"]) and math.isfinite(last["adv"])
