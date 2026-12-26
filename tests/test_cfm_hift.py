# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""CPU unit tests for KBertViTs v3 OT-CFM acoustic model and Apache-2.0 CosyVoice3 HiFTNet."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from kbertvits.model.cfm import CFMAcousticModel, CFMConfig, cfm_config_from_dict
from kbertvits.model.hift import (
    CausalHiFTGenerator,
    cosyvoice3_mel_config,
    export_hift_onnx,
    load_cosyvoice3_hift,
)
from kbertvits.model.spectral import LogMelSpectrogram
from kbertvits.model.text_encoder import TextEncoderConfig
from kbertvits.train.cfm_trainer import (
    augment_manifest_with_multisentence_stitching,
    preprocess_cfm_dataset,
    remap_cfm_checkpoint_speakers,
    train_cfm_model,
)


def _tiny_cfm_config(num_speakers: int = 2) -> CFMConfig:
    cfg = CFMConfig(
        num_speakers=num_speakers,
        speaker_channels=64,
        text_encoder=TextEncoderConfig(
            n_vocab=512,
            out_channels=80,
            hidden_channels=48,
            filter_channels=96,
            n_heads=2,
            n_layers=2,
            dropout=0.0,
            bert_channels=256,
            speaker_conditioning_layer=1,
            speaker_channels=64,
        ),
        dp_channels=48,
        dp_layers=2,
        dp_dropout=0.0,
        cfm_dim=64,
        cfm_layers=2,
        cfm_heads=2,
        cfm_intermediate_size=128,
        cfm_mlp_kernel_size=3,
        cfm_dropout=0.0,
        cfg_dropout=0.2,
    )
    cfg.resolve_dimensions()
    return cfg


def _write_test_wav(path: Path, duration_sec: float = 1.2, freq_hz: float = 220.0) -> None:
    sr = 24000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * math.pi * freq_hz * t) + 0.08 * np.sin(4.0 * math.pi * freq_hz * t)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_cfm_forward_backward_and_deterministic_cfg_inference() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfm_config(num_speakers=3)
    model = CFMAcousticModel(cfg).train()

    batch, t_ph, t_mel = 2, 8, 24
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (batch, t_ph))
    phone_lengths = torch.tensor([8, 6], dtype=torch.long)
    bert = torch.randn(batch, t_ph, 256)
    mel = torch.randn(batch, 80, t_mel) * 2.0 - 5.0
    mel_lengths = torch.tensor([24, 18], dtype=torch.long)
    speaker_id = torch.tensor([0, 2], dtype=torch.long)

    losses = model(phone, phone_lengths, bert, mel, mel_lengths, speaker_id, global_step=0)
    for key in ("total", "cfm", "prior", "duration"):
        assert torch.isfinite(losses[key]) and losses[key].item() >= 0.0

    losses["total"].backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"

    model.eval()
    mel_a, mask_a, w_a = model.infer_mel(
        phone[:1], phone_lengths[:1], bert[:1], speaker_id[:1],
        n_steps=4, cfg_scale=0.7, temperature=0.667, seed=123,
    )
    mel_b, mask_b, w_b = model.infer_mel(
        phone[:1], phone_lengths[:1], bert[:1], speaker_id[:1],
        n_steps=4, cfg_scale=0.7, temperature=0.667, seed=123,
    )
    assert mel_a.shape[0] == 1 and mel_a.shape[1] == 80 and mel_a.shape[2] >= 8
    assert torch.isfinite(mel_a).all()
    assert torch.allclose(mel_a, mel_b, atol=1e-6)
    assert torch.equal(mask_a, mask_b)
    assert torch.equal(w_a, w_b)


def test_hift_generator_shapes_and_onnx_export(tmp_path: Path) -> None:
    torch.manual_seed(11)
    hift = CausalHiFTGenerator().eval()
    mel = torch.randn(1, 80, 12) * 2.0 - 5.0
    noise = torch.rand(1, 12 * 480, 9)
    with torch.no_grad():
        wav = hift(mel, noise)
    assert wav.shape == (1, 1, 12 * 480)
    assert torch.isfinite(wav).all()

    onnx_path = export_hift_onnx(hift, tmp_path / "hift_fp16.onnx", fp16=True, keep_f0_fp32=True)
    assert onnx_path.is_file()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    try:
        (out_ort,) = sess.run(["audio"], {"mel": mel.numpy(), "source_noise": noise.numpy()})
        assert out_ort.shape == (1, 1, 12 * 480)
        assert np.isfinite(out_ort).all()
    finally:
        del sess


def test_cosyvoice3_hift_pretrained_load_and_fp16_parity_if_present(tmp_path: Path) -> None:
    weights = Path("pretrained/cosyvoice3-hift/hift.pt")
    if not weights.is_file():
        pytest.skip("pretrained/cosyvoice3-hift/hift.pt not present")
    hift = load_cosyvoice3_hift(weights, device="cpu", fuse=True)
    mel_ext = LogMelSpectrogram(cosyvoice3_mel_config())
    wav_path = tmp_path / "tone.wav"
    _write_test_wav(wav_path, duration_sec=0.8, freq_hz=220.0)
    import soundfile as sf

    x, _ = sf.read(str(wav_path))
    mel = mel_ext(torch.from_numpy(x.astype(np.float32))[None, :])
    gen = torch.Generator().manual_seed(1986)
    noise = torch.rand((1, mel.shape[-1] * 480, 9), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        pt_wav = hift(mel, noise).squeeze().numpy()

    onnx_path = export_hift_onnx(hift, tmp_path / "cosy3_hift_fp16.onnx", fp16=True, keep_f0_fp32=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    try:
        ort_wav = sess.run(["audio"], {"mel": mel.numpy(), "source_noise": noise.numpy()})[0].squeeze()
    finally:
        del sess

    mel_pt = mel_ext(torch.from_numpy(pt_wav.astype(np.float32))[None, :])
    mel_ort = mel_ext(torch.from_numpy(ort_wav.astype(np.float32))[None, :])
    mel_l1 = float((mel_pt - mel_ort).abs().mean().item())
    # Keeping f0_predictor in FP32 keeps ONNX FP16 Mel parity razor-tight!
    assert mel_l1 < 0.05, f"Expected tight HiFTNet ONNX FP16 parity, got Mel-L1={mel_l1:.4f}"


def test_cfm_preprocess_train_resume_and_speaker_remap_smoke(tmp_path: Path) -> None:
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    records = []
    for idx, (spk, txt) in enumerate(
        [
            ("spk_a", "你好，今天天气很好。"),
            ("spk_a", "本地语音引擎已经启动。"),
            ("spk_b", "Hello world, testing audio."),
            ("spk_b", "Everything runs locally."),
        ]
    ):
        wpath = wav_dir / f"u{idx}.wav"
        _write_test_wav(wpath, duration_sec=1.5 + 0.1 * idx, freq_hz=200.0 + 25.0 * idx)
        rec = {
            "id": f"u{idx}",
            "audio_path": str(wpath),
            "text": txt,
            "language": "zh" if idx < 2 else "en",
            "speaker_id": spk,
            "source_id": "unit_test",
            "license": "Apache-2.0",
            "provenance": "synthetic_open" if idx == 0 else "real_public",
        }
        if idx == 0:
            rec["teacher_model_id"] = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            rec["anti_distill_free"] = True
        records.append(rec)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    cache_dir = tmp_path / "cfm_cache"
    pre = preprocess_cfm_dataset(
        manifest,
        cache_dir,
        bert_model_or_path=None,
        trim_silence=False,
        device="cpu",
    )
    assert pre.kept_records == 4
    assert pre.num_speakers == 2
    assert pre.hop_length == 480 and pre.n_mels == 80

    cfg = _tiny_cfm_config(num_speakers=2)
    run_dir = tmp_path / "cfm_run"
    summary1 = train_cfm_model(
        cache_dir,
        run_dir,
        config=cfg,
        max_steps=2,
        batch_size=2,
        warmup_steps=1,
        val_ratio=0.25,
        eval_interval=2,
        eval_samples=1,
        save_interval=2,
        device="cpu",
        amp=False,
        seed=42,
    )
    assert summary1.steps_completed == 2
    assert math.isfinite(summary1.final_total_loss)
    assert summary1.val_mel_l1 is not None and math.isfinite(summary1.val_mel_l1)

    # Resume to step 3
    summary2 = train_cfm_model(
        cache_dir,
        run_dir,
        max_steps=3,
        batch_size=2,
        warmup_steps=1,
        val_ratio=0.25,
        save_interval=1,
        resume_from=run_dir / "checkpoint_latest.pt",
        device="cpu",
        amp=False,
        seed=42,
    )
    assert summary2.steps_completed == 3

    # Speaker-name remapping for Stage 2 fine-tuning
    remapped = remap_cfm_checkpoint_speakers(
        run_dir / "checkpoint_latest.pt",
        {"spk_b": 0, "spk_a": 1},
        tmp_path / "remapped.pt",
    )
    ft_summary = train_cfm_model(
        cache_dir,
        tmp_path / "cfm_ft",
        max_steps=1,
        batch_size=2,
        warmup_steps=0,
        val_ratio=0.0,
        save_interval=1,
        finetune_from=remapped,
        device="cpu",
        amp=False,
        seed=99,
    )
    assert ft_summary.steps_completed == 1
    assert math.isfinite(ft_summary.final_total_loss)


def test_cfm_v3_0_config_backward_compatibility_and_multisentence_stitching(tmp_path: Path) -> None:
    # Legacy v3.0 dict without dp_type must default cleanly to Conv1d DP (prosody_version=1)
    legacy_cfg = cfm_config_from_dict(
        {
            "n_mels": 80,
            "num_speakers": 2,
            "speaker_channels": 64,
            "dp_channels": 32,
            "dp_layers": 2,
            "dp_dropout": 0.0,
            "cfm_dim": 64,
            "cfm_layers": 2,
            "cfm_heads": 2,
            "cfm_intermediate_size": 128,
            "text_encoder": {
                "n_vocab": 512,
                "out_channels": 80,
                "hidden_channels": 48,
                "filter_channels": 96,
                "n_heads": 2,
                "n_layers": 2,
                "dropout": 0.0,
                "bert_channels": 256,
                "speaker_conditioning_layer": 1,
                "speaker_channels": 64,
            },
        }
    )
    assert legacy_cfg.dp_type == "conv"
    assert legacy_cfg.prosody_version == 1
    assert legacy_cfg.bert_punct_features is False
    legacy_model = CFMAcousticModel(legacy_cfg).eval()
    ph = torch.tensor([[1, 15, 0, 40, 2]], dtype=torch.long)
    mel_leg, _, _ = legacy_model.infer_mel(
        ph, torch.tensor([5]), torch.zeros(1, 5, 256), torch.tensor([0]), n_steps=2, seed=7
    )
    assert mel_leg.shape[1] == 80 and torch.isfinite(mel_leg).all()

    # Multi-sentence stitching creates compliant 2-3 sentence clips with realistic pauses
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    rows = []
    for idx, txt in enumerate(["你好世界", "今天天气真不错。", "我们开始测试！"]):
        wp = wav_dir / f"s{idx}.wav"
        _write_test_wav(wp, duration_sec=1.0 + 0.1 * idx, freq_hz=220.0 + 20.0 * idx)
        rows.append(
            {
                "id": f"s{idx}",
                "audio_path": str(wp),
                "text": txt,
                "language": "zh",
                "speaker_id": "spk_a",
                "source_id": "unit_test",
                "license": "Apache-2.0",
                "provenance": "real_public",
            }
        )
    src_m = tmp_path / "src.jsonl"
    src_m.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stitched_m = tmp_path / "stitched.jsonl"
    summary = augment_manifest_with_multisentence_stitching(
        src_m,
        stitched_m,
        tmp_path / "stitched_wavs",
        stitch_ratio=0.7,
        max_sentences=3,
        seed=42,
    )
    assert summary.source_records == 3
    assert summary.stitched_records >= 2
    assert summary.total_records == 3 + summary.stitched_records

    out_rows = [json.loads(l) for l in stitched_m.read_text(encoding="utf-8").splitlines() if l.strip()]
    stitched_rows = [r for r in out_rows if r["id"].startswith("stitch_")]
    assert len(stitched_rows) == summary.stitched_records
    for sr in stitched_rows:
        assert Path(sr["audio_path"]).is_file()
        assert any(p in sr["text"][:-1] for p in "。！？.!?")
