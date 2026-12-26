# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and parity tests for KBertViTs v3 OT-CFM + HiFTNet ONNX export and Node runtime."""

from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from kbertvits.export.cfm_onnx import (
    export_cfm_model_dir,
    load_cfm_checkpoint_for_export,
    verify_cfm_onnx_parity,
)
from kbertvits.model.cfm import CFMAcousticModel, CFMConfig
from kbertvits.model.hift import CausalHiFTGenerator
from kbertvits.model.text_encoder import TextEncoderConfig


def _tiny_cfm_model(num_speakers: int = 3) -> CFMAcousticModel:
    cfg = CFMConfig(
        n_mels=80,
        num_speakers=num_speakers,
        speaker_channels=64,
        text_encoder=TextEncoderConfig(
            n_vocab=512,
            out_channels=80,
            hidden_channels=64,
            filter_channels=128,
            n_heads=2,
            n_layers=2,
            dropout=0.0,
            bert_channels=32,
            speaker_conditioning_layer=1,
            speaker_channels=64,
        ),
        dp_channels=32,
        dp_layers=2,
        dp_dropout=0.0,
        cfm_dim=64,
        cfm_layers=2,
        cfm_heads=2,
        cfm_intermediate_size=128,
        cfm_dropout=0.0,
    )
    torch.manual_seed(7)
    model = CFMAcousticModel(cfg).eval()
    model.set_mel_stats(torch.full((80,), -4.2), torch.full((80,), 2.1))
    return model


def _tiny_hift() -> CausalHiFTGenerator:
    torch.manual_seed(11)
    return CausalHiFTGenerator().eval()


def test_cfm_checkpoint_speaker_filter_and_onnx_parity_and_node_cli(tmp_path: Path) -> None:
    model = _tiny_cfm_model(num_speakers=3)
    ckpt_path = tmp_path / "cfm_ckpt.pt"
    torch.save(
        {
            "format": "kbertvits_cfm_v3",
            "step": 100,
            "model_config": asdict(model.config),
            "speaker_to_id": {"kbot_lin": 0, "kbot_mio": 1, "reg_extra": 2},
            "model": model.state_dict(),
            "ema_model": model.state_dict(),
        },
        ckpt_path,
    )

    loaded, speakers = load_cfm_checkpoint_for_export(
        ckpt_path, speaker_filter=["kbot_lin", "kbot_mio"], use_ema=True
    )
    assert list(speakers.keys()) == ["kbot_lin", "kbot_mio"]
    assert len(speakers["kbot_lin"]) == 64

    out_dir = export_cfm_model_dir(
        loaded,
        tmp_path / "v3_bundle",
        hift_model=_tiny_hift(),
        speakers=speakers,
        default_voice="kbot_lin",
        quant="fp32",
        hift_fp16=False,
        n_steps=4,
        cfg_scale=0.7,
        temperature=0.667,
    )

    cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["architecture"] == "cfm_hift_v3"
    assert cfg_json["prosody_version"] == 2
    assert cfg_json["dp_type"] == "transformer"
    assert cfg_json["bert_punct_features"] is True
    assert cfg_json["default_voice"] == "kbot_lin"
    assert len(cfg_json["mel_mean"]) == 80
    assert (out_dir / "cfm_encoder.onnx").is_file()
    assert (out_dir / "cfm_estimator.onnx").is_file()
    assert (out_dir / "hift_vocoder.onnx").is_file()

    parity = verify_cfm_onnx_parity(
        loaded, out_dir, t_phone=12, n_steps=4, cfg_scale=0.7, temperature=0.667, max_mel_l1=1e-3
    )
    assert parity.passed, f"CFM ONNX FP32 parity failed: {parity}"
    assert parity.mel_l1 < 1e-3
    assert parity.duration_max_diff == 0.0

    # End-to-end zero-Python Node CLI synthesis smoke test
    runtime_cli = Path("runtime/cli.mjs").resolve()
    out_wav = tmp_path / "node_v3_out.wav"
    proc = subprocess.run(
        [
            "node",
            str(runtime_cli),
            "synth",
            "--model-dir",
            str(out_dir),
            "--text",
            "你好，欢迎使用离线语音。",
            "--out",
            str(out_wav),
            "--voice",
            "kbot_mio",
            "--seed",
            "1234",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Node CLI failed: {proc.stderr}\n{proc.stdout}"
    report = json.loads(proc.stdout)
    assert report["voice"] == "kbot_mio"
    assert report["sampleRate"] == 24000
    assert report["durationSec"] > 0.1
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 2400
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert np.isfinite(pcm).all()
