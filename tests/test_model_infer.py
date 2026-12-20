# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 1 tests: VITSConfig, pure-PyTorch spectral transforms, and VITSModel.infer()."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from kbertvits.model import (
    GeneratorConfig,
    LogMelSpectrogram,
    MelConfig,
    PosteriorEncoderConfig,
    SpecExtractor,
    VITSConfig,
    VITSModel,
    tiny_24k_config,
)


def _tiny_fast_config(*, num_speakers: int = 8, n_vocab: int = 64) -> VITSConfig:
    """Smaller layer count variant of tiny-24k for fast unit-test execution."""
    cfg = tiny_24k_config(num_speakers=num_speakers, n_vocab=n_vocab)
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.flow.n_layers = 2
    cfg.flow.n_flows = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.resolve_dimensions()
    return cfg


def test_tiny_24k_config_defaults_and_invariants() -> None:
    cfg = tiny_24k_config(num_speakers=12, n_vocab=320)

    assert cfg.mel.sample_rate == 24000
    assert cfg.mel.n_fft == 1024
    assert cfg.mel.win_length == 1024
    assert cfg.mel.hop_length == 256
    assert cfg.mel.n_mels == 128
    assert cfg.mel.f_min == 40.0
    assert cfg.mel.f_max == 12000.0

    assert cfg.text_encoder.n_vocab == 320
    assert cfg.text_encoder.bert_channels == 256
    assert cfg.text_encoder.out_channels == 192
    assert cfg.text_encoder.hidden_channels == 192
    assert cfg.text_encoder.filter_channels == 768
    assert cfg.text_encoder.n_heads == 4
    assert cfg.text_encoder.n_layers == 12
    assert cfg.text_encoder.speaker_conditioning_layer == 8
    assert cfg.text_encoder.speaker_channels == 512

    assert cfg.posterior_encoder.in_channels == 513
    assert cfg.posterior_encoder.out_channels == 192
    assert cfg.posterior_encoder.speaker_channels == 512

    assert cfg.generator.channels == 64
    assert cfg.generator.c_mults == [1, 2, 4, 8]
    assert cfg.generator.strides == [2, 4, 4, 8]
    assert cfg.generator.activation == "silu"
    assert math.prod(cfg.generator.strides) == cfg.mel.hop_length

    assert cfg.speaker_encoder.num_speakers == 12
    assert cfg.speaker_encoder.input_channels == 513
    assert cfg.speaker_encoder.output_channels == 512


def test_vits_config_rejects_mismatched_strides_and_spec_channels() -> None:
    with pytest.raises(ValueError, match="strides"):
        cfg = tiny_24k_config()
        cfg.generator.strides = [2, 4, 4, 4]  # product 128 != hop_length 256
        cfg.resolve_dimensions()

    with pytest.raises(ValueError, match="c_mults"):
        cfg = tiny_24k_config()
        cfg.generator.c_mults = [1, 2, 4]  # length 3 != len(strides) 4
        cfg.resolve_dimensions()

    with pytest.raises(ValueError, match="in_channels"):
        VITSConfig(
            mel=MelConfig(sample_rate=24000, n_fft=1024, win_length=1024, hop_length=256),
            posterior_encoder=PosteriorEncoderConfig(
                in_channels=1025,
                out_channels=192,
                hidden_channels=192,
                kernel_size=5,
                dilation_rate=1,
                n_layers=16,
            ),
        )


def test_vits_config_supports_44k_parameterization() -> None:
    cfg = VITSConfig(
        mel=MelConfig(
            sample_rate=44100,
            n_fft=2048,
            win_length=2048,
            hop_length=512,
            n_mels=128,
            f_min=40.0,
            f_max=None,
        ),
        generator=GeneratorConfig(
            latent_dim=192,
            channels=32,
            c_mults=[1, 2, 4, 8, 16],
            strides=[2, 2, 4, 4, 8],
            activation="snake",
        ),
    )
    cfg.text_encoder.bert_channels = 1024
    cfg.resolve_dimensions()

    assert cfg.mel.f_max == 22050.0
    assert cfg.posterior_encoder.in_channels == 1025
    assert cfg.speaker_encoder.input_channels == 1025
    assert math.prod(cfg.generator.strides) == 512


@pytest.mark.parametrize(
    ("sample_rate", "n_fft", "hop_length", "n_mels"),
    [
        (24000, 1024, 256, 128),
        (44100, 2048, 512, 128),
    ],
)
def test_pure_pytorch_spec_and_logmel_transforms(
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> None:
    mel_cfg = MelConfig(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=40.0,
        f_max=None,
    )
    spec_extractor = SpecExtractor(mel_cfg)
    mel_extractor = LogMelSpectrogram(mel_cfg)

    n_frames = 12
    t = torch.arange(n_frames * hop_length, dtype=torch.float32) / sample_rate
    wave_2d = torch.stack([0.5 * torch.sin(2.0 * math.pi * 1000.0 * t), 0.25 * torch.cos(2.0 * math.pi * 440.0 * t)])
    wave_3d = wave_2d.unsqueeze(1)

    spec_2d = spec_extractor(wave_2d)
    spec_3d = spec_extractor(wave_3d)
    mel_2d = mel_extractor(wave_2d)
    mel_3d = mel_extractor(wave_3d)

    assert spec_2d.shape == (2, n_fft // 2 + 1, n_frames)
    assert mel_2d.shape == (2, n_mels, n_frames)
    assert torch.isfinite(spec_2d).all()
    assert torch.isfinite(mel_2d).all()
    assert torch.equal(spec_2d, spec_3d)
    assert torch.equal(mel_2d, mel_3d)

    # Pure 1000 Hz sine in item 0 should peak in a higher mel bin than 440 Hz in item 1.
    peak_1000 = int(mel_2d[0].mean(dim=-1).argmax().item())
    peak_440 = int(mel_2d[1].mean(dim=-1).argmax().item())
    assert peak_1000 > peak_440

    # Verify Slaney filterbank non-negativity and full-band non-zero support.
    assert (mel_extractor.mel_basis >= 0).all()
    assert (mel_extractor.mel_basis.sum(dim=-1) > 0).all()


def test_vits_model_infer_tiny_24k_shapes_and_determinism() -> None:
    torch.manual_seed(42)
    cfg = tiny_24k_config(num_speakers=8, n_vocab=64)
    model = VITSModel(cfg)

    batch, t_phone = 2, 9
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (batch, t_phone))
    phone_lengths = torch.tensor([9, 6], dtype=torch.long)
    bert = torch.randn(batch, t_phone, cfg.text_encoder.bert_channels)
    speaker_id = torch.tensor([1, 3], dtype=torch.long)

    # Deterministic mode must be bit-for-bit identical even before explicit .eval().
    audio_1, attn_1, spec_mask_1, durations_1 = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    audio_2, attn_2, spec_mask_2, durations_2 = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )

    t_mel = int(durations_1.sum(dim=(1, 2)).max().item())
    assert t_mel >= 9
    assert audio_1.shape == (batch, 1, t_mel * cfg.mel.hop_length)
    assert attn_1.shape == (batch, 1, t_mel, t_phone)
    assert spec_mask_1.shape == (batch, 1, t_mel)
    assert durations_1.shape == (batch, 1, t_phone)
    assert torch.isfinite(audio_1).all()
    assert torch.isfinite(durations_1).all()
    # Padded phonemes in batch item 1 (indices >= 6) must have zero duration.
    assert torch.all(durations_1[1, 0, 6:] == 0)

    assert torch.equal(audio_1, audio_2)
    assert torch.equal(attn_1, attn_2)
    assert torch.equal(spec_mask_1, spec_mask_2)
    assert torch.equal(durations_1, durations_2)

    # Scalar 1D Tensor controls (ONNX export contract) must match float controls bit-for-bit.
    audio_t, _, _, durations_t = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=torch.tensor([0.0]),
        length_scale=torch.tensor([1.0]),
        noise_scale_w=torch.tensor([0.0]),
        sdp_ratio=torch.tensor([0.0]),
    )
    assert torch.equal(audio_1, audio_t)
    assert torch.equal(durations_1, durations_t)

    # Default stochastic path (both float and scalar Tensor controls) produces finite valid audio.
    audio_s, _, _, dur_s = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=0.667,
        length_scale=1.0,
        noise_scale_w=0.8,
        sdp_ratio=0.5,
    )
    t_mel_s = int(dur_s.sum(dim=(1, 2)).max().item())
    assert audio_s.shape == (batch, 1, t_mel_s * cfg.mel.hop_length)
    assert torch.isfinite(audio_s).all()

    audio_st, _, _, dur_st = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=torch.tensor([0.667]),
        length_scale=torch.tensor([1.0]),
        noise_scale_w=torch.tensor([0.8]),
        sdp_ratio=torch.tensor([0.5]),
    )
    t_mel_st = int(dur_st.sum(dim=(1, 2)).max().item())
    assert audio_st.shape == (batch, 1, t_mel_st * cfg.mel.hop_length)
    assert torch.isfinite(audio_st).all()


def test_vits_model_infer_with_precomputed_speaker_embedding_and_reference() -> None:
    torch.manual_seed(7)
    cfg = _tiny_fast_config(num_speakers=4, n_vocab=32)
    model = VITSModel(cfg).eval()

    batch, t_phone = 2, 7
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (batch, t_phone))
    phone_lengths = torch.tensor([7, 5], dtype=torch.long)
    bert = torch.randn(batch, t_phone, cfg.text_encoder.bert_channels)
    speaker_id = torch.tensor([0, 2], dtype=torch.long)

    # Precomputed 3D and 2D speaker_embedding must reproduce speaker_id path exactly.
    g_3d = model.speaker_encoder.inference(speaker_id=speaker_id)
    g_2d = g_3d.squeeze(-1)

    audio_id, _, _, dur_id = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    audio_g3, _, _, dur_g3 = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_embedding=g_3d,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    audio_g2, _, _, dur_g2 = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_embedding=g_2d,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    assert torch.equal(audio_id, audio_g3)
    assert torch.equal(audio_id, audio_g2)
    assert torch.equal(dur_id, dur_g3)
    assert torch.equal(dur_id, dur_g2)

    # Reference spectrogram speaker conditioning path.
    ref_spec = torch.randn(batch, cfg.posterior_encoder.in_channels, 16)
    ref_lengths = torch.tensor([16, 10], dtype=torch.long)
    audio_ref, _, _, dur_ref = model.infer(
        phone,
        phone_lengths,
        bert,
        reference=ref_spec,
        reference_lengths=ref_lengths,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    t_mel = int(dur_ref.sum(dim=(1, 2)).max().item())
    assert audio_ref.shape == (batch, 1, t_mel * cfg.mel.hop_length)
    assert torch.isfinite(audio_ref).all()


def test_vits_model_infer_44k_parameterized() -> None:
    torch.manual_seed(11)
    cfg = VITSConfig(
        mel=MelConfig(
            sample_rate=44100,
            n_fft=2048,
            win_length=2048,
            hop_length=512,
            n_mels=128,
            f_min=40.0,
            f_max=None,
        ),
        generator=GeneratorConfig(
            latent_dim=192,
            channels=16,
            c_mults=[1, 2, 4, 8, 16],
            strides=[2, 2, 4, 4, 8],
            activation="snake",
        ),
    )
    cfg.text_encoder.n_vocab = 32
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.text_encoder.bert_channels = 1024
    cfg.flow.n_layers = 1
    cfg.flow.n_flows = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.resolve_dimensions()

    model = VITSModel(cfg).eval()
    phone = torch.randint(0, 32, (1, 5))
    phone_lengths = torch.tensor([5], dtype=torch.long)
    bert = torch.randn(1, 5, 1024)
    speaker_id = torch.tensor([0], dtype=torch.long)

    audio, _, _, durations = model.infer(
        phone,
        phone_lengths,
        bert,
        speaker_id=speaker_id,
        noise_scale=0.0,
        noise_scale_w=0.0,
        sdp_ratio=0.0,
    )
    t_mel = int(durations.sum(dim=(1, 2)).max().item())
    assert audio.shape == (1, 1, t_mel * 512)
    assert torch.isfinite(audio).all()


def test_inference_import_graph_never_loads_align_or_forbidden_libs() -> None:
    script = """
import sys
import torch
from kbertvits.model import VITSModel, tiny_24k_config, SpecExtractor, LogMelSpectrogram

cfg = tiny_24k_config(num_speakers=4, n_vocab=32)
cfg.text_encoder.n_layers = 2
cfg.text_encoder.speaker_conditioning_layer = 1
cfg.flow.n_layers = 1
cfg.flow.n_flows = 2
cfg.duration_predictor.n_layers = 1
cfg.duration_predictor.n_flows = 1
cfg.duration_predictor.n_post_flows = 1
cfg.resolve_dimensions()

model = VITSModel(cfg).eval()
phone = torch.randint(0, 32, (1, 5))
phone_lengths = torch.tensor([5], dtype=torch.long)
bert = torch.randn(1, 5, cfg.text_encoder.bert_channels)
speaker_id = torch.tensor([0], dtype=torch.long)
audio, _, _, _ = model.infer(
    phone,
    phone_lengths,
    bert,
    speaker_id=speaker_id,
    noise_scale=0.0,
    noise_scale_w=0.0,
    sdp_ratio=0.0,
)
_ = SpecExtractor(cfg.mel)(audio)
_ = LogMelSpectrogram(cfg.mel)(audio)

forbidden = ("kbertvits.align", "monotonic_align", "torchaudio", "av", "torchcodec")
loaded = [
    name
    for name in sys.modules
    if any(name == pkg or name.startswith(pkg + ".") for pkg in forbidden)
]
assert not loaded, f"Forbidden modules loaded during inference: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_text_and_posterior_encoders_clamp_logs_for_fp16_safety() -> None:
    cfg = _tiny_fast_config(num_speakers=2, n_vocab=32)
    model = VITSModel(cfg).eval()
    with torch.no_grad():
        # Force extreme positive and negative biases on the logs half of proj.
        c = model.enc_p.out_channels
        model.enc_p.proj.bias[c : c + c // 2].fill_(50.0)
        model.enc_p.proj.bias[c + c // 2 :].fill_(-50.0)
        model.enc_q.proj.bias[c : c + c // 2].fill_(50.0)
        model.enc_q.proj.bias[c + c // 2 :].fill_(-50.0)

        phone = torch.randint(0, 32, (1, 5))
        phone_lengths = torch.tensor([5], dtype=torch.long)
        bert = torch.randn(1, 5, cfg.text_encoder.bert_channels)
        spec = torch.randn(1, cfg.posterior_encoder.in_channels, 12)
        spec_lengths = torch.tensor([12], dtype=torch.long)
        g = model.speaker_encoder.inference(speaker_id=torch.tensor([0]))

        _, _, logs_p, _ = model.enc_p(phone, phone_lengths, bert, g)
        z, _, logs_q, _ = model.enc_q(spec, spec_lengths, g)

    assert float(logs_p.max().item()) <= 2.5 + 1e-6
    assert float(logs_p.min().item()) >= -8.0 - 1e-6
    assert float(logs_q.max().item()) <= 2.5 + 1e-6
    assert float(logs_q.min().item()) >= -8.0 - 1e-6
    assert torch.isfinite(z).all()


def test_snake_beta_clamps_extreme_logscale_and_stays_finite_in_bf16() -> None:
    from kbertvits.model.stable_audio import SnakeBeta

    snake = SnakeBeta(in_features=8, alpha_logscale=True)
    with torch.no_grad():
        snake.alpha.fill_(50.0)
        snake.beta.fill_(-50.0)
    x = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    y = snake(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()


def test_vocos_decoder_istft_matches_torch_istft_and_vits_infer_shapes() -> None:
    from kbertvits.model.vocos import ExactISTFTHead

    head = ExactISTFTHead(dim=32, n_fft=1024, hop_length=256).eval()
    torch.manual_seed(7)
    x = torch.randn(2, 32, 19)
    with torch.no_grad():
        audio = head(x)
    assert audio.shape == (2, 1, 19 * 256)
    assert torch.isfinite(audio).all()

    cfg = _tiny_fast_config(num_speakers=2, n_vocab=32)
    cfg.generator.vocoder_type = "vocos"
    cfg.generator.vocos_dim = 64
    cfg.generator.vocos_intermediate_dim = 192
    cfg.generator.vocos_num_layers = 2
    cfg.resolve_dimensions()
    model = VITSModel(cfg).eval()
    phone = torch.randint(1, 32, (1, 8))
    phone_len = torch.tensor([8], dtype=torch.long)
    bert = torch.randn(1, 8, cfg.text_encoder.bert_channels)
    spk = torch.tensor([0], dtype=torch.long)
    with torch.no_grad():
        wav, _, _, dur = model.infer(phone, phone_len, bert, spk, noise_scale=0.0, sdp_ratio=0.0)
    assert wav.ndim == 3 and wav.shape[0] == 1 and wav.shape[1] == 1
    assert wav.shape[2] == int(dur.sum().item()) * cfg.mel.hop_length
    assert torch.isfinite(wav).all()
