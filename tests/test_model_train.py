# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 1 (training) tests: VITSModel.forward(), Discriminator, losses, and gradients."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from kbertvits.model import (
    Discriminator,
    GeneratorConfig,
    MelConfig,
    MultiScaleMelSpectrogramLoss,
    PosteriorEncoderConfig,
    SpecExtractor,
    VITSConfig,
    VITSModel,
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
    slice_segments,
    tiny_24k_config,
)


def _assert_all_grads_finite_and_connected(module: torch.nn.Module, name: str) -> None:
    params = [p for p in module.parameters() if p.requires_grad]
    assert params, f"{name} has no trainable parameters"
    total_norm = 0.0
    for param_name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient for {name}.{param_name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}.{param_name}"
        total_norm += float(param.grad.detach().abs().sum().item())
    assert total_norm > 0.0, f"All gradients in {name} are identically zero"


def test_tiny_24k_training_step_forward_losses_and_gradients() -> None:
    torch.manual_seed(123)
    cfg = tiny_24k_config(num_speakers=8, n_vocab=64)
    # Keep tiny-24k dimensions (24 kHz, hop=256, n_fft=1024, bert=256, channels=64,
    # strides=[2,4,4,8], c_mults=[1,2,4,8]) with compact layer depth for fast CPU test.
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.posterior_encoder.n_layers = 4
    cfg.flow.n_layers = 2
    cfg.flow.n_flows = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.segment_size = 16
    cfg.resolve_dimensions()

    model = VITSModel(cfg).train()
    disc = Discriminator().train()
    spec_extractor = SpecExtractor(cfg.mel)
    mel_loss_fn = MultiScaleMelSpectrogramLoss(sample_rate=cfg.mel.sample_rate)

    batch, t_phone, t_frames = 4, 8, 24
    hop = cfg.mel.hop_length
    wav = torch.randn(batch, 1, t_frames * hop) * 0.25
    spec = spec_extractor(wav)
    assert spec.shape == (batch, 513, t_frames)

    phone = torch.randint(0, cfg.text_encoder.n_vocab, (batch, t_phone))
    phone_lengths = torch.tensor([8, 7, 6, 5], dtype=torch.long)
    spec_lengths = torch.tensor([24, 22, 20, 18], dtype=torch.long)
    bert = torch.randn(batch, t_phone, cfg.text_encoder.bert_channels)
    speaker_id = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    (
        audio,
        l_length,
        attn,
        ids_slice,
        x_mask,
        spec_mask,
        (z, z_p, m_p, logs_p, m_q, logs_q),
    ) = model(
        phone,
        phone_lengths,
        bert,
        spec,
        spec_lengths,
        speaker_id,
        global_step=10,
    )

    assert audio.shape == (batch, 1, cfg.segment_size * hop)
    assert l_length.shape == (batch,)
    assert attn.shape == (batch, 1, t_frames, t_phone)
    assert ids_slice.shape == (batch,)
    assert x_mask.shape == (batch, 1, t_phone)
    assert spec_mask.shape == (batch, 1, t_frames)
    for tensor in (audio, l_length, attn, z, z_p, m_p, logs_p, m_q, logs_q):
        assert torch.isfinite(tensor).all()

    # Alignment must assign every valid frame to exactly one valid phoneme.
    for b in range(batch):
        assert int(attn[b].sum().item()) == int(spec_lengths[b].item())

    y_slice = slice_segments(wav, ids_slice * hop, cfg.segment_size * hop)
    assert y_slice.shape == audio.shape

    # 1. Discriminator backward step
    disc.zero_grad()
    y_d_r, y_d_g, _, _ = disc(y_slice, audio.detach())
    loss_d, r_losses, g_losses = discriminator_loss(y_d_r, y_d_g)
    assert torch.isfinite(loss_d)
    assert len(r_losses) == len(g_losses) == 11
    loss_d.backward()
    _assert_all_grads_finite_and_connected(disc.mpd, "disc.mpd")
    _assert_all_grads_finite_and_connected(disc.mrd, "disc.mrd")

    # 2. Generator / acoustic model backward step
    disc.zero_grad()
    model.zero_grad()
    y_d_r, y_d_g, fmap_r, fmap_g = disc(y_slice, audio)
    loss_mel = mel_loss_fn(y_slice, audio)
    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, spec_mask)
    loss_fm = feature_loss(fmap_r, fmap_g)
    loss_gen, gen_losses = generator_loss(y_d_g)
    loss_dur = l_length.sum()

    for loss_val in (loss_mel, loss_kl, loss_fm, loss_gen, loss_dur):
        assert loss_val.ndim == 0
        assert torch.isfinite(loss_val)
    assert len(gen_losses) == 11

    total_g_loss = loss_mel + loss_kl + loss_fm + loss_gen + loss_dur
    total_g_loss.backward()

    for sub_name, submodule in (
        ("enc_p", model.enc_p),
        ("enc_q", model.enc_q),
        ("flow", model.flow),
        ("dp", model.dp),
        ("dec", model.dec),
        ("speaker_encoder", model.speaker_encoder),
    ):
        _assert_all_grads_finite_and_connected(submodule, f"model.{sub_name}")


def test_parameterized_44k_training_step_forward_losses_and_gradients() -> None:
    torch.manual_seed(77)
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
        posterior_encoder=PosteriorEncoderConfig(
            in_channels=None,
            out_channels=192,
            hidden_channels=192,
            kernel_size=5,
            dilation_rate=1,
            n_layers=2,
            speaker_channels=512,
        ),
        generator=GeneratorConfig(
            out_channels=1,
            latent_dim=192,
            channels=72,
            c_mults=[1, 2, 4, 8, 16],
            strides=[2, 2, 4, 4, 8],
            activation="snake",
            speaker_channels=512,
        ),
        segment_size=8,
    )
    cfg.text_encoder.n_vocab = 48
    cfg.text_encoder.bert_channels = 1024
    cfg.text_encoder.n_layers = 2
    cfg.text_encoder.speaker_conditioning_layer = 1
    cfg.flow.n_layers = 1
    cfg.flow.n_flows = 2
    cfg.duration_predictor.n_layers = 1
    cfg.duration_predictor.n_flows = 1
    cfg.duration_predictor.n_post_flows = 1
    cfg.resolve_dimensions()

    assert cfg.mel.f_max == 22050.0
    assert cfg.posterior_encoder.in_channels == 1025
    assert cfg.speaker_encoder.input_channels == 1025

    model = VITSModel(cfg).train()
    disc = Discriminator(periods=(2, 3), fft_sizes=(512, 1024)).train()
    spec_extractor = SpecExtractor(cfg.mel)
    mel_loss_fn = MultiScaleMelSpectrogramLoss(sample_rate=44100)
    assert mel_loss_fn.sample_rate == 44100
    assert mel_loss_fn.f_max == 22050.0
    for mel_transform in mel_loss_fn.mel_transforms:
        assert mel_transform.sample_rate == 44100
        assert mel_transform.f_max == 22050.0

    batch, t_phone, t_frames = 2, 6, 12
    hop = cfg.mel.hop_length
    wav = torch.randn(batch, 1, t_frames * hop) * 0.25
    spec = spec_extractor(wav)
    assert spec.shape == (batch, 1025, t_frames)

    phone = torch.randint(0, cfg.text_encoder.n_vocab, (batch, t_phone))
    phone_lengths = torch.tensor([6, 5], dtype=torch.long)
    spec_lengths = torch.tensor([12, 10], dtype=torch.long)
    bert = torch.randn(batch, t_phone, 1024)
    speaker_id = torch.tensor([0, 1], dtype=torch.long)

    (
        audio,
        l_length,
        _attn,
        ids_slice,
        _x_mask,
        spec_mask,
        (_z, z_p, m_p, logs_p, _m_q, logs_q),
    ) = model(phone, phone_lengths, bert, spec, spec_lengths, speaker_id)

    assert audio.shape == (batch, 1, cfg.segment_size * hop)
    y_slice = slice_segments(wav, ids_slice * hop, cfg.segment_size * hop)

    # Discriminator step
    disc.zero_grad()
    y_d_r, y_d_g, _, _ = disc(y_slice, audio.detach())
    loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
    assert torch.isfinite(loss_d)
    loss_d.backward()
    _assert_all_grads_finite_and_connected(disc, "disc_44k")

    # Generator step
    disc.zero_grad()
    model.zero_grad()
    _, y_d_g, fmap_r, fmap_g = disc(y_slice, audio)
    loss_mel = mel_loss_fn(y_slice, audio)
    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, spec_mask)
    loss_fm = feature_loss(fmap_r, fmap_g)
    loss_gen, _ = generator_loss(y_d_g)
    loss_dur = l_length.sum()

    total_g_loss = loss_mel + loss_kl + loss_fm + loss_gen + loss_dur
    assert torch.isfinite(total_g_loss)
    total_g_loss.backward()

    for sub_name, submodule in (
        ("enc_p", model.enc_p),
        ("enc_q", model.enc_q),
        ("flow", model.flow),
        ("dp", model.dp),
        ("dec", model.dec),
        ("speaker_encoder", model.speaker_encoder),
    ):
        _assert_all_grads_finite_and_connected(submodule, f"model_44k.{sub_name}")


def test_multiscale_mel_loss_sample_rate_parameterization_and_validation() -> None:
    loss_24k = MultiScaleMelSpectrogramLoss(sample_rate=24000)
    loss_44k = MultiScaleMelSpectrogramLoss(sample_rate=44100)

    assert loss_24k.f_max == 12000.0
    assert loss_44k.f_max == 22050.0
    assert all(t.sample_rate == 24000 and t.f_max == 12000.0 for t in loss_24k.mel_transforms)
    assert all(t.sample_rate == 44100 and t.f_max == 22050.0 for t in loss_44k.mel_transforms)

    torch.manual_seed(0)
    x = torch.randn(2, 1, 4096)
    y = torch.randn(2, 1, 4096)
    assert float(loss_24k(x, x).item()) == 0.0
    assert float(loss_24k(x, y).item()) > 0.0

    with pytest.raises(ValueError, match="same length"):
        MultiScaleMelSpectrogramLoss(sample_rate=24000, n_mels=(5, 10), window_lengths=(32,))


def test_training_path_uses_lazy_align_and_never_loads_forbidden_libs() -> None:
    script = """
import sys
import torch
from kbertvits.model import (
    Discriminator,
    MultiScaleMelSpectrogramLoss,
    SpecExtractor,
    VITSModel,
    tiny_24k_config,
)

cfg = tiny_24k_config(num_speakers=4, n_vocab=32)
cfg.text_encoder.n_layers = 1
cfg.text_encoder.speaker_conditioning_layer = 0
cfg.posterior_encoder.n_layers = 2
cfg.flow.n_layers = 1
cfg.flow.n_flows = 1
cfg.duration_predictor.n_layers = 1
cfg.duration_predictor.n_flows = 1
cfg.duration_predictor.n_post_flows = 1
cfg.segment_size = 8
cfg.resolve_dimensions()

model = VITSModel(cfg)
# Constructing VITSModel must NOT eagerly import kbertvits.align!
assert "kbertvits.align" not in sys.modules, "VITSModel.__init__ eagerly imported kbertvits.align"

wav = torch.randn(1, 1, 12 * cfg.mel.hop_length)
spec = SpecExtractor(cfg.mel)(wav)
phone = torch.randint(0, 32, (1, 4))
phone_lengths = torch.tensor([4])
spec_lengths = torch.tensor([12])
bert = torch.randn(1, 4, cfg.text_encoder.bert_channels)
speaker_id = torch.tensor([0])

audio, *_ = model(phone, phone_lengths, bert, spec, spec_lengths, speaker_id)
disc = Discriminator(periods=(2,), fft_sizes=(512,))
_ = disc(audio, audio)
_ = MultiScaleMelSpectrogramLoss(sample_rate=24000)(audio, audio)

# Calling forward() lazily loads kbertvits.align, while forbidden libs remain absent.
assert "kbertvits.align" in sys.modules
forbidden = ("monotonic_align", "torchaudio", "av", "torchcodec")
loaded = [
    name
    for name in sys.modules
    if any(name == pkg or name.startswith(pkg + ".") for pkg in forbidden)
]
assert not loaded, f"Forbidden modules loaded during training: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_clean_phase_invariant_losses_magnitude_mrd_hinge_and_ola() -> None:
    """Verify speech24k Mel, log1p magnitude MRD, Hinge GAN, and Vocos STFT-OLA loss."""
    from kbertvits.model.loss import (
        discriminator_hinge_loss,
        generator_hinge_loss,
        make_mel_loss,
        stft_ola_consistency_loss,
    )
    from kbertvits.model.vocos import VocosDecoder, VocosDecoderConfig

    torch.manual_seed(7)
    mel_s24 = make_mel_loss(sample_rate=24000, preset="speech24k")
    assert len(mel_s24.mel_transforms) == 3
    for m in mel_s24.mel_transforms:
        assert int((m.mel_basis.sum(dim=-1) == 0).sum().item()) == 0

    mel_v100 = make_mel_loss(sample_rate=24000, preset="vocos100")
    assert len(mel_v100.mel_transforms) == 1

    disc = Discriminator(periods=(2, 3, 5), fft_sizes=(512, 1024), mrd_mode="magnitude").train()
    assert disc.num_mpd == 3 and disc.num_mrd == 2
    weights = [1.0] * disc.num_mpd + [0.1] * disc.num_mrd

    y_real = torch.randn(2, 1, 16 * 256) * 0.2
    vocos = VocosDecoder(
        VocosDecoderConfig(latent_dim=16, dim=32, intermediate_dim=96, num_layers=1)
    ).train()
    vocos.head._track_stft = True
    z = torch.randn(2, 16, 16, requires_grad=True)
    y_hat = vocos(z)
    spec_ri = vocos.head.pop_last_stft_ri()
    assert spec_ri is not None and vocos.head.pop_last_stft_ri() is None

    y_dr, y_dg, fmap_r, fmap_g = disc(y_real, y_hat)
    loss_d, _, _ = discriminator_hinge_loss(y_dr, y_dg, weights=weights)
    loss_g, _ = generator_hinge_loss(y_dg, weights=weights)
    loss_fm = feature_loss(fmap_r, fmap_g, weights=weights, normalize_per_disc=True)
    loss_mel = mel_s24(y_real, y_hat)
    loss_ola = stft_ola_consistency_loss(y_hat, spec_ri, n_fft=1024, hop_length=256)

    for val in (loss_d, loss_g, loss_fm, loss_mel, loss_ola):
        assert torch.isfinite(val) and val.item() >= 0.0

    (loss_g + loss_fm + loss_mel + loss_ola).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert float(z.grad.abs().max().item()) > 0.0
