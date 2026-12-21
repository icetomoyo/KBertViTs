# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#   VITS (MIT License) — Copyright (c) 2021 Jaehyeon Kim
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Training losses for VITS acoustic model and GAN discriminators."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .spectral import LogMelSpectrogram, MelConfig


def make_mel_loss(
    sample_rate: int = 24000,
    preset: str = "legacy",
) -> MultiScaleMelSpectrogramLoss:
    """Construct a MultiScaleMelSpectrogramLoss from a named preset.

    Presets:
        - ``legacy``: Original 7-scale DAC windows ``(32..2048)`` (backward-compatible).
        - ``speech24k``: Phase-invariant 3-scale speech windows ``(512, 1024, 2048)``
          with ``n_mels=(40, 80, 128)``, ``f_min=0``, eliminating sub-pitch-period
          glottal-pulse smearing on magnitude-input VITS.
        - ``vocos100``: Official Vocos single-scale ``n_fft=1024, n_mels=100, f_min=0``.
    """
    if preset == "legacy":
        return MultiScaleMelSpectrogramLoss(sample_rate=sample_rate)
    if preset == "speech24k":
        return MultiScaleMelSpectrogramLoss(
            sample_rate=sample_rate,
            n_mels=(40, 80, 128),
            window_lengths=(512, 1024, 2048),
            f_min=0.0,
            f_max=sample_rate / 2.0,
        )
    if preset == "vocos100":
        return MultiScaleMelSpectrogramLoss(
            sample_rate=sample_rate,
            n_mels=(100,),
            window_lengths=(1024,),
            f_min=0.0,
            f_max=sample_rate / 2.0,
        )
    raise ValueError(
        f"Unsupported mel_loss_preset: {preset!r} (expected 'legacy', 'speech24k', or 'vocos100')"
    )


class MultiScaleMelSpectrogramLoss(nn.Module):
    """Multi-resolution L1 Log-Mel spectrogram loss parameterized by ``sample_rate``."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_mels: Sequence[int] = (5, 10, 20, 40, 80, 160, 320),
        window_lengths: Sequence[int] = (32, 64, 128, 256, 512, 1024, 2048),
        f_min: float = 40.0,
        f_max: float | None = None,
    ) -> None:
        super().__init__()
        if len(n_mels) != len(window_lengths):
            raise ValueError(
                f"n_mels ({len(n_mels)}) and window_lengths ({len(window_lengths)}) "
                "must have the same length"
            )
        if len(n_mels) == 0:
            raise ValueError("At least one Mel scale must be specified")

        self.sample_rate = sample_rate
        self.f_min = f_min
        self.f_max = sample_rate / 2.0 if f_max is None else float(f_max)

        transforms = [
            LogMelSpectrogram(
                MelConfig(
                    sample_rate=sample_rate,
                    n_mels=n_mel,
                    n_fft=win_length,
                    win_length=win_length,
                    hop_length=win_length // 4,
                    f_min=f_min,
                    f_max=self.f_max,
                )
            )
            for n_mel, win_length in zip(n_mels, window_lengths)
        ]
        self.mel_transforms = nn.ModuleList(transforms)
        self.loss_fn = nn.L1Loss()

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        losses = [
            self.loss_fn(mel_transform(x), mel_transform(y))
            for mel_transform in self.mel_transforms
        ]
        return torch.stack(losses).sum()


def feature_loss(
    fmap_r: Sequence[Sequence[Tensor]],
    fmap_g: Sequence[Sequence[Tensor]],
    *,
    weights: Sequence[float] | None = None,
    normalize_per_disc: bool = False,
) -> Tensor:
    """Feature-matching L1 loss across discriminator intermediate activations.

    When ``weights`` is ``None`` and ``normalize_per_disc`` is ``False``, this
    reproduces the legacy unnormalized sum across all sub-discriminators * 2.0.
    When ``normalize_per_disc=True``, each sub-discriminator's feature maps are
    mean-averaged and scaled by 5.0 (standard 5-layer MPD depth) before applying
    its per-discriminator weight so multi-band MRD does not swamp MPD.
    """
    if weights is not None and len(weights) != len(fmap_r):
        raise ValueError(f"weights length ({len(weights)}) != num discriminators ({len(fmap_r)})")

    if not normalize_per_disc and weights is None:
        terms = [
            (real_map.detach() - generated_map).abs().mean()
            for real_maps, generated_maps in zip(fmap_r, fmap_g)
            for real_map, generated_map in zip(real_maps, generated_maps)
        ]
        if not terms:
            raise ValueError("Feature map sequences must not be empty")
        return torch.stack(terms).sum() * 2.0

    disc_weights = [1.0] * len(fmap_r) if weights is None else [float(w) for w in weights]
    disc_terms: list[Tensor] = []
    for weight, real_maps, generated_maps in zip(disc_weights, fmap_r, fmap_g):
        layer_terms = [
            (real_map.detach() - generated_map).abs().mean()
            for real_map, generated_map in zip(real_maps, generated_maps)
        ]
        if not layer_terms:
            continue
        stacked = torch.stack(layer_terms)
        disc_val = stacked.mean() * 5.0 if normalize_per_disc else stacked.sum()
        disc_terms.append(disc_val * weight)
    if not disc_terms:
        raise ValueError("Feature map sequences must not be empty")
    return torch.stack(disc_terms).sum() * 2.0


def discriminator_loss(
    disc_real_outputs: Sequence[Tensor],
    disc_generated_outputs: Sequence[Tensor],
    *,
    weights: Sequence[float] | None = None,
) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """Least-squares GAN discriminator loss over multi-scale outputs."""
    if weights is not None and len(weights) != len(disc_real_outputs):
        raise ValueError(
            f"weights length ({len(weights)}) != num discriminators ({len(disc_real_outputs)})"
        )
    disc_weights = (
        [1.0] * len(disc_real_outputs) if weights is None else [float(w) for w in weights]
    )
    total_terms: list[Tensor] = []
    r_losses: list[Tensor] = []
    g_losses: list[Tensor] = []
    for weight, real_output, generated_output in zip(
        disc_weights, disc_real_outputs, disc_generated_outputs
    ):
        r_loss = (1.0 - real_output).square().mean()
        g_loss = generated_output.square().mean()
        total_terms.append((r_loss + g_loss) * weight)
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())
    if not total_terms:
        raise ValueError("Discriminator output sequences must not be empty")
    return torch.stack(total_terms).sum(), r_losses, g_losses


def generator_loss(
    disc_outputs: Sequence[Tensor],
    *,
    weights: Sequence[float] | None = None,
) -> tuple[Tensor, list[Tensor]]:
    """Least-squares GAN generator adversarial loss."""
    if weights is not None and len(weights) != len(disc_outputs):
        raise ValueError(
            f"weights length ({len(weights)}) != num discriminators ({len(disc_outputs)})"
        )
    disc_weights = [1.0] * len(disc_outputs) if weights is None else [float(w) for w in weights]
    gen_losses: list[Tensor] = []
    for weight, generated_output in zip(disc_weights, disc_outputs):
        gen_losses.append((1.0 - generated_output).square().mean() * weight)
    if not gen_losses:
        raise ValueError("Discriminator output sequence must not be empty")
    return torch.stack(gen_losses).sum(), gen_losses


def discriminator_hinge_loss(
    disc_real_outputs: Sequence[Tensor],
    disc_generated_outputs: Sequence[Tensor],
    *,
    weights: Sequence[float] | None = None,
) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """Hinge GAN discriminator loss (official Vocos / BigVGAN / DAC recipe)."""
    if weights is not None and len(weights) != len(disc_real_outputs):
        raise ValueError(
            f"weights length ({len(weights)}) != num discriminators ({len(disc_real_outputs)})"
        )
    disc_weights = (
        [1.0] * len(disc_real_outputs) if weights is None else [float(w) for w in weights]
    )
    total_terms: list[Tensor] = []
    r_losses: list[Tensor] = []
    g_losses: list[Tensor] = []
    for weight, real_output, generated_output in zip(
        disc_weights, disc_real_outputs, disc_generated_outputs
    ):
        r_loss = torch.clamp(1.0 - real_output, min=0.0).mean()
        g_loss = torch.clamp(1.0 + generated_output, min=0.0).mean()
        total_terms.append((r_loss + g_loss) * weight)
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())
    if not total_terms:
        raise ValueError("Discriminator output sequences must not be empty")
    return torch.stack(total_terms).sum(), r_losses, g_losses


def generator_hinge_loss(
    disc_outputs: Sequence[Tensor],
    *,
    weights: Sequence[float] | None = None,
) -> tuple[Tensor, list[Tensor]]:
    """Hinge GAN generator adversarial loss (``mean(clamp(1 - D(G), min=0))``)."""
    if weights is not None and len(weights) != len(disc_outputs):
        raise ValueError(
            f"weights length ({len(weights)}) != num discriminators ({len(disc_outputs)})"
        )
    disc_weights = [1.0] * len(disc_outputs) if weights is None else [float(w) for w in weights]
    gen_losses: list[Tensor] = []
    for weight, generated_output in zip(disc_weights, disc_outputs):
        gen_losses.append(torch.clamp(1.0 - generated_output, min=0.0).mean() * weight)
    if not gen_losses:
        raise ValueError("Discriminator output sequence must not be empty")
    return torch.stack(gen_losses).sum(), gen_losses


def stft_ola_consistency_loss(
    audio_hat: Tensor,
    spec_ri: Tensor,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    eps: float = 0.05,
    margin_frames: int = 2,
) -> Tensor:
    """Self-supervised scale-invariant STFT overlap-add phase consistency loss.

    Measures ``|STFT(iSTFT(Z_pred)) - Z_pred| / (|Z_pred|.detach() + eps)`` on
    interior frames so adjacent overlapping Hann windows in ``ExactISTFTHead``
    must predict mutually coherent instantaneous frequency and phase across all
    bands ``0..Nyquist`` without fighting unobservable ground-truth phase.
    """
    n_freqs = n_fft // 2 + 1
    pad = (n_fft - hop_length) // 2
    y = audio_hat.squeeze(1).float() if audio_hat.ndim == 3 else audio_hat.float()
    window = torch.hann_window(n_fft, periodic=True, device=y.device, dtype=torch.float32)
    with torch.amp.autocast(device_type=y.device.type, enabled=False):
        y_pad = F.pad(y, (pad, pad), mode="reflect")
        z_re = torch.stft(
            y_pad,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        re_pred, im_pred = torch.split(spec_ri.float(), n_freqs, dim=1)
        t_frames = min(z_re.shape[-1], re_pred.shape[-1])
        re_an = z_re.real[:, :, :t_frames]
        im_an = z_re.imag[:, :, :t_frames]
        re_pr = re_pred[:, :, :t_frames]
        im_pr = im_pred[:, :, :t_frames]
        if t_frames > 2 * margin_frames:
            re_an = re_an[:, :, margin_frames:-margin_frames]
            im_an = im_an[:, :, margin_frames:-margin_frames]
            re_pr = re_pr[:, :, margin_frames:-margin_frames]
            im_pr = im_pr[:, :, margin_frames:-margin_frames]
        err = torch.sqrt((re_an - re_pr).square() + (im_an - im_pr).square() + 1e-8)
        mag_pr = torch.sqrt(re_pr.square() + im_pr.square() + 1e-8).detach()
        return (err / (mag_pr + eps)).mean()


def kl_loss(
    z_p: Tensor,
    logs_q: Tensor,
    m_p: Tensor,
    logs_p: Tensor,
    z_mask: Tensor,
) -> Tensor:
    """Masked diagonal Gaussian KL divergence between posterior and text prior."""
    z_p_f = z_p.float()
    logs_q_f = logs_q.float()
    m_p_f = m_p.float()
    logs_p_f = logs_p.float()
    mask_f = z_mask.float()
    kl = logs_p_f - logs_q_f - 0.5
    kl = kl + 0.5 * (z_p_f - m_p_f).square() * torch.exp(-2.0 * logs_p_f)
    return (kl * mask_f).sum() / mask_f.sum().clamp_min(1.0)
