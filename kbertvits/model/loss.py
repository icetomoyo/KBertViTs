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

from .spectral import LogMelSpectrogram, MelConfig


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
    fmap_r: Sequence[Sequence[Tensor]], fmap_g: Sequence[Sequence[Tensor]]
) -> Tensor:
    """Feature-matching L1 loss across discriminator intermediate activations."""
    terms = [
        (real_map.detach() - generated_map).abs().mean()
        for real_maps, generated_maps in zip(fmap_r, fmap_g)
        for real_map, generated_map in zip(real_maps, generated_maps)
    ]
    if not terms:
        raise ValueError("Feature map sequences must not be empty")
    return torch.stack(terms).sum() * 2.0


def discriminator_loss(
    disc_real_outputs: Sequence[Tensor], disc_generated_outputs: Sequence[Tensor]
) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """Least-squares GAN discriminator loss over multi-scale outputs."""
    total_terms: list[Tensor] = []
    r_losses: list[Tensor] = []
    g_losses: list[Tensor] = []
    for real_output, generated_output in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = (1.0 - real_output).square().mean()
        g_loss = generated_output.square().mean()
        total_terms.append(r_loss + g_loss)
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())
    if not total_terms:
        raise ValueError("Discriminator output sequences must not be empty")
    return torch.stack(total_terms).sum(), r_losses, g_losses


def generator_loss(disc_outputs: Sequence[Tensor]) -> tuple[Tensor, list[Tensor]]:
    """Least-squares GAN generator adversarial loss."""
    gen_losses: list[Tensor] = []
    for generated_output in disc_outputs:
        gen_losses.append((1.0 - generated_output).square().mean())
    if not gen_losses:
        raise ValueError("Discriminator output sequence must not be empty")
    return torch.stack(gen_losses).sum(), gen_losses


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
