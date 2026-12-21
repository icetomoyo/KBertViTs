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

"""Pure-PyTorch Multi-Period + Multi-Resolution waveform discriminator (zero torchaudio)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import Conv2d
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class Discriminator(nn.Module):
    """Combined Multi-Period (MPD) and Multi-Resolution (MRD) discriminator."""

    def __init__(
        self,
        periods: tuple[int, ...] = (2, 3, 5, 7, 11, 17, 23, 37),
        fft_sizes: tuple[int, ...] = (2048, 1024, 512),
        mrd_mode: str = "complex",
    ) -> None:
        super().__init__()
        self.num_mpd = len(periods)
        self.num_mrd = len(fft_sizes)
        self.mrd_mode = mrd_mode
        self.mpd = MultiPeriodDiscriminator(periods=periods)
        self.mrd = MultiResolutionDiscriminator(fft_sizes=fft_sizes, mode=mrd_mode)

    def forward(
        self, y: Tensor, y_hat: Tensor
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        mpd_rs, mpd_gs, mpd_fmap_rs, mpd_fmap_gs = self.mpd(y, y_hat)
        mrd_rs, mrd_gs, mrd_fmap_rs, mrd_fmap_gs = self.mrd(y, y_hat)
        return (
            mpd_rs + mrd_rs,
            mpd_gs + mrd_gs,
            mpd_fmap_rs + mrd_fmap_rs,
            mpd_fmap_gs + mrd_fmap_gs,
        )


class MultiPeriodDiscriminator(nn.Module):
    """Stack of periodic waveform discriminators operating on reshaped 2D grids."""

    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11, 17, 23, 37)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorP(period=p) for p in periods])

    def forward(
        self, y: Tensor, y_hat: Tensor
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        y_d_rs: list[Tensor] = []
        y_d_gs: list[Tensor] = []
        fmap_rs: list[list[Tensor]] = []
        fmap_gs: list[list[Tensor]] = []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorP(nn.Module):
    """Single-period 2D convolutional waveform discriminator."""

    def __init__(
        self,
        period: int,
        in_channels: int = 1,
        kernel_size: int = 5,
        stride: int = 3,
        lrelu_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.period = period
        self.lrelu_slope = lrelu_slope
        pad = kernel_size // 2
        self.convs = nn.ModuleList(
            [
                weight_norm(Conv2d(in_channels, 32, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(Conv2d(1024, 1024, (kernel_size, 1), (1, 1), padding=(pad, 0))),
            ]
        )
        self.conv_post = weight_norm(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        fmap: list[Tensor] = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            pad_mode = "reflect" if n_pad < t else "constant"
            x = F.pad(x, (0, n_pad), mode=pad_mode)
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for i, layer in enumerate(self.convs):
            x = F.leaky_relu(layer(x), self.lrelu_slope)
            if i > 0:
                fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiResolutionDiscriminator(nn.Module):
    """Stack of multi-resolution sub-band STFT discriminators."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (2048, 1024, 512),
        mode: str = "complex",
    ) -> None:
        super().__init__()
        bands: tuple[tuple[float, float], ...] | None = (
            ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
            if mode == "magnitude"
            else None
        )
        self.discriminators = nn.ModuleList(
            [
                DiscriminatorR(
                    window_length=w,
                    mode=mode,
                    **({"bands": bands} if bands is not None else {}),
                )
                for w in fft_sizes
            ]
        )

    def forward(
        self, y: Tensor, y_hat: Tensor
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        y_d_rs: list[Tensor] = []
        y_d_gs: list[Tensor] = []
        fmap_rs: list[list[Tensor]] = []
        fmap_gs: list[list[Tensor]] = []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorR(nn.Module):
    """Sub-band STFT discriminator implemented purely with ``torch.stft``.

    Supports ``mode="complex"`` (legacy 2-channel raw ``[Re, Im]``) and
    ``mode="magnitude"`` (phase-invariant 1-channel ``log1p(10 * |STFT|)``
    for magnitude-input VITS/Vocos models).
    """

    def __init__(
        self,
        window_length: int,
        channels: int = 32,
        hop_factor: float = 0.25,
        bands: tuple[tuple[float, float], ...] = (
            (0.0, 0.2),
            (0.2, 0.4),
            (0.4, 0.6),
            (0.6, 0.8),
            (0.8, 1.0),
        ),
        mode: str = "complex",
    ) -> None:
        super().__init__()
        if mode not in ("complex", "magnitude"):
            raise ValueError(f"Unsupported MRD mode: {mode!r} (expected 'complex' or 'magnitude')")
        self.mode = mode
        self.window_length = window_length
        self.hop_factor = hop_factor
        self.hop_length = max(1, int(window_length * hop_factor))
        self.register_buffer("window", torch.hann_window(window_length), persistent=False)

        n_freqs = window_length // 2 + 1
        self.bands = [(int(b[0] * n_freqs), int(b[1] * n_freqs)) for b in bands]
        in_channels = 1 if mode == "magnitude" else 2

        def _make_band_stack() -> nn.ModuleList:
            return nn.ModuleList(
                [
                    weight_norm(Conv2d(in_channels, channels, (3, 9), (1, 1), padding=(1, 4))),
                    weight_norm(Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
                    weight_norm(Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
                    weight_norm(Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
                    weight_norm(Conv2d(channels, channels, (3, 3), (1, 1), padding=(1, 1))),
                ]
            )

        self.band_convs = nn.ModuleList([_make_band_stack() for _ in range(len(self.bands))])
        self.conv_post = weight_norm(Conv2d(channels, 1, (3, 3), (1, 1), padding=(1, 1)))

    def spectrogram(self, x: Tensor) -> list[Tensor]:
        if x.ndim == 3:
            x = x.squeeze(1)
        compute_dtype = (
            x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        )
        x_f = x.to(dtype=compute_dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            stft = torch.stft(
                x_f,
                n_fft=self.window_length,
                hop_length=self.hop_length,
                win_length=self.window_length,
                window=self.window.to(device=x.device, dtype=compute_dtype),
                center=True,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            if self.mode == "magnitude":
                mag = torch.sqrt(stft.real.square() + stft.imag.square() + 1e-7)
                # Log-compress magnitude so upper bands and quiet syllable tails stay balanced.
                spec = torch.log1p(mag * 10.0).unsqueeze(-1).to(dtype=x.dtype)
            else:
                spec = torch.view_as_real(stft).to(dtype=x.dtype)
        # (B, n_freqs, T_frames, C) -> (B, C, T_frames, n_freqs)
        spec = spec.permute(0, 3, 2, 1)
        return [spec[..., start:end] for start, end in self.bands]

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        x_bands = self.spectrogram(x)
        fmap: list[Tensor] = []
        band_outputs: list[Tensor] = []
        for band, stack in zip(x_bands, self.band_convs):
            for i, layer in enumerate(stack):
                band = F.leaky_relu(layer(band), 0.1)
                if i > 0:
                    fmap.append(band)
            band_outputs.append(band)
        merged = torch.cat(band_outputs, dim=-1)
        out = self.conv_post(merged)
        fmap.append(out)
        return out, fmap
