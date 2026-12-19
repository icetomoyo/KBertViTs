# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Spectral configuration and interface adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pure-PyTorch linear and Slaney Log-Mel spectrogram transforms (zero torchaudio)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP  # 15.0
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


@dataclass
class MelConfig:
    """STFT and Mel filterbank configuration (defaulting to ``tiny-24k``)."""

    sample_rate: int = 24000
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    f_min: float = 40.0
    f_max: float | None = None
    pad: int = 0
    n_mels: int = 128
    center: bool = False
    pad_mode: str = "reflect"
    mel_scale: str = "slaney"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.n_fft <= 0 or self.win_length <= 0 or self.hop_length <= 0:
            raise ValueError(
                f"n_fft ({self.n_fft}), win_length ({self.win_length}), and "
                f"hop_length ({self.hop_length}) must be positive"
            )
        if self.win_length > self.n_fft:
            raise ValueError(
                f"win_length ({self.win_length}) must be <= n_fft ({self.n_fft})"
            )
        if self.n_mels <= 0:
            raise ValueError(f"n_mels must be positive, got {self.n_mels}")
        if self.f_max is None:
            self.f_max = self.sample_rate / 2.0
        if self.f_min < 0.0 or self.f_min >= self.f_max or self.f_max > self.sample_rate / 2.0:
            raise ValueError(
                f"Require 0 <= f_min ({self.f_min}) < f_max ({self.f_max}) "
                f"<= sample_rate / 2 ({self.sample_rate / 2.0})"
            )
        if self.pad == 0 and not self.center:
            self.pad = (self.n_fft - self.hop_length) // 2


def compress_spectrogram(x: Tensor, min_val: float = 1e-5) -> Tensor:
    """Dynamic range compression via natural logarithm with lower clamping."""
    return torch.log(torch.clamp(x, min=min_val))


def _hz_to_mel_slaney(freq: float) -> float:
    if freq < _SLANEY_MIN_LOG_HZ:
        return freq / _SLANEY_F_SP
    return _SLANEY_MIN_LOG_MEL + math.log(freq / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP


def _mel_to_hz_slaney(mels: Tensor) -> Tensor:
    linear = mels * _SLANEY_F_SP
    log_part = _SLANEY_MIN_LOG_HZ * torch.exp(_SLANEY_LOGSTEP * (mels - _SLANEY_MIN_LOG_MEL))
    return torch.where(mels < _SLANEY_MIN_LOG_MEL, linear, log_part)


def _hz_to_mel_htk(freq: float) -> float:
    return 2595.0 * math.log10(1.0 + freq / 700.0)


def _mel_to_hz_htk(mels: Tensor) -> Tensor:
    return 700.0 * (torch.pow(10.0, mels / 2595.0) - 1.0)


def build_mel_filterbank(
    *,
    n_freqs: int,
    n_mels: int,
    sample_rate: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    mel_scale: str = "slaney",
    norm: str | None = "slaney",
) -> Tensor:
    """Construct a pure-PyTorch triangular Mel filterbank of shape ``(n_mels, n_freqs)``."""
    nyquist = sample_rate / 2.0
    upper = nyquist if f_max is None else float(f_max)

    if mel_scale == "slaney":
        m_min = _hz_to_mel_slaney(float(f_min))
        m_max = _hz_to_mel_slaney(upper)
        m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
        f_pts = _mel_to_hz_slaney(m_pts)
    elif mel_scale == "htk":
        m_min = _hz_to_mel_htk(float(f_min))
        m_max = _hz_to_mel_htk(upper)
        m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
        f_pts = _mel_to_hz_htk(m_pts)
    else:
        raise ValueError(f"Unsupported mel_scale: {mel_scale!r} (expected 'slaney' or 'htk')")

    all_freqs = torch.linspace(0.0, nyquist, n_freqs, dtype=torch.float64)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # (n_freqs, n_mels + 2)

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp_min(1e-12)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp_min(1e-12)
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)  # (n_freqs, n_mels)

    if norm == "slaney":
        enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp_min(1e-12)
        fb = fb * enorm.unsqueeze(0)
    elif norm is not None:
        raise ValueError(f"Unsupported Mel filterbank norm: {norm!r}")

    return fb.transpose(0, 1).to(dtype=torch.float32)  # (n_mels, n_freqs)


class LinearSpectrogram(nn.Module):
    """Pure-PyTorch STFT magnitude spectrogram transform."""

    def __init__(
        self,
        n_fft: int,
        win_length: int,
        hop_length: int,
        pad: int,
        center: bool = False,
        pad_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.pad = pad
        self.center = center
        self.pad_mode = pad_mode
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(self, waveform: Tensor) -> Tensor:
        """Compute magnitude spectrogram of shape ``(B, n_fft // 2 + 1, T_frames)``."""
        if waveform.ndim == 3:
            if waveform.size(1) != 1:
                raise ValueError(
                    f"Expected mono 3D waveform (B, 1, T), got shape {tuple(waveform.shape)}"
                )
            waveform = waveform.squeeze(1)
        elif waveform.ndim != 2:
            raise ValueError(
                f"Expected waveform of shape (B, T) or (B, 1, T), got shape {tuple(waveform.shape)}"
            )

        compute_dtype = waveform.dtype if waveform.dtype in (torch.float32, torch.float64) else torch.float32
        x = waveform.to(dtype=compute_dtype)
        if self.pad > 0:
            x = F.pad(x.unsqueeze(1), (self.pad, self.pad), mode=self.pad_mode).squeeze(1)

        with torch.autocast(device_type=x.device.type, enabled=False):
            stft = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(device=x.device, dtype=compute_dtype),
                center=self.center,
                pad_mode=self.pad_mode,
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            real_imag = torch.view_as_real(stft)
            mag = torch.sqrt(real_imag.pow(2).sum(dim=-1) + 1e-6)
        return mag


class SpecExtractor(nn.Module):
    """Log-magnitude linear spectrogram extractor for posterior/speaker encoders."""

    def __init__(self, mel_config: MelConfig | None = None) -> None:
        super().__init__()
        cfg = mel_config if mel_config is not None else MelConfig()
        self.mel_config = cfg
        self.transform = LinearSpectrogram(
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            pad=cfg.pad,
            center=cfg.center,
            pad_mode=cfg.pad_mode,
        )

    def forward(self, waveform: Tensor) -> Tensor:
        return compress_spectrogram(self.transform(waveform))


class LogMelSpectrogram(nn.Module):
    """Pure-PyTorch Log-Mel spectrogram using an internal Slaney filterbank."""

    def __init__(self, mel_config: MelConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if mel_config is None:
            cfg = MelConfig(**kwargs)
        elif kwargs:
            cfg = replace(mel_config, **kwargs)
        else:
            cfg = mel_config

        self.mel_config = cfg
        self.sample_rate = cfg.sample_rate
        self.n_fft = cfg.n_fft
        self.win_length = cfg.win_length
        self.hop_length = cfg.hop_length
        self.f_min = cfg.f_min
        self.f_max = cfg.f_max
        self.pad = cfg.pad
        self.n_mels = cfg.n_mels
        self.center = cfg.center
        self.pad_mode = cfg.pad_mode
        self.mel_scale = cfg.mel_scale

        self.spectrogram = LinearSpectrogram(
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            pad=cfg.pad,
            center=cfg.center,
            pad_mode=cfg.pad_mode,
        )
        fb = build_mel_filterbank(
            n_freqs=cfg.n_fft // 2 + 1,
            n_mels=cfg.n_mels,
            sample_rate=cfg.sample_rate,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            mel_scale=cfg.mel_scale,
            norm="slaney" if cfg.mel_scale == "slaney" else None,
        )
        self.register_buffer("mel_basis", fb, persistent=False)

    @staticmethod
    def compress(x: Tensor) -> Tensor:
        return compress_spectrogram(x)

    @staticmethod
    def decompress(x: Tensor) -> Tensor:
        return torch.exp(x)

    def forward(self, waveform: Tensor) -> Tensor:
        linear_spec = self.spectrogram(waveform)
        mel = torch.matmul(self.mel_basis.to(dtype=linear_spec.dtype), linear_spec)
        return self.compress(mel)
