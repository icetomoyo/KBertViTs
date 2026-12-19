# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-FFmpeg, zero-PyTorch native audio reader shared by train and distill pipelines."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional when only stdlib wave is used
    sf = None  # type: ignore[assignment]


def read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    """Pure-stdlib PCM WAV reader fallback (8/16/24/32-bit PCM, zero FFmpeg)."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_bytes[:, 0].astype(np.int32)
            | (raw_bytes[:, 1].astype(np.int32) << 8)
            | (raw_bytes[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width {sampwidth} bytes in '{path}'")

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return data, int(sample_rate)


def read_audio_native_mono(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Read audio as 1D float32 mono at its native sample rate using soundfile/wave only."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if sf is not None:
        try:
            audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        except (sf.SoundFileError, RuntimeError, OSError):
            audio, sample_rate = read_wav_stdlib(path)
    else:
        audio, sample_rate = read_wav_stdlib(path)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array from '{path}', got shape {arr.shape}")

    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError(f"Audio file '{path}' contains NaN or Inf samples")

    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)
