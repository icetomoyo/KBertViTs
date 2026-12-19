# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Inference-safe duration-to-alignment expansion helpers (zero MAS dependency)."""

from __future__ import annotations

import torch
from torch import Tensor

from .masking import sequence_mask


def durations_from_alignment(alignment: Tensor) -> Tensor:
    """Sum a binary alignment ``(B, 1, T_y, T_x)`` over frame axis to ``(B, 1, T_x)``."""
    return alignment.sum(dim=2)


def alignment_from_durations(durations: Tensor, text_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Expand per-phoneme frame durations ``(B, 1, T_x)`` into ``(alignment, frame_mask)``.

    Uses pure tensor operations compatible with dynamic-axis ONNX export.

    Returns:
        Tuple ``(alignment, frame_mask)`` with shapes ``(B, 1, T_mel, T_x)`` and
        ``(B, 1, T_mel)``.
    """
    durations = durations * text_mask
    frame_lengths = durations.sum(dim=(1, 2)).clamp_min(1).long()
    max_frames = frame_lengths.max()
    frame_mask = (
        sequence_mask(frame_lengths, max_frames).unsqueeze(1).to(dtype=text_mask.dtype)
    )
    ends = durations.cumsum(dim=-1).unsqueeze(2)
    frames = torch.arange(max_frames, device=durations.device).view(1, 1, -1, 1)
    alignment = (frames < ends) & (frames >= ends - durations.unsqueeze(2))
    alignment = (
        alignment.to(dtype=text_mask.dtype)
        * frame_mask.unsqueeze(-1)
        * text_mask.unsqueeze(2)
    )
    return alignment, frame_mask


def expand_prior(alignment: Tensor, stats: Tensor) -> Tensor:
    """Project phoneme-level prior statistics ``(B, C, T_x)`` onto frames ``(B, C, T_mel)``."""
    return torch.matmul(stats, alignment[:, 0, :, :].transpose(1, 2))
