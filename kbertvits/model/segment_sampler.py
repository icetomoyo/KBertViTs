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

"""Random and indexed temporal segment slicing utilities for VITS training."""

from __future__ import annotations

import torch
from torch import Tensor


def sample_segments(
    z: Tensor, lengths: Tensor, segment_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Randomly sample fixed-length frame segments ``(B, C, segment_size)`` from ``z``.

    Returns:
        Tuple ``(segments, starts, valid_lengths)`` where ``starts`` has shape ``(B,)``.
    """
    max_starts = (lengths - segment_size + 1).clamp_min(1)
    starts = (torch.rand(z.size(0), device=z.device) * max_starts).long()
    indices = starts[:, None] + torch.arange(segment_size, device=z.device, dtype=torch.long)
    valid = indices < lengths[:, None]
    clamped = indices.clamp(min=0, max=z.size(2) - 1)
    segments = z.gather(2, clamped[:, None].expand(-1, z.size(1), -1))
    return segments.masked_fill(~valid[:, None], 0.0), starts, valid.sum(dim=-1)


def slice_segments(x: Tensor, ids_start: Tensor, segment_size: int) -> Tensor:
    """Deterministically slice ``segment_size`` elements starting at ``ids_start`` along axis -1."""
    squeeze_channel = x.ndim == 2
    if squeeze_channel:
        x = x.unsqueeze(1)
    elif x.ndim != 3:
        raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(x.shape)}")

    starts = ids_start.to(device=x.device, dtype=torch.long)
    indices = starts[:, None] + torch.arange(segment_size, device=x.device, dtype=torch.long)
    valid = (indices >= 0) & (indices < x.size(2))
    clamped = indices.clamp(min=0, max=x.size(2) - 1)
    segments = x.gather(2, clamped[:, None].expand(-1, x.size(1), -1))
    segments = segments.masked_fill(~valid[:, None], 0.0)
    return segments.squeeze(1) if squeeze_channel else segments
