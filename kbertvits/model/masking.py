# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Sequence masking helpers shared across acoustic model components."""

from __future__ import annotations

import torch
from torch import Tensor


def sequence_mask(lengths: Tensor, max_length: int | Tensor) -> Tensor:
    """Create a boolean valid-position mask of shape ``(B, max_length)``."""
    return torch.arange(max_length, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def normalize_sequence_mask(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """Normalize an optional mask into a ``(B, T)`` boolean tensor matching ``x``."""
    if mask is None:
        return torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    return mask.to(dtype=torch.bool)
