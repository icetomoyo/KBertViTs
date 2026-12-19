# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Clean-room Monotonic Alignment Search (MAS) dynamic programming engine.

Implemented from scratch directly from the standard MAS recurrence:
    V(t, j) = Q(t, j) + max(V(t - 1, j), V(t - 1, j - 1))
with boundary conditions j(0) = 0 and j(T_y - 1) = T_x - 1, where each frame
t in [0, T_y - 1] maps monotonically to a phoneme j(t) in [0, T_x - 1] with
step j(t) - j(t - 1) in {0, 1}.

Training-only module; never imported by inference paths.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import Tensor

BackendName = Literal["auto", "numpy", "numba"]

try:
    from numba import njit, prange

    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - covered when numba is absent
    njit = None
    prange = None
    _NUMBA_AVAILABLE = False


def numba_available() -> bool:
    """Return True if the optional Numba JIT backend is importable."""
    return _NUMBA_AVAILABLE


def _solve_single_numpy(
    scores: np.ndarray,
    t_y: int,
    t_x: int,
    out_path: np.ndarray,
) -> None:
    """Solve MAS for a single (t_y, t_x) score matrix using pure NumPy."""
    if t_y == 0 or t_x == 0:
        return

    prev_v = np.empty(t_x, dtype=np.float64)
    curr_v = np.empty(t_x, dtype=np.float64)
    backptr = np.zeros((t_y, t_x), dtype=np.uint8)

    prev_v[0] = scores[0, 0]

    for t in range(1, t_y):
        j_start = max(0, t + t_x - t_y)
        j_end = min(t, t_x - 1)

        if j_start == 0:
            curr_v[0] = scores[t, 0] + prev_v[0]
            backptr[t, 0] = 0

        lo = max(1, j_start)
        hi = min(t - 1, j_end)
        if lo <= hi:
            stay = prev_v[lo : hi + 1]
            advance = prev_v[lo - 1 : hi]
            take_advance = advance > stay
            curr_v[lo : hi + 1] = scores[t, lo : hi + 1] + np.where(take_advance, advance, stay)
            backptr[t, lo : hi + 1] = take_advance

        if j_end == t:
            curr_v[t] = scores[t, t] + prev_v[t - 1]
            backptr[t, t] = 1

        prev_v, curr_v = curr_v, prev_v

    j = t_x - 1
    for t in range(t_y - 1, -1, -1):
        out_path[t, j] = 1
        if t > 0:
            j -= int(backptr[t, j])


def _maximum_path_numpy(
    scores: np.ndarray,
    t_y_lengths: np.ndarray,
    t_x_lengths: np.ndarray,
) -> np.ndarray:
    """Batch MAS solver using pure NumPy."""
    batch_size, max_y, max_x = scores.shape
    paths = np.zeros((batch_size, max_y, max_x), dtype=np.uint8)
    for b in range(batch_size):
        _solve_single_numpy(scores[b], int(t_y_lengths[b]), int(t_x_lengths[b]), paths[b])
    return paths


if _NUMBA_AVAILABLE:

    @njit(parallel=True, cache=False)
    def _maximum_path_numba(
        scores: np.ndarray,
        t_y_lengths: np.ndarray,
        t_x_lengths: np.ndarray,
    ) -> np.ndarray:
        """Parallel batch MAS solver using Numba JIT (matches NumPy bit-for-bit)."""
        batch_size, max_y, max_x = scores.shape
        paths = np.zeros((batch_size, max_y, max_x), dtype=np.uint8)

        for b in prange(batch_size):
            t_y = t_y_lengths[b]
            t_x = t_x_lengths[b]
            if t_y == 0 or t_x == 0:
                continue

            prev_v = np.empty(t_x, dtype=np.float64)
            curr_v = np.empty(t_x, dtype=np.float64)
            backptr = np.zeros((t_y, t_x), dtype=np.uint8)

            prev_v[0] = scores[b, 0, 0]

            for t in range(1, t_y):
                j_start = max(0, t + t_x - t_y)
                j_end = min(t, t_x - 1)

                if j_start == 0:
                    curr_v[0] = scores[b, t, 0] + prev_v[0]
                    backptr[t, 0] = 0

                lo = max(1, j_start)
                hi = min(t - 1, j_end)
                for j in range(lo, hi + 1):
                    stay = prev_v[j]
                    advance = prev_v[j - 1]
                    if advance > stay:
                        curr_v[j] = scores[b, t, j] + advance
                        backptr[t, j] = 1
                    else:
                        curr_v[j] = scores[b, t, j] + stay
                        backptr[t, j] = 0

                if j_end == t:
                    curr_v[t] = scores[b, t, t] + prev_v[t - 1]
                    backptr[t, t] = 1

                prev_v, curr_v = curr_v, prev_v

            j = t_x - 1
            for t in range(t_y - 1, -1, -1):
                paths[b, t, j] = 1
                if t > 0:
                    j -= backptr[t, j]

        return paths


def _extract_valid_lengths(mask_bool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-sample (T_y, T_x) active lengths from a 3D boolean padding mask."""
    batch_size = mask_bool.shape[0]
    t_y_lengths = np.empty(batch_size, dtype=np.int64)
    t_x_lengths = np.empty(batch_size, dtype=np.int64)

    for b in range(batch_size):
        t_y = int(mask_bool[b, :, 0].sum())
        t_x = int(mask_bool[b, 0, :].sum())
        if t_y > 0 and t_x > 0 and t_y < t_x:
            raise ValueError(
                f"Invalid alignment dimensions at batch index {b}: "
                f"T_y ({t_y}) < T_x ({t_x}); a surjective monotonic path requires T_y >= T_x."
            )
        t_y_lengths[b] = t_y
        t_x_lengths[b] = t_x

    return t_y_lengths, t_x_lengths


@torch.no_grad()
def maximum_path(
    log_prob: Tensor,
    mask: Tensor,
    *,
    backend: BackendName = "auto",
) -> Tensor:
    """Compute the optimal binary monotonic alignment path for a batch of score matrices.

    Args:
        log_prob: Score tensor of shape ``(B, T_y, T_x)`` where ``T_y`` is the frame
            axis and ``T_x`` is the phoneme/text token axis.
        mask: Padding mask tensor of shape ``(B, T_y, T_x)`` with non-zero entries
            marking valid ``(frame, phoneme)`` positions.
        backend: Execution backend: ``"auto"`` (uses Numba when available, otherwise
            pure NumPy), ``"numpy"``, or ``"numba"``.

    Returns:
        Binary alignment tensor of shape ``(B, T_y, T_x)`` on the same device and
        dtype as ``log_prob``.
    """
    if log_prob.ndim != 3 or mask.ndim != 3:
        raise ValueError(
            f"log_prob and mask must be 3D tensors (B, T_y, T_x), "
            f"got {log_prob.ndim}D and {mask.ndim}D."
        )
    if log_prob.shape != mask.shape:
        raise ValueError(
            f"log_prob and mask must have identical shapes, "
            f"got {tuple(log_prob.shape)} and {tuple(mask.shape)}."
        )
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'numba'.")

    use_numba = False
    if backend == "numba":
        if not _NUMBA_AVAILABLE:
            raise RuntimeError(
                "Requested backend='numba', but numba is not installed in this environment."
            )
        use_numba = True
    elif backend == "auto":
        use_numba = _NUMBA_AVAILABLE

    device = log_prob.device
    dtype = log_prob.dtype

    scores_np = np.ascontiguousarray(
        log_prob.detach().to(device="cpu", dtype=torch.float64).numpy()
    )
    mask_bool = mask.detach().to(device="cpu").numpy() != 0
    t_y_lengths, t_x_lengths = _extract_valid_lengths(mask_bool)

    if use_numba:
        paths_np = _maximum_path_numba(scores_np, t_y_lengths, t_x_lengths)
    else:
        paths_np = _maximum_path_numpy(scores_np, t_y_lengths, t_x_lengths)

    return torch.from_numpy(paths_np).to(device=device, dtype=dtype)
