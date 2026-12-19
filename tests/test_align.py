# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Seam 2 tests for clean-room Monotonic Alignment Search and training Aligner."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from kbertvits.align import Aligner, AlignerConfig, maximum_path, numba_available


def _bruteforce_best_monotonic_score(score_matrix: np.ndarray) -> float:
    """Exhaustively evaluate every valid monotonic path from (0, 0) to (T_y - 1, T_x - 1).

    A valid path assigns each frame t in [0, T_y - 1] to a phoneme j(t) in [0, T_x - 1]
    with j(0) = 0, j(T_y - 1) = T_x - 1, and j(t) - j(t - 1) in {0, 1}.
    Such paths are in bijection with choosing (T_x - 1) advance positions from {1, ..., T_y - 1}.
    """
    t_y, t_x = score_matrix.shape
    assert t_y >= t_x >= 1
    best_score = -float("inf")
    for advance_steps in itertools.combinations(range(1, t_y), t_x - 1):
        advance_set = set(advance_steps)
        j = 0
        total = float(score_matrix[0, 0])
        for t in range(1, t_y):
            if t in advance_set:
                j += 1
            total += float(score_matrix[t, j])
        best_score = max(best_score, total)
    return best_score


def _assert_valid_monotonic_alignment(path_2d: np.ndarray, t_y: int, t_x: int) -> None:
    """Assert every structural invariant of a binary monotonic alignment matrix."""
    assert np.all((path_2d == 0) | (path_2d == 1)), "Alignment must be strictly binary {0, 1}"

    # Padding region must be strictly zero
    if t_y < path_2d.shape[0]:
        assert np.all(path_2d[t_y:, :] == 0), "Non-zero entries found in padded frame rows"
    if t_x < path_2d.shape[1]:
        assert np.all(path_2d[:, t_x:] == 0), "Non-zero entries found in padded phoneme cols"

    if t_y == 0 or t_x == 0:
        assert np.all(path_2d == 0)
        return

    active = path_2d[:t_y, :t_x]
    # Every frame maps to exactly one phoneme
    assert np.all(active.sum(axis=1) == 1), "Each active frame must map to exactly one phoneme"
    # Every phoneme is covered by at least one frame
    assert np.all(active.sum(axis=0) >= 1), "Every active phoneme must be visited at least once"

    phoneme_idx = active.argmax(axis=1)
    assert int(phoneme_idx[0]) == 0, "Path must start at (0, 0)"
    assert int(phoneme_idx[-1]) == t_x - 1, "Path must end at (T_y - 1, T_x - 1)"
    if t_y > 1:
        steps = np.diff(phoneme_idx)
        assert np.all((steps == 0) | (steps == 1)), (
            f"Path steps must be 0 or 1 (monotonic non-decreasing without skips), got {steps}"
        )


@pytest.mark.parametrize("backend", ["numpy", "numba", "auto"])
@pytest.mark.parametrize(
    ("t_y", "t_x"),
    [(1, 1), (5, 1), (6, 6), (7, 3), (9, 4), (11, 5)],
)
def test_maximum_path_matches_bruteforce_random_matrices(
    backend: str, t_y: int, t_x: int
) -> None:
    if backend == "numba" and not numba_available():
        pytest.skip("numba is not installed")

    rng = np.random.default_rng(seed=1000 + t_y * 31 + t_x)
    distributions = [
        rng.standard_normal((3, t_y, t_x)).astype(np.float32),
        (-50.0 + rng.standard_normal((3, t_y, t_x)) * 10.0).astype(np.float32),
        (-1e6 + rng.standard_normal((3, t_y, t_x)) * 5.0).astype(np.float64),
        rng.integers(-3, 4, size=(3, t_y, t_x)).astype(np.float32),  # many ties
    ]

    for scores_np in distributions:
        log_prob = torch.from_numpy(scores_np)
        mask = torch.ones_like(log_prob, dtype=torch.bool)
        path = maximum_path(log_prob, mask, backend=backend)

        assert path.shape == log_prob.shape
        assert path.dtype == log_prob.dtype
        path_np = path.numpy()

        for b in range(scores_np.shape[0]):
            _assert_valid_monotonic_alignment(path_np[b], t_y, t_x)
            dp_score = float(np.sum(scores_np[b].astype(np.float64) * path_np[b]))
            oracle_score = _bruteforce_best_monotonic_score(scores_np[b].astype(np.float64))
            assert dp_score == pytest.approx(oracle_score, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "numba", "auto"])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_maximum_path_unequal_batch_padding_mask(
    backend: str, mask_dtype: torch.dtype
) -> None:
    if backend == "numba" and not numba_available():
        pytest.skip("numba is not installed")

    rng = np.random.default_rng(seed=42)
    lengths = [(8, 3), (5, 5), (7, 1), (10, 4)]
    batch_size = len(lengths)
    max_y, max_x = 12, 6

    # Fill entire tensor with huge adversarial values so any padding leak immediately fails
    scores = np.full((batch_size, max_y, max_x), 1e5, dtype=np.float32)
    mask_np = np.zeros((batch_size, max_y, max_x), dtype=bool)
    for b, (t_y, t_x) in enumerate(lengths):
        scores[b, :t_y, :t_x] = rng.standard_normal((t_y, t_x)).astype(np.float32) * 5.0 - 12.0
        mask_np[b, :t_y, :t_x] = True

    log_prob = torch.from_numpy(scores)
    mask = torch.from_numpy(mask_np).to(dtype=mask_dtype)
    path = maximum_path(log_prob, mask, backend=backend)

    assert path.shape == log_prob.shape
    path_np = path.numpy()
    for b, (t_y, t_x) in enumerate(lengths):
        _assert_valid_monotonic_alignment(path_np[b], t_y, t_x)
        dp_score = float(np.sum(scores[b, :t_y, :t_x].astype(np.float64) * path_np[b, :t_y, :t_x]))
        oracle_score = _bruteforce_best_monotonic_score(scores[b, :t_y, :t_x].astype(np.float64))
        assert dp_score == pytest.approx(oracle_score, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_maximum_path_handles_empty_masked_batch_item(backend: str) -> None:
    if backend == "numba" and not numba_available():
        pytest.skip("numba is not installed")

    log_prob = torch.randn(2, 6, 3)
    mask = torch.zeros(2, 6, 3, dtype=torch.bool)
    mask[0, :5, :2] = True  # batch 1 stays empty (0, 0)

    path = maximum_path(log_prob, mask, backend=backend)
    path_np = path.numpy()
    _assert_valid_monotonic_alignment(path_np[0], 5, 2)
    _assert_valid_monotonic_alignment(path_np[1], 0, 0)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_maximum_path_boundary_shapes_tx_one_and_diagonal(backend: str) -> None:
    if backend == "numba" and not numba_available():
        pytest.skip("numba is not installed")

    # T_x == 1: every frame must align to phoneme 0
    log_prob_single = torch.randn(2, 9, 1)
    mask_single = torch.ones(2, 9, 1, dtype=torch.bool)
    path_single = maximum_path(log_prob_single, mask_single, backend=backend)
    assert torch.equal(path_single, torch.ones_like(log_prob_single))

    # T_x == T_y: exact identity diagonal
    log_prob_diag = torch.randn(2, 7, 7)
    mask_diag = torch.ones(2, 7, 7, dtype=torch.bool)
    path_diag = maximum_path(log_prob_diag, mask_diag, backend=backend)
    expected_eye = torch.eye(7, dtype=log_prob_diag.dtype).unsqueeze(0).expand(2, -1, -1)
    assert torch.equal(path_diag, expected_eye)


def test_maximum_path_numpy_and_numba_bit_for_bit_identical() -> None:
    if not numba_available():
        pytest.skip("numba is not installed")

    rng = np.random.default_rng(seed=2026)
    batch_size, max_y, max_x = 8, 128, 40
    scores = np.zeros((batch_size, max_y, max_x), dtype=np.float32)
    mask = np.zeros((batch_size, max_y, max_x), dtype=bool)
    lengths = [
        (128, 40),
        (95, 25),
        (40, 40),
        (33, 1),
        (72, 19),
        (110, 35),
        (64, 16),
        (50, 12),
    ]
    for b, (t_y, t_x) in enumerate(lengths):
        if b % 2 == 0:
            scores[b, :t_y, :t_x] = rng.standard_normal((t_y, t_x)).astype(np.float32) * 3.0 - 8.0
        else:
            # Quantized scores to exercise tie-breaking identically across backends
            scores[b, :t_y, :t_x] = rng.integers(-4, 5, size=(t_y, t_x)).astype(np.float32)
        mask[b, :t_y, :t_x] = True

    log_prob_t = torch.from_numpy(scores)
    mask_t = torch.from_numpy(mask)

    path_numpy = maximum_path(log_prob_t, mask_t, backend="numpy")
    path_numba = maximum_path(log_prob_t, mask_t, backend="numba")
    path_auto = maximum_path(log_prob_t, mask_t, backend="auto")

    assert torch.equal(path_numpy, path_numba), "NumPy and Numba outputs must be bit-for-bit equal"
    assert torch.equal(path_auto, path_numba), "Auto backend should match Numba when installed"
    for b, (t_y, t_x) in enumerate(lengths):
        _assert_valid_monotonic_alignment(path_numba[b].numpy(), t_y, t_x)


def test_maximum_path_dtype_preservation_and_validation() -> None:
    for dtype in (torch.float16, torch.float32, torch.float64):
        log_prob = torch.randn(2, 6, 3, dtype=dtype)
        mask = torch.ones(2, 6, 3, dtype=torch.bool)
        out = maximum_path(log_prob, mask, backend="numpy")
        assert out.dtype == dtype
        assert out.device == log_prob.device

    with pytest.raises(ValueError, match="3D"):
        maximum_path(torch.randn(6, 3), torch.ones(6, 3, dtype=torch.bool))

    with pytest.raises(ValueError, match="shape"):
        maximum_path(torch.randn(2, 6, 3), torch.ones(2, 6, 4, dtype=torch.bool))

    with pytest.raises(ValueError, match="backend"):
        maximum_path(torch.randn(2, 6, 3), torch.ones(2, 6, 3, dtype=torch.bool), backend="invalid")  # type: ignore[arg-type]

    # T_y < T_x has no valid monotonic alignment covering all phonemes
    with pytest.raises(ValueError, match="T_y"):
        maximum_path(torch.randn(1, 3, 5), torch.ones(1, 3, 5, dtype=torch.bool), backend="numpy")


def test_aligner_forward_recovers_ground_truth_blocks_and_anneals_noise() -> None:
    torch.manual_seed(1234)
    batch_size, channels, max_x, max_y = 2, 16, 4, 12
    # Construct distinct phoneme means so Gaussian log-likelihood peaks sharply on ground truth
    m_p = torch.zeros(batch_size, channels, max_x)
    for j in range(max_x):
        m_p[:, j * 4 : (j + 1) * 4, j] = 4.0
    logs_p = torch.full((batch_size, channels, max_x), -0.5)

    # Batch 0: 3 phonemes with durations [3, 4, 2] -> 9 frames
    # Batch 1: 4 phonemes with durations [2, 3, 5, 2] -> 12 frames
    true_durations = [[3, 4, 2], [2, 3, 5, 2]]
    z_p = torch.zeros(batch_size, channels, max_y)
    x_mask = torch.zeros(batch_size, 1, max_x)
    y_mask = torch.zeros(batch_size, 1, max_y)

    for b, durs in enumerate(true_durations):
        x_mask[b, 0, : len(durs)] = 1.0
        t = 0
        for j, d in enumerate(durs):
            for _ in range(d):
                z_p[b, :, t] = m_p[b, :, j] + 0.05 * torch.randn(channels)
                t += 1
        y_mask[b, 0, :t] = 1.0

    aligner = Aligner(AlignerConfig(noise_scale_initial=0.01, noise_scale_decay=2e-6))
    assert aligner.noise_scale(0) == pytest.approx(0.01)
    assert aligner.noise_scale(2500) == pytest.approx(0.005)
    assert aligner.noise_scale(10000) == 0.0

    aligner.eval()
    attn = aligner(z_p, m_p, logs_p, x_mask, y_mask, global_step=0)
    assert attn.shape == (batch_size, 1, max_y, max_x)
    assert attn.dtype == z_p.dtype
    assert not attn.requires_grad

    for b, durs in enumerate(true_durations):
        t_x = len(durs)
        t_y = sum(durs)
        attn_2d = attn[b, 0].numpy()
        _assert_valid_monotonic_alignment(attn_2d, t_y, t_x)
        recovered_durs = attn_2d[:t_y, :t_x].sum(axis=0).astype(int).tolist()
        assert recovered_durs == durs

    # Training mode with annealed noise still produces a valid monotonic alignment
    aligner.train()
    attn_train = aligner(z_p, m_p, logs_p, x_mask, y_mask, global_step=100)
    assert attn_train.shape == (batch_size, 1, max_y, max_x)
    for b, durs in enumerate(true_durations):
        _assert_valid_monotonic_alignment(attn_train[b, 0].numpy(), sum(durs), len(durs))

    if numba_available():
        aligner_np = Aligner(AlignerConfig(backend="numpy")).eval()
        aligner_nb = Aligner(AlignerConfig(backend="numba")).eval()
        out_np = aligner_np(z_p, m_p, logs_p, x_mask, y_mask)
        out_nb = aligner_nb(z_p, m_p, logs_p, x_mask, y_mask)
        assert torch.equal(out_np, out_nb)
