# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Portions of the Aligner Gaussian log-likelihood interface are adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Training-only Gaussian log-likelihood aligner backed by clean-room MAS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .mas import BackendName, maximum_path


@dataclass
class AlignerConfig:
    """Configuration for the training-only Monotonic Alignment Search aligner."""

    noise_scale_initial: float = 0.01
    noise_scale_decay: float = 2e-6
    backend: BackendName = "auto"


class Aligner(nn.Module):
    """Computes optimal monotonic frame-to-phoneme alignments during VITS training.

    Evaluates the diagonal Gaussian log-likelihood matrix between flow-mapped
    posterior latents ``z_p`` and text prior statistics ``(m_p, logs_p)``, adds
    optional linearly annealed exploration noise while in training mode, and
    solves the optimal monotonic path via clean-room :func:`maximum_path`.
    """

    def __init__(self, config: AlignerConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else AlignerConfig()

    def noise_scale(self, global_step: int) -> float:
        """Compute linearly annealed exploration noise scale for ``global_step``."""
        return max(
            0.0,
            self.config.noise_scale_initial - self.config.noise_scale_decay * global_step,
        )

    @torch.no_grad()
    def forward(
        self,
        z_p: Tensor,
        m_p: Tensor,
        logs_p: Tensor,
        x_mask: Tensor,
        y_mask: Tensor,
        *,
        global_step: int = 0,
    ) -> Tensor:
        """Compute binary alignment matrix of shape ``(B, 1, T_y, T_x)``.

        Args:
            z_p: Flow-transformed posterior latent of shape ``(B, C, T_y)``.
            m_p: Text prior mean of shape ``(B, C, T_x)``.
            logs_p: Text prior log-std of shape ``(B, C, T_x)``.
            x_mask: Text sequence mask of shape ``(B, 1, T_x)``.
            y_mask: Frame sequence mask of shape ``(B, 1, T_y)``.
            global_step: Current optimization step for annealed exploration noise.

        Returns:
            Binary alignment tensor of shape ``(B, 1, T_y, T_x)`` with dtype matching ``z_p``.
        """
        x_valid = x_mask.to(dtype=torch.bool)
        y_valid = y_mask.to(dtype=torch.bool)

        with torch.autocast(device_type=z_p.device.type, enabled=False):
            z = z_p.float().masked_fill(~y_valid, 0.0)
            mean = m_p.float().masked_fill(~x_valid, 0.0)
            logs = logs_p.float().masked_fill(~x_valid, 0.0)
            inv_var = torch.exp(-2.0 * logs)

            log_prob = (-0.5 * math.log(2.0 * math.pi) - logs).sum(dim=1, keepdim=True)
            log_prob = log_prob + torch.matmul(-0.5 * z.square().transpose(1, 2), inv_var)
            log_prob = log_prob + torch.matmul(z.transpose(1, 2), mean * inv_var)
            log_prob = log_prob + (-0.5 * mean.square() * inv_var).sum(dim=1, keepdim=True)

        attn_mask = y_valid.unsqueeze(-1) & x_valid.unsqueeze(2)
        scale = self.noise_scale(global_step) if self.training else 0.0
        if scale > 0.0:
            valid = attn_mask.squeeze(1)
            valid_scores = log_prob.masked_select(valid)
            if valid_scores.numel() > 1:
                score_std = valid_scores.std(correction=0)
                noise = torch.randn_like(log_prob) * score_std * scale
                log_prob = log_prob + noise.masked_fill(~valid, 0.0)

        attn = maximum_path(
            log_prob,
            attn_mask.squeeze(1),
            backend=self.config.backend,
        ).unsqueeze(1)
        return attn.to(dtype=z_p.dtype).masked_fill(~attn_mask, 0)
