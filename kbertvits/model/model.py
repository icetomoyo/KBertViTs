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

"""Top-level VITS acoustic model (inference-clean, zero MAS dependency on import)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import VITSConfig
from .duration_predictor import MixedDurationPredictor
from .flow import Flow
from .generator import Generator
from .prior import alignment_from_durations, expand_prior
from .speaker_encoder import SpeakerEncoder
from .text_encoder import TextEncoder


class VITSModel(nn.Module):
    """Non-autoregressive acoustic backbone with ONNX-friendly deterministic inference."""

    def __init__(self, config: VITSConfig) -> None:
        super().__init__()
        config.resolve_dimensions()
        self.config = config
        self.segment_size = config.segment_size

        self.enc_p = TextEncoder(config.text_encoder)
        self.flow = Flow(config.flow)
        self.dp = MixedDurationPredictor(config.duration_predictor)
        self.dec = Generator(config.generator)
        self.speaker_encoder = SpeakerEncoder(config.speaker_encoder)

    @torch.no_grad()
    def infer(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_id: Tensor | None = None,
        *,
        speaker_embedding: Tensor | None = None,
        reference: Tensor | None = None,
        reference_lengths: Tensor | None = None,
        noise_scale: float | Tensor = 0.667,
        length_scale: float | Tensor = 1.0,
        noise_scale_w: float | Tensor = 0.8,
        sdp_ratio: float | Tensor = 0.5,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Synthesize waveform from phoneme IDs, BERT features, and speaker conditioning.

        When ``noise_scale=0, noise_scale_w=0, sdp_ratio=0``, execution is strictly
        deterministic across repeated calls.

        Returns:
            Tuple ``(audio, attn, spec_mask, durations)`` where ``audio`` has shape
            ``(B, 1, T_mel * hop_length)``.
        """
        was_training = self.training
        if was_training:
            self.eval()
        try:
            g = speaker_embedding
            if g is None:
                g = self.speaker_encoder.inference(
                    speaker_id=speaker_id,
                    reference=reference,
                    reference_lengths=reference_lengths,
                )
            elif g.ndim == 2:
                g = g.unsqueeze(-1)
            elif g.ndim != 3:
                raise ValueError(
                    f"Expected speaker_embedding of shape (B, C) or (B, C, 1), "
                    f"got {tuple(g.shape)}"
                )

            x, m_p, logs_p, x_mask = self.enc_p(phone, phone_lengths, bert, g)
            durations = self.dp.predict_durations(
                x,
                x_mask,
                g,
                sdp_ratio=sdp_ratio,
                noise_scale=noise_scale_w,
                length_scale=length_scale,
            )
            attn, spec_mask = alignment_from_durations(durations, x_mask)
            m_p = expand_prior(attn, m_p)
            logs_p = expand_prior(attn, logs_p)

            if isinstance(noise_scale, Tensor):
                scale_t = noise_scale.to(device=m_p.device, dtype=m_p.dtype)
                eps = torch.where(
                    scale_t == 0,
                    torch.zeros_like(m_p),
                    torch.randn_like(m_p) * scale_t,
                )
                z_p = (m_p + eps * torch.exp(logs_p)) * spec_mask
            elif noise_scale == 0:
                z_p = m_p * spec_mask
            else:
                z_p = (m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale) * spec_mask

            z = self.flow(z_p, spec_mask, g, reverse=True)
            audio = self.dec(z * spec_mask, g)
            return audio, attn, spec_mask, durations
        finally:
            if was_training:
                self.train(True)
