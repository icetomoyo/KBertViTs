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
from .posterior_encoder import PosteriorEncoder
from .prior import alignment_from_durations, durations_from_alignment, expand_prior
from .segment_sampler import sample_segments
from .speaker_encoder import SpeakerEncoder
from .text_encoder import TextEncoder


def infer_from_embedding(
    enc_p: nn.Module,
    dp: nn.Module,
    flow: nn.Module,
    dec: nn.Module,
    phone: Tensor,
    phone_lengths: Tensor,
    bert: Tensor,
    speaker_embedding: Tensor,
    *,
    noise_scale: float | Tensor = 0.667,
    length_scale: float | Tensor = 1.0,
    noise_scale_w: float | Tensor = 0.8,
    sdp_ratio: float | Tensor = 0.5,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run acoustic inference given a pre-resolved speaker embedding ``(B, C, 1)``.

    Shared by ``VITSModel.infer()`` and ``VITSInferenceExportWrapper.forward()``
    so PyTorch inference and ONNX export cannot drift.
    """
    x, m_p, logs_p, x_mask = enc_p(phone, phone_lengths, bert, speaker_embedding)
    durations = dp.predict_durations(
        x,
        x_mask,
        speaker_embedding,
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

    z = flow(z_p, spec_mask, speaker_embedding, reverse=True)
    audio = dec(z * spec_mask, speaker_embedding)
    return audio, attn, spec_mask, durations


class VITSModel(nn.Module):
    """Non-autoregressive acoustic backbone with ONNX-friendly deterministic inference."""

    def __init__(self, config: VITSConfig) -> None:
        super().__init__()
        config.resolve_dimensions()
        self.config = config
        self.segment_size = config.segment_size

        self.enc_p = TextEncoder(config.text_encoder)
        self.enc_q = PosteriorEncoder(config.posterior_encoder)
        self.flow = Flow(config.flow)
        self.dp = MixedDurationPredictor(config.duration_predictor)
        self.dec = Generator(config.generator)
        self.speaker_encoder = SpeakerEncoder(config.speaker_encoder)
        # Lazily populated only inside training forward() so inference never imports kbertvits.align.
        self._aligner: nn.Module | None = None

    def _get_aligner(self) -> nn.Module:
        if self._aligner is None:
            from kbertvits.align import Aligner, AlignerConfig

            self._aligner = Aligner(
                AlignerConfig(
                    noise_scale_initial=self.config.aligner_noise_scale_initial,
                    noise_scale_decay=self.config.aligner_noise_scale_decay,
                    backend=self.config.aligner_backend,  # type: ignore[arg-type]
                )
            )
        self._aligner.train(self.training)
        return self._aligner

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        spec: Tensor,
        spec_lengths: Tensor,
        speaker_id: Tensor,
        *,
        global_step: int = 0,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    ]:
        """Run training forward pass using lazily loaded clean-room MAS alignment.

        Returns:
            Tuple ``(audio, l_length, attn, ids_slice, x_mask, spec_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q))``.
        """
        g = self.speaker_encoder(speaker_id, spec, spec_lengths)
        x, m_p, logs_p, x_mask = self.enc_p(phone, phone_lengths, bert, g)
        z, m_q, logs_q, spec_mask = self.enc_q(spec, spec_lengths, g)
        z_p = self.flow(z, spec_mask, g)

        aligner = self._get_aligner()
        attn = aligner(z_p, m_p, logs_p, x_mask, spec_mask, global_step=global_step)
        w = durations_from_alignment(attn)
        l_length = self.dp(x, x_mask, w, g)

        m_p = expand_prior(attn, m_p)
        logs_p = expand_prior(attn, logs_p)
        z_slice, ids_slice, _ = sample_segments(z, spec_lengths, self.segment_size)
        audio = self.dec(z_slice, g)

        return (
            audio,
            l_length,
            attn,
            ids_slice,
            x_mask,
            spec_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q),
        )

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

            return infer_from_embedding(
                self.enc_p,
                self.dp,
                self.flow,
                self.dec,
                phone,
                phone_lengths,
                bert,
                g,
                noise_scale=noise_scale,
                length_scale=length_scale,
                noise_scale_w=noise_scale_w,
                sdp_ratio=sdp_ratio,
            )
        finally:
            if was_training:
                self.train(True)
