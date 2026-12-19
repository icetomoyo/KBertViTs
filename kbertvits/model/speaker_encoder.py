# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Speaker lookup embedding and reference-spectrogram speaker encoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .masking import normalize_sequence_mask, sequence_mask


class Conv1dGLU(nn.Module):
    """Residual 1D convolution with SiLU gated linear unit."""

    def __init__(self, channels: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            channels, 2 * channels, kernel_size, padding=kernel_size // 2
        )
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.conv(x).chunk(2, dim=1)
        return x + self.dropout(value * self.act(gate))


class ReferenceEncoder(nn.Module):
    """Extracts fixed-dimensional speaker embeddings from variable-length spectrograms."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        hidden_channels: int = 128,
        kernel_size: int = 5,
        n_attention_heads: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        channels = hidden_channels
        self.spectral = nn.Sequential(
            nn.Linear(input_channels, channels),
            nn.RMSNorm(channels, eps=1e-6),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
            nn.RMSNorm(channels, eps=1e-6),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.temporal = nn.ModuleList(
            [Conv1dGLU(channels, kernel_size, dropout) for _ in range(2)]
        )
        self.temporal_norm = nn.RMSNorm(channels, eps=1e-6)
        self.slf_attn = nn.MultiheadAttention(
            channels, n_attention_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.RMSNorm(channels, eps=1e-6)
        self.fc = nn.Linear(channels, output_channels)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        valid = normalize_sequence_mask(x, mask)
        padding = ~valid
        x = self.spectral(x.masked_fill(padding.unsqueeze(-1), 0.0))
        x = x.transpose(1, 2).masked_fill(padding.unsqueeze(1), 0.0)
        for layer in self.temporal:
            x = layer(x).masked_fill(padding.unsqueeze(1), 0.0)
        x = self.temporal_norm(x.transpose(1, 2))
        x, _ = self.slf_attn(x, x, x, key_padding_mask=padding, need_weights=False)
        x = self.fc(self.norm(x)).masked_fill(padding.unsqueeze(-1), 0.0)
        return x.sum(dim=1) / valid.sum(dim=-1, keepdim=True).clamp_min(1)


@dataclass
class SpeakerEncoderConfig:
    num_speakers: int = 16
    input_channels: int = 513
    output_channels: int = 512
    hidden_channels: int = 128
    kernel_size: int = 5
    n_attention_heads: int = 2
    dropout: float = 0.5
    reference_prob: float = 0.5
    crop_min_frames: int = 100
    crop_max_frames: int = 500


class SpeakerEncoder(nn.Module):
    """Combines speaker ID lookup table with optional zero-shot reference encoder."""

    def __init__(self, config: SpeakerEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.num_speakers, config.output_channels)
        self.reference_encoder = ReferenceEncoder(
            input_channels=config.input_channels,
            output_channels=config.output_channels,
            hidden_channels=config.hidden_channels,
            kernel_size=config.kernel_size,
            n_attention_heads=config.n_attention_heads,
            dropout=config.dropout,
        )

    def forward(
        self,
        speaker_id: Tensor,
        reference: Tensor,
        reference_lengths: Tensor | None = None,
    ) -> Tensor:
        speaker = self.embedding(speaker_id)
        if self.training:
            ref_t, ref_mask = self._prepare_reference(reference, reference_lengths)
            ref_t, ref_mask = self.random_crop(ref_t, ref_mask)
            encoded = self.encode_reference(ref_t, ref_mask)
            use_reference = (
                torch.rand(speaker_id.shape[0], 1, device=speaker_id.device)
                < self.config.reference_prob
            )
            speaker = torch.where(use_reference, encoded, speaker)
        return speaker.unsqueeze(-1)

    def inference(
        self,
        speaker_id: Tensor | None = None,
        reference: Tensor | None = None,
        reference_lengths: Tensor | None = None,
    ) -> Tensor:
        if reference is not None:
            ref_t, ref_mask = self._prepare_reference(reference, reference_lengths)
            speaker = self.encode_reference(ref_t, ref_mask)
        elif speaker_id is not None:
            speaker = self.embedding(speaker_id)
        else:
            raise ValueError("Either speaker_id or reference must be provided.")
        return speaker.unsqueeze(-1)

    @staticmethod
    def _prepare_reference(
        reference: Tensor, reference_lengths: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        mask = None
        if reference_lengths is not None:
            mask = sequence_mask(reference_lengths, reference.size(2))
        return reference.transpose(1, 2), mask

    def random_crop(
        self, x: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        valid = normalize_sequence_mask(x, mask)
        batch, frames, channels = x.shape
        lengths = valid.sum(dim=-1)
        lower = lengths.clamp_max(self.config.crop_min_frames)
        upper = lengths.clamp_max(self.config.crop_max_frames)
        crop_lengths = (
            lower + (torch.rand(batch, device=x.device) * (upper - lower + 1)).long()
        )
        starts = (
            torch.rand(batch, device=x.device) * (lengths - crop_lengths + 1)
        ).long()
        offsets = torch.arange(min(frames, self.config.crop_max_frames), device=x.device)
        indices = (starts[:, None] + offsets).clamp_max(frames - 1)
        cropped = x.gather(1, indices[..., None].expand(-1, -1, channels))
        crop_mask = offsets[None] < crop_lengths[:, None]
        return cropped.masked_fill(~crop_mask[..., None], 0.0), crop_mask

    def encode_reference(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.reference_encoder(x, mask)
