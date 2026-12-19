# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phoneme + ModernBERT fused Transformer text encoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .masking import sequence_mask
from .transformer import Transformer, TransformerConfig


@dataclass
class TextEncoderConfig:
    n_vocab: int = 512
    out_channels: int = 192
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 4
    n_layers: int = 12
    dropout: float = 0.1
    bert_channels: int = 256
    speaker_conditioning_layer: int = 8
    speaker_channels: int = 512


class TextEncoder(nn.Module):
    """Encodes phoneme IDs and aligned BERT features into prior Gaussian statistics."""

    def __init__(self, config: TextEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.out_channels = config.out_channels

        self.phone_emb = nn.Embedding(config.n_vocab, config.hidden_channels)
        self.bert_norm = nn.LayerNorm(config.bert_channels)
        self.bert_proj = nn.Linear(config.bert_channels, config.hidden_channels)
        self.input_proj = nn.Linear(2 * config.hidden_channels, config.hidden_channels)
        self.encoder = Transformer(
            TransformerConfig(
                hidden_size=config.hidden_channels,
                num_hidden_layers=config.n_layers,
                num_attention_heads=config.n_heads,
                intermediate_size=config.filter_channels,
                attention_dropout=config.dropout,
                mlp_dropout=config.dropout,
                speaker_channels=config.speaker_channels,
                speaker_conditioning_layer=config.speaker_conditioning_layer,
            )
        )
        self.proj = nn.Conv1d(
            config.hidden_channels, 2 * config.out_channels, kernel_size=1
        )

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_embedding: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        valid = sequence_mask(phone_lengths, phone.size(1))
        phone_feat = self.phone_emb(phone)
        bert_feat = self.bert_proj(self.bert_norm(bert))
        x = self.input_proj(torch.cat((phone_feat, bert_feat), dim=-1))
        x = self.encoder(
            x, attention_mask=valid, speaker_embedding=speaker_embedding
        ).transpose(1, 2)
        phone_mask = valid.unsqueeze(1).to(dtype=x.dtype)
        stats = self.proj(x) * phone_mask
        m, logs = stats.split(self.out_channels, dim=1)
        logs = logs.clamp(min=-8.0, max=2.5) * phone_mask
        return x, m, logs, phone_mask
