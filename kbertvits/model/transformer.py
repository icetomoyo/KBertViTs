# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""RoPE + QK-Norm + Pre-RMSNorm + ConvMLP + AdaLN-Zero Transformer backbone."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class TransformerConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int | None = None
    attention_dropout: float = 0.0
    mlp_dropout: float = 0.0
    mlp_kernel_size: int = 3
    attention_bias: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    use_adaln_zero: bool = False
    conditioning_dim: int | None = None
    final_norm: bool = True
    speaker_channels: int = 0
    speaker_conditioning_layer: int = 0


class RotaryEmbedding(nn.Module):
    """Rotary positional embeddings (RoPE) computed on the fly for dynamic lengths."""

    def __init__(self, head_dim: int, theta: float = 1000000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
        self.register_buffer("indices", torch.arange(0, head_dim, 2), persistent=False)
        self.head_dim = head_dim
        self.theta = theta

    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        frequencies = self.theta ** (-self.indices.float() / self.head_dim)
        angles = position_ids.float().unsqueeze(-1) * frequencies
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with per-head QK RMSNorm and RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_dropout: float = 0.0,
        attention_bias: bool = False,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads})"
            )
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.attention_dropout = attention_dropout
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=attention_bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=attention_bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        x: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        batch, length, _ = x.shape
        shape = (batch, length, self.num_heads, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )
        return self.o_proj(output.transpose(1, 2).reshape(batch, length, -1))


class ConvMLP(nn.Module):
    """Depth-local 1D convolutional feed-forward block with padding masking."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv_1 = nn.Conv1d(
            hidden_size, intermediate_size, kernel_size, padding=kernel_size // 2
        )
        self.conv_2 = nn.Conv1d(
            intermediate_size, hidden_size, kernel_size, padding=kernel_size // 2
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        x = x.transpose(1, 2)
        invalid = None if padding_mask is None else ~padding_mask.unsqueeze(1)
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        x = self.dropout(F.silu(self.conv_1(x), inplace=True))
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        x = self.conv_2(x)
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        return x.transpose(1, 2)


class AdaLNZero(nn.Module):
    """Zero-initialized adaptive layer normalization modulation block."""

    def __init__(self, conditioning_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(conditioning_dim, 6 * hidden_size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, conditioning: Tensor) -> tuple[Tensor, ...]:
        activated = F.silu(conditioning).to(self.linear.weight.dtype)
        return self.linear(activated).chunk(6, dim=-1)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with optional AdaLN-Zero conditioning."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        attention_dropout: float = 0.0,
        attention_bias: bool = False,
        rms_norm_eps: float = 1e-6,
        conditioning_dim: int | None = None,
        mlp_dropout: float = 0.0,
        mlp_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = MultiHeadAttention(
            hidden_size,
            num_attention_heads,
            attention_dropout,
            attention_bias,
            rms_norm_eps,
        )
        self.mlp = ConvMLP(
            hidden_size,
            intermediate_size,
            kernel_size=mlp_kernel_size,
            dropout=mlp_dropout,
        )
        self.adaln = (
            AdaLNZero(conditioning_dim, hidden_size)
            if conditioning_dim is not None
            else None
        )

    def forward(
        self,
        x: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        conditioning: Tensor | None = None,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        if self.adaln is None:
            x = x + self.self_attn(
                self.input_layernorm(x), position_embeddings, attention_mask
            )
            return x + self.mlp(self.post_attention_layernorm(x), padding_mask)
        if conditioning is None:
            raise ValueError("conditioning tensor is required when AdaLNZero is enabled")
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (
            value.to(x.dtype) for value in self.adaln(conditioning)
        )
        h = self.input_layernorm(x) * (1.0 + scale_a) + shift_a
        x = x + gate_a * self.self_attn(h, position_embeddings, attention_mask)
        h = self.post_attention_layernorm(x) * (1.0 + scale_m) + shift_m
        return x + gate_m * self.mlp(h, padding_mask)


class Transformer(nn.Module):
    """Stack of Transformer blocks with RoPE and optional speaker / AdaLN conditioning."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size
        head_dim = hidden_size // config.num_attention_heads
        intermediate_size = (
            4 * hidden_size if config.intermediate_size is None else config.intermediate_size
        )
        self.hidden_size = hidden_size
        self.cond = (
            nn.Linear(config.speaker_channels, hidden_size)
            if config.speaker_channels > 0
            else None
        )
        self.speaker_conditioning_layer = config.speaker_conditioning_layer
        self.use_adaln_zero = config.use_adaln_zero
        self.conditioning_dim = (
            (config.conditioning_dim or hidden_size) if config.use_adaln_zero else None
        )
        self.rotary_emb = RotaryEmbedding(head_dim, config.rope_theta)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size,
                    intermediate_size,
                    config.num_attention_heads,
                    config.attention_dropout,
                    config.attention_bias,
                    config.rms_norm_eps,
                    self.conditioning_dim,
                    mlp_dropout=config.mlp_dropout,
                    mlp_kernel_size=config.mlp_kernel_size,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm: nn.Module = (
            nn.RMSNorm(hidden_size, eps=config.rms_norm_eps)
            if config.final_norm
            else nn.Identity()
        )

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        conditioning: Tensor | None = None,
        speaker_embedding: Tensor | None = None,
    ) -> Tensor:
        _, length, _ = x.shape
        projected_speaker_embedding = None
        if speaker_embedding is not None and self.cond is not None:
            projected_speaker_embedding = self.cond(speaker_embedding.transpose(1, 2))
        if position_ids is None:
            position_ids = torch.arange(length, device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)

        valid: Tensor | None = None
        sdpa_mask: Tensor | None = None
        if attention_mask is not None:
            valid = attention_mask.to(dtype=torch.bool)
            safe_keys = valid | ~valid.any(dim=-1, keepdim=True)
            sdpa_mask = safe_keys[:, None, None, :]
            x = x.masked_fill(~valid.unsqueeze(-1), 0.0)

        for index, layer in enumerate(self.layers):
            if (
                index == self.speaker_conditioning_layer
                and projected_speaker_embedding is not None
            ):
                x = x + projected_speaker_embedding
                if valid is not None:
                    x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
            x = layer(x, position_embeddings, sdpa_mask, conditioning, padding_mask=valid)
            if valid is not None:
                x = x.masked_fill(~valid.unsqueeze(-1), 0.0)

        x = self.norm(x)
        return x if valid is None else x.masked_fill(~valid.unsqueeze(-1), 0.0)
