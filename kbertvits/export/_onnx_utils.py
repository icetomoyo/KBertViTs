# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared internal helpers for ONNX op replacement, TorchScript export, and FP16 conversion."""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path

import onnx
import torch
from onnxruntime.transformers import float16 as ort_float16
from torch import Tensor, nn

from kbertvits.model.stable_audio import SnakeBeta

# Ops kept in FP32 during FP16 conversion to protect normalization, SnakeBeta
# periodic activations, duration scaling, and alignment masks from overflow/NaN.
FP16_SENSITIVE_OPS: tuple[str, ...] = (
    "LayerNormalization",
    "RMSNormalization",
    "Sin",
    "Cos",
    "Pow",
    "Exp",
    "Div",
    "Reciprocal",
    "Sqrt",
    "ReduceMean",
    "Softmax",
    "RandomNormalLike",
    "Ceil",
    "Equal",
    "Less",
    "GreaterOrEqual",
    "Where",
    "IsNaN",
    "Loop",
    "If",
)


class _ExportRMSNorm(nn.Module):
    """Opset-18-standard RMSNorm equivalent (bit-exact with ``nn.RMSNorm``)."""

    def __init__(self, rms_norm: nn.RMSNorm) -> None:
        super().__init__()
        self.eps = (
            float(rms_norm.eps)
            if rms_norm.eps is not None
            else float(torch.finfo(torch.float32).eps)
        )
        if rms_norm.weight is not None:
            self.weight: nn.Parameter | None = nn.Parameter(rms_norm.weight.detach().clone())
        else:
            self.weight = None

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(x.dtype)
        return out * self.weight if self.weight is not None else out


class _ExportSnakeBeta(nn.Module):
    """Inference-folded SnakeBeta precomputing ``alpha`` and ``1 / (beta + eps)``."""

    alpha: Tensor
    inv_beta: Tensor

    def __init__(self, snake: SnakeBeta) -> None:
        super().__init__()
        with torch.no_grad():
            alpha = snake.alpha.detach().float()
            beta = snake.beta.detach().float()
            if snake.alpha_logscale:
                alpha = torch.exp(alpha)
                beta = torch.exp(beta)
            inv_beta = 1.0 / (beta + snake.no_div_by_zero)
        self.register_buffer("alpha", alpha.to(dtype=snake.alpha.dtype).clone())
        self.register_buffer("inv_beta", inv_beta.to(dtype=snake.beta.dtype).clone())

    def forward(self, x: Tensor) -> Tensor:
        s = torch.sin(x * self.alpha)
        return x + self.inv_beta * (s * s)


def replace_export_ops(module: nn.Module) -> None:
    """Swap export-copy submodules with Opset-18 / FP16-safe algebraic equivalents."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, _ExportRMSNorm(child))
        elif isinstance(child, SnakeBeta):
            setattr(module, name, _ExportSnakeBeta(child))
        else:
            replace_export_ops(child)


def topological_sort_graph(graph: onnx.GraphProto) -> None:
    """Restore topological node order after FP16 cast insertion passes."""
    nodes = list(graph.node)
    producer = {out: idx for idx, node in enumerate(nodes) for out in node.output if out}
    indegree = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]

    for idx, node in enumerate(nodes):
        seen: set[int] = set()
        for inp in node.input:
            src = producer.get(inp)
            if src is not None and src not in seen:
                seen.add(src)
                dependents[src].append(idx)
                indegree[idx] += 1

    queue = deque(idx for idx, deg in enumerate(indegree) if deg == 0)
    ordered: list[onnx.NodeProto] = []
    while queue:
        current = queue.popleft()
        ordered.append(nodes[current])
        for nxt in dependents[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(nodes):
        raise RuntimeError("Cycle detected while topologically sorting ONNX graph")

    del graph.node[:]
    graph.node.extend(ordered)


def convert_onnx_to_fp16(onnx_path: Path) -> None:
    """Convert an exported ONNX graph to FP16 while preserving sensitive ops and I/O in FP32."""
    model_proto = onnx.load(str(onnx_path))
    block_list = list(dict.fromkeys([*ort_float16.DEFAULT_OP_BLOCK_LIST, *FP16_SENSITIVE_OPS]))
    fp16_proto = ort_float16.convert_float_to_float16(
        model_proto,
        keep_io_types=True,
        op_block_list=block_list,
    )
    topological_sort_graph(fp16_proto.graph)
    onnx.save(fp16_proto, str(onnx_path))


def export_torch_to_onnx(
    module: nn.Module,
    dummy_inputs: tuple[Tensor, ...],
    output_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Mapping[str, Mapping[int, str]],
    opset: int = 18,
    fp16: bool = False,
) -> Path:
    """Export ``module`` with constant folding, optional FP16 conversion, and model verification."""
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            module=r"torch\.onnx\..*",
        )
        warnings.filterwarnings(
            "ignore",
            message=r".*legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        torch.onnx.export(
            module,
            dummy_inputs,
            str(output_path),
            input_names=list(input_names),
            output_names=list(output_names),
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
            dynamic_axes={k: dict(v) for k, v in dynamic_axes.items()},
        )

    if fp16:
        convert_onnx_to_fp16(output_path)

    onnx.checker.check_model(str(output_path))
    return output_path
