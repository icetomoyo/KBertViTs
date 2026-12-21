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

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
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
                alpha = torch.exp(alpha.clamp(min=-4.0, max=4.0))
                beta = torch.exp(beta.clamp(min=-4.0, max=4.0))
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


def convert_onnx_to_fp16(onnx_path: Path, *, min_elements: int = 256) -> None:
    """Compress large FP32 weight initializers to FP16 with FP32 Cast nodes.

    Keeping computation in FP32 while storing weights in FP16 cuts disk footprint
    in half without overflowing RoPE frequencies (``theta=1e6 > 65504``),
    duration cumulative sums, or attention masks, and runs faster on x86 CPUs.
    """
    model_proto = onnx.load(str(onnx_path))
    graph = model_proto.graph
    existing_names = {init.name for init in graph.initializer}
    existing_names.update(out for node in graph.node for out in node.output if out)

    cast_nodes: list[onnx.NodeProto] = []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        if "idft_basis" in init.name or "win_sq" in init.name:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elements:
            continue
        if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > 65000.0:
            continue

        orig_name = init.name
        fp16_name = f"{orig_name}__fp16"
        while fp16_name in existing_names:
            fp16_name += "_"
        existing_names.add(fp16_name)

        fp16_init = numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
        init.CopyFrom(fp16_init)
        cast_nodes.append(
            helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
        )

    if cast_nodes:
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    topological_sort_graph(graph)
    onnx.save(model_proto, str(onnx_path))


def convert_onnx_to_int8_hybrid(
    onnx_path: Path,
    *,
    exclude_prefixes: Sequence[str] = ("dec.",),
    min_elements: int = 256,
) -> None:
    """Compress Transformer/non-vocoder weights to per-channel INT8 and vocoder weights to FP16.

    All arithmetic stays in FP32 via standard Opset-18 ``Cast`` / ``Mul`` nodes so
    the graph runs identically across CPU, DirectML, and ``onnxruntime-node`` with
    ~45% smaller disk footprint than FP16 and zero vocoder harmonic degradation.
    """
    model_proto = onnx.load(str(onnx_path))
    graph = model_proto.graph
    existing_names = {init.name for init in graph.initializer}
    existing_names.update(out for node in graph.node for out in node.output if out)

    def _unique_name(base: str) -> str:
        candidate = base
        while candidate in existing_names:
            candidate += "_"
        existing_names.add(candidate)
        return candidate

    prefix_tuple = tuple(exclude_prefixes)
    scope_tokens = tuple(f"/{p.strip('./')}/" for p in prefix_tuple if p.strip("./"))
    consumer_nodes: dict[str, list[str]] = {}
    for node in graph.node:
        node_label = f"/{node.name.lstrip('/')}" if node.name else ""
        for inp in node.input:
            if inp:
                consumer_nodes.setdefault(inp, []).append(node_label)

    dequant_nodes: list[onnx.NodeProto] = []
    extra_inits: list[onnx.TensorProto] = []

    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        if "idft_basis" in init.name or "win_sq" in init.name:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elements:
            continue
        if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > 65000.0:
            continue

        orig_name = init.name
        consumers = consumer_nodes.get(orig_name, ())
        matches_name = any(orig_name.startswith(p) or f".{p}" in orig_name for p in prefix_tuple)
        matches_consumer = any(
            token in node_name for node_name in consumers for token in scope_tokens
        )
        keep_fp16 = arr.ndim < 2 or matches_name or matches_consumer

        if keep_fp16:
            fp16_name = _unique_name(f"{orig_name}__fp16")
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            dequant_nodes.append(
                helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
            )
            continue

        # Per-channel symmetric INT8 along axis 0: W ≈ float32(q_int8) * scale_fp32
        reduce_axes = tuple(range(1, arr.ndim))
        max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
        scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
        q_int8 = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)

        q_name = _unique_name(f"{orig_name}__int8")
        s_name = _unique_name(f"{orig_name}__scale")
        cast_name = _unique_name(f"{orig_name}__f32")

        init.CopyFrom(numpy_helper.from_array(q_int8, name=q_name))
        extra_inits.append(numpy_helper.from_array(scale, name=s_name))
        dequant_nodes.append(
            helper.make_node("Cast", inputs=[q_name], outputs=[cast_name], to=TensorProto.FLOAT)
        )
        dequant_nodes.append(
            helper.make_node("Mul", inputs=[cast_name, s_name], outputs=[orig_name])
        )

    if extra_inits:
        graph.initializer.extend(extra_inits)
    if dequant_nodes:
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(dequant_nodes)
        graph.node.extend(existing_nodes)

    topological_sort_graph(graph)
    onnx.save(model_proto, str(onnx_path))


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
    quant: str | None = None,
) -> Path:
    """Export ``module`` with constant folding, optional weight quantization, and verification."""
    effective_quant = quant if quant is not None else ("fp16" if fp16 else "fp32")
    if effective_quant not in ("fp32", "fp16", "int8-hybrid"):
        raise ValueError(
            f"Unsupported quant mode: {effective_quant!r} (expected 'fp32', 'fp16', or 'int8-hybrid')"
        )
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

    if effective_quant == "fp16":
        convert_onnx_to_fp16(output_path)
    elif effective_quant == "int8-hybrid":
        convert_onnx_to_int8_hybrid(output_path)

    onnx.checker.check_model(str(output_path))
    return output_path
