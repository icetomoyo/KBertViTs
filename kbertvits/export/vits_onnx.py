# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VITS acoustic model ONNX export (weight_norm fusion, FP16) and ORT parity check."""

from __future__ import annotations

import copy
import warnings
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers import float16 as ort_float16
from torch import Tensor, nn
from torch.nn.utils import parametrize

from kbertvits.model.model import VITSModel
from kbertvits.model.prior import alignment_from_durations, expand_prior
from kbertvits.model.stable_audio import SnakeBeta

VITS_ONNX_INPUT_NAMES: tuple[str, ...] = (
    "phone",
    "phone_lengths",
    "bert",
    "speaker_embedding",
    "noise_scale",
    "length_scale",
    "noise_scale_w",
    "sdp_ratio",
)
VITS_ONNX_OUTPUT_NAMES: tuple[str, ...] = ("audio", "durations")

# Ops kept in FP32 during FP16 conversion to protect normalization, SnakeBeta
# periodic activations, duration scaling, and alignment masks from overflow/NaN.
_FP16_SENSITIVE_OPS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class ParityResult:
    """Numerical parity verification summary between PyTorch and ONNX Runtime."""

    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    checked_lengths: tuple[int, ...]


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


def _replace_export_ops(module: nn.Module) -> None:
    """Swap export-copy submodules with Opset-18 / FP16-safe algebraic equivalents."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, _ExportRMSNorm(child))
        elif isinstance(child, SnakeBeta):
            setattr(module, name, _ExportSnakeBeta(child))
        else:
            _replace_export_ops(child)


def strip_weight_norm(module: nn.Module) -> nn.Module:
    """Return a deep copy of ``module`` with all weight_norm parametrizations fused.

    The original ``module`` and its dynamic ``Parametrized*`` classes are never mutated.
    """
    cloned = copy.deepcopy(module)
    for submodule in cloned.modules():
        if parametrize.is_parametrized(submodule):
            # Do NOT call parametrize.remove_parametrizations() on a deepcopy:
            # copy.deepcopy shares the dynamically generated Parametrized* class
            # with the original module, and remove_parametrizations() executes
            # delattr(cls, tensor_name) on that shared class.
            for param_name in list(submodule.parametrizations.keys()):
                plist = submodule.parametrizations[param_name]
                with torch.no_grad():
                    fused = getattr(submodule, param_name).detach().clone()
                is_param = any(isinstance(p, nn.Parameter) for p in plist.parameters())
                del submodule.parametrizations[param_name]
                if is_param:
                    submodule._parameters[param_name] = nn.Parameter(fused)
                else:
                    submodule._buffers[param_name] = fused
            delattr(submodule, "parametrizations")
            submodule.__class__ = submodule.__class__.__bases__[0]

        if hasattr(submodule, "weight_g") and hasattr(submodule, "weight_v"):
            try:
                torch.nn.utils.remove_weight_norm(submodule)
            except ValueError:
                pass
    return cloned


class VITSInferenceExportWrapper(nn.Module):
    """Inference-only VITS wrapper excluding PosteriorEncoder, ReferenceEncoder, and Aligner."""

    def __init__(self, model: VITSModel) -> None:
        super().__init__()
        self.enc_p = strip_weight_norm(model.enc_p)
        self.dp = strip_weight_norm(model.dp)
        self.flow = strip_weight_norm(model.flow)
        self.dec = strip_weight_norm(model.dec)
        _replace_export_ops(self)

        self.n_vocab = model.config.text_encoder.n_vocab
        self.bert_channels = model.config.text_encoder.bert_channels
        self.speaker_channels = model.config.speaker_encoder.output_channels
        self.eval()

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_embedding: Tensor,
        noise_scale: Tensor,
        length_scale: Tensor,
        noise_scale_w: Tensor,
        sdp_ratio: Tensor,
    ) -> tuple[Tensor, Tensor]:
        x, m_p, logs_p, x_mask = self.enc_p(phone, phone_lengths, bert, speaker_embedding)
        durations = self.dp.predict_durations(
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

        scale_t = noise_scale.to(device=m_p.device, dtype=m_p.dtype)
        eps = torch.where(
            scale_t == 0,
            torch.zeros_like(m_p),
            torch.randn_like(m_p) * scale_t,
        )
        z_p = (m_p + eps * torch.exp(logs_p)) * spec_mask

        z = self.flow(z_p, spec_mask, speaker_embedding, reverse=True)
        audio = self.dec(z * spec_mask, speaker_embedding)
        return audio, durations


def _make_dummy_inputs(
    *,
    n_vocab: int,
    bert_channels: int,
    speaker_channels: int,
    batch_size: int = 2,
    t_phone: int = 16,
    seed: int = 0,
) -> tuple[Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    phone = torch.randint(0, n_vocab, (batch_size, t_phone), dtype=torch.int64, generator=gen)
    if batch_size == 1:
        lengths = [t_phone]
    else:
        lengths = [t_phone] + [max(1, t_phone - 2 * (i + 1)) for i in range(batch_size - 1)]
    phone_lengths = torch.tensor(lengths, dtype=torch.int64)
    bert = torch.randn((batch_size, t_phone, bert_channels), dtype=torch.float32, generator=gen)
    speaker_embedding = torch.randn(
        (batch_size, speaker_channels, 1), dtype=torch.float32, generator=gen
    )
    noise_scale = torch.tensor([0.667], dtype=torch.float32)
    length_scale = torch.tensor([1.0], dtype=torch.float32)
    noise_scale_w = torch.tensor([0.8], dtype=torch.float32)
    sdp_ratio = torch.tensor([0.5], dtype=torch.float32)
    return (
        phone,
        phone_lengths,
        bert,
        speaker_embedding,
        noise_scale,
        length_scale,
        noise_scale_w,
        sdp_ratio,
    )


def _topological_sort_graph(graph: onnx.GraphProto) -> None:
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


def _convert_onnx_to_fp16(onnx_path: Path) -> None:
    model_proto = onnx.load(str(onnx_path))
    block_list = list(dict.fromkeys([*ort_float16.DEFAULT_OP_BLOCK_LIST, *_FP16_SENSITIVE_OPS]))
    fp16_proto = ort_float16.convert_float_to_float16(
        model_proto,
        keep_io_types=True,
        op_block_list=block_list,
    )
    _topological_sort_graph(fp16_proto.graph)
    onnx.save(fp16_proto, str(onnx_path))


def export_vits_onnx(
    model: VITSModel,
    output_path: str | Path,
    *,
    opset: int = 18,
    fp16: bool = False,
) -> Path:
    """Export ``VITSModel`` inference graph to a single ONNX file with fused weight_norm.

    The original ``model`` is deep-copied for inference submodules only and left untouched.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = VITSInferenceExportWrapper(model).to(device="cpu").eval()
    dummy_inputs = _make_dummy_inputs(
        n_vocab=wrapper.n_vocab,
        bert_channels=wrapper.bert_channels,
        speaker_channels=wrapper.speaker_channels,
        batch_size=2,
        t_phone=16,
        seed=0,
    )

    dynamic_axes = {
        "phone": {0: "batch", 1: "phone_length"},
        "phone_lengths": {0: "batch"},
        "bert": {0: "batch", 1: "phone_length"},
        "speaker_embedding": {0: "batch"},
        "audio": {0: "batch", 2: "audio_length"},
        "durations": {0: "batch", 2: "phone_length"},
    }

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
            wrapper,
            dummy_inputs,
            str(out_path),
            input_names=VITS_ONNX_INPUT_NAMES,
            output_names=VITS_ONNX_OUTPUT_NAMES,
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )

    if fp16:
        _convert_onnx_to_fp16(out_path)

    onnx.checker.check_model(str(out_path))
    return out_path


def verify_onnx_parity(
    model: VITSModel,
    onnx_path: str | Path,
    *,
    atol: float = 1e-4,
    phone_lengths_to_test: Sequence[int] = (16, 37),
    batch_size: int = 1,
) -> ParityResult:
    """Verify deterministic PyTorch vs ONNX Runtime audio parity across dynamic lengths."""
    path = Path(onnx_path)
    onnx.checker.check_model(str(path))

    checked_lengths = tuple(int(length) for length in phone_lengths_to_test)
    if not checked_lengths:
        raise ValueError("phone_lengths_to_test must contain at least one length")

    model_device = next(model.parameters()).device
    cfg = model.config
    zero = np.array([0.0], dtype=np.float32)
    one = np.array([1.0], dtype=np.float32)

    max_diff = 0.0
    total_abs_diff = 0.0
    total_elements = 0

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    try:
        for idx, t_phone in enumerate(checked_lengths):
            phone, phone_lengths, bert, speaker_embedding, *_ = _make_dummy_inputs(
                n_vocab=cfg.text_encoder.n_vocab,
                bert_channels=cfg.text_encoder.bert_channels,
                speaker_channels=cfg.speaker_encoder.output_channels,
                batch_size=batch_size,
                t_phone=t_phone,
                seed=1000 + idx,
            )

            pt_audio_t, _, _, pt_dur_t = model.infer(
                phone.to(model_device),
                phone_lengths.to(model_device),
                bert.to(model_device),
                speaker_embedding=speaker_embedding.to(model_device),
                noise_scale=0.0,
                length_scale=1.0,
                noise_scale_w=0.0,
                sdp_ratio=0.0,
            )
            pt_audio = pt_audio_t.detach().cpu().numpy()
            pt_durations = pt_dur_t.detach().cpu().numpy()

            ort_audio, ort_durations = session.run(
                list(VITS_ONNX_OUTPUT_NAMES),
                {
                    "phone": phone.numpy(),
                    "phone_lengths": phone_lengths.numpy(),
                    "bert": bert.numpy(),
                    "speaker_embedding": speaker_embedding.numpy(),
                    "noise_scale": zero,
                    "length_scale": one,
                    "noise_scale_w": zero,
                    "sdp_ratio": zero,
                },
            )

            if ort_durations.shape != pt_durations.shape:
                raise AssertionError(
                    f"Duration shape mismatch at T_phone={t_phone}: "
                    f"ORT {ort_durations.shape} != PyTorch {pt_durations.shape}"
                )
            if ort_audio.shape != pt_audio.shape:
                raise AssertionError(
                    f"Audio shape mismatch at T_phone={t_phone}: "
                    f"ORT {ort_audio.shape} != PyTorch {pt_audio.shape}"
                )
            if not np.isfinite(ort_audio).all():
                raise AssertionError(f"Non-finite ORT audio output at T_phone={t_phone}")

            abs_diff = np.abs(pt_audio.astype(np.float64) - ort_audio.astype(np.float64))
            max_diff = max(max_diff, float(abs_diff.max()))
            total_abs_diff += float(abs_diff.sum())
            total_elements += int(abs_diff.size)
    finally:
        del session

    mean_diff = total_abs_diff / max(total_elements, 1)
    passed = max_diff < atol
    if not passed:
        raise AssertionError(
            f"ONNX parity failed: max_abs_diff={max_diff:.6e} >= atol={atol:.6e} "
            f"(mean_abs_diff={mean_diff:.6e}, checked_lengths={checked_lengths})"
        )

    return ParityResult(
        passed=passed,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        checked_lengths=checked_lengths,
    )
