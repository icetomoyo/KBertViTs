# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ModernBERT (or compatible encoder) ONNX export with dynamic sequence length."""

from __future__ import annotations

import copy
import shutil
import tempfile
import warnings
from pathlib import Path

import onnx
import torch
from torch import Tensor, nn

from .vits_onnx import _convert_onnx_to_fp16, _replace_export_ops

MODERNBERT_ONNX_INPUT_NAMES: tuple[str, ...] = ("input_ids", "attention_mask")
MODERNBERT_ONNX_OUTPUT_NAMES: tuple[str, ...] = ("last_hidden_state",)


class _ModernBertExportWrapper(nn.Module):
    """Normalizes encoder output to a single float32 ``last_hidden_state`` tensor."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(out, "last_hidden_state"):
            hidden: Tensor = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            hidden = out[0]
        else:
            hidden = out
        return hidden.float()


def _copy_tokenizer_json(
    source_path: str | Path | None,
    dest_dir: Path,
    *,
    model_id_or_dir: str | Path | None = None,
) -> Path | None:
    dest = dest_dir / "tokenizer.json"

    if source_path is not None:
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {src}")
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return dest

    if model_id_or_dir is None:
        return None

    local_dir = Path(model_id_or_dir)
    if local_dir.is_dir():
        candidate = local_dir / "tokenizer.json"
        if candidate.is_file():
            if candidate.resolve() != dest.resolve():
                shutil.copy2(candidate, dest)
            return dest

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_id_or_dir))
    except (OSError, ValueError, ImportError):
        return None

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "save"):
        backend.save(str(dest))
        return dest

    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.save_pretrained(tmp)
        saved = Path(tmp) / "tokenizer.json"
        if saved.is_file():
            shutil.copy2(saved, dest)
            return dest
    return None


def export_modernbert_onnx(
    model_or_path: nn.Module | str | Path,
    output_dir: str | Path,
    *,
    opset: int = 18,
    fp16: bool = False,
    tokenizer_json: str | Path | None = None,
) -> Path:
    """Export a ModernBERT encoder (or compatible ``nn.Module``) to ``modernbert.onnx``.

    Accepts either an in-memory ``nn.Module`` whose ``forward(input_ids, attention_mask)``
    returns ``last_hidden_state`` (or an object exposing ``.last_hidden_state``) or a local
    directory / HuggingFace model identifier loaded via ``transformers.AutoModel``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "modernbert.onnx"

    if isinstance(model_or_path, nn.Module):
        encoder = copy.deepcopy(model_or_path).to(device="cpu").eval()
        _copy_tokenizer_json(
            tokenizer_json or getattr(model_or_path, "tokenizer_json", None),
            out_dir,
        )
    elif isinstance(model_or_path, (str, Path)):
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(str(model_or_path))
        if hasattr(encoder, "config") and hasattr(encoder.config, "reference_compile"):
            encoder.config.reference_compile = False
        encoder = encoder.to(device="cpu").eval()
        _copy_tokenizer_json(tokenizer_json, out_dir, model_id_or_dir=model_or_path)
    else:
        raise TypeError(
            "model_or_path must be a torch.nn.Module, str, or pathlib.Path, "
            f"got {type(model_or_path).__name__}"
        )

    _replace_export_ops(encoder)
    wrapper = _ModernBertExportWrapper(encoder).to(device="cpu").eval()

    vocab_size = getattr(getattr(encoder, "config", None), "vocab_size", None)
    fill_id = 0 if vocab_size == 1 else 1
    input_ids = torch.full((2, 16), fill_id, dtype=torch.int64)
    attention_mask = torch.tensor([[1] * 16, [1] * 10 + [0] * 6], dtype=torch.int64)

    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 1: "seq_len"},
        "last_hidden_state": {0: "batch", 1: "seq_len"},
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
            (input_ids, attention_mask),
            str(onnx_path),
            input_names=MODERNBERT_ONNX_INPUT_NAMES,
            output_names=MODERNBERT_ONNX_OUTPUT_NAMES,
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )

    if fp16:
        _convert_onnx_to_fp16(onnx_path)

    onnx.checker.check_model(str(onnx_path))
    return onnx_path
