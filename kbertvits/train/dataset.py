# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Cached feature dataset, length-bucketed sampler, and speech batch collation."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from kbertvits.model.config import VITSConfig
from kbertvits.model.duration_predictor import StochasticDurationPredictorConfig
from kbertvits.model.flow import FlowConfig
from kbertvits.model.generator import GeneratorConfig
from kbertvits.model.posterior_encoder import PosteriorEncoderConfig
from kbertvits.model.speaker_encoder import SpeakerEncoderConfig
from kbertvits.model.spectral import MelConfig
from kbertvits.model.text_encoder import TextEncoderConfig

_T = TypeVar("_T")


def _dataclass_from_dict(cls: type[_T], raw: dict[str, Any] | None) -> _T:
    if not raw:
        return cls()
    valid_names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    return cls(**filtered)


def vits_config_from_dict(data: dict[str, Any] | None) -> VITSConfig:
    """Reconstruct a validated :class:`VITSConfig` from a serialized dictionary."""
    if not data:
        cfg = VITSConfig()
        cfg.resolve_dimensions()
        return cfg

    gen_raw = dict(data.get("generator", {}) or {})
    if "c_mults" in gen_raw and gen_raw["c_mults"] is not None:
        gen_raw["c_mults"] = [int(x) for x in gen_raw["c_mults"]]
    if "strides" in gen_raw and gen_raw["strides"] is not None:
        gen_raw["strides"] = [int(x) for x in gen_raw["strides"]]

    cfg = VITSConfig(
        mel=_dataclass_from_dict(MelConfig, data.get("mel")),
        text_encoder=_dataclass_from_dict(TextEncoderConfig, data.get("text_encoder")),
        posterior_encoder=_dataclass_from_dict(
            PosteriorEncoderConfig, data.get("posterior_encoder")
        ),
        flow=_dataclass_from_dict(FlowConfig, data.get("flow")),
        duration_predictor=_dataclass_from_dict(
            StochasticDurationPredictorConfig, data.get("duration_predictor")
        ),
        generator=_dataclass_from_dict(GeneratorConfig, gen_raw),
        speaker_encoder=_dataclass_from_dict(SpeakerEncoderConfig, data.get("speaker_encoder")),
        segment_size=int(data.get("segment_size", 32)),
        aligner_noise_scale_initial=float(data.get("aligner_noise_scale_initial", 0.01)),
        aligner_noise_scale_decay=float(data.get("aligner_noise_scale_decay", 2e-6)),
        aligner_backend=str(data.get("aligner_backend", "auto")),
    )
    cfg.resolve_dimensions()
    return cfg


class CachedSpeechDataset(Dataset[dict[str, Any]]):
    """Dataset reading preprocessed ``index.jsonl`` + ``meta.json`` + ``items/<id>.pt`` cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        segment_size: int = 32,
        val_ratio: float = 0.0,
        split: Literal["all", "train", "val"] = "all",
        seed: int = 1234,
        cache_in_memory: bool = False,
    ) -> None:
        if segment_size < 1:
            raise ValueError(f"segment_size must be >= 1, got {segment_size}")
        if not (0.0 <= val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
        if split not in ("all", "train", "val"):
            raise ValueError(f"split must be 'all', 'train', or 'val', got {split!r}")

        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.json"
        index_path = self.cache_dir / "index.jsonl"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Cache meta.json not found: {meta_path}")
        if not index_path.is_file():
            raise FileNotFoundError(f"Cache index.jsonl not found: {index_path}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.speaker_to_id: dict[str, int] = {
            str(k): int(v) for k, v in self.meta.get("speaker_to_id", {}).items()
        }
        self.num_speakers: int = int(self.meta.get("num_speakers", len(self.speaker_to_id)))
        self.segment_size = int(segment_size)
        self.split = split

        eligible: list[dict[str, Any]] = []
        skipped_short = 0
        with index_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                num_frames = int(row["num_frames"])
                num_phones = int(row.get("num_phones", 1))
                # MAS requires T_frames >= T_phones and training slicing requires >= segment_size.
                if num_frames < self.segment_size or num_phones <= 0 or num_frames < num_phones:
                    skipped_short += 1
                    continue
                eligible.append(row)

        self.skipped_short = skipped_short

        if split == "all" or val_ratio == 0.0 or len(eligible) < 2:
            if split == "val" and (val_ratio == 0.0 or len(eligible) < 2):
                selected: list[dict[str, Any]] = []
            else:
                selected = eligible
        else:
            indices = list(range(len(eligible)))
            random.Random(seed).shuffle(indices)
            n_val = max(1, min(len(eligible) - 1, round(len(eligible) * val_ratio)))
            val_set = set(indices[:n_val])
            if split == "val":
                selected = [row for idx, row in enumerate(eligible) if idx in val_set]
            else:
                selected = [row for idx, row in enumerate(eligible) if idx not in val_set]

        self.rows: list[dict[str, Any]] = selected
        self.lengths: list[int] = [int(row["num_frames"]) for row in selected]
        self._memory_cache: list[dict[str, Any]] | None = None
        if cache_in_memory:
            self._memory_cache = [self._load_item(i) for i in range(len(self.rows))]

    def __len__(self) -> int:
        return len(self.rows)

    def _load_item(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        rel_path = row.get("item_path") or f"items/{row['id']}.pt"
        item_path = self.cache_dir / rel_path
        item = torch.load(str(item_path), map_location="cpu", weights_only=True)
        return {
            "id": str(item.get("id", row["id"])),
            "phone": item["phone_ids"].to(dtype=torch.int64),
            "bert": item["bert"].to(dtype=torch.float32),
            "spec": item["spec"].to(dtype=torch.float32),
            "audio": item["audio"].to(dtype=torch.float32),
            "speaker_id": int(item["speaker_index"]),
            "text": str(item.get("text", row.get("text", ""))),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._memory_cache is not None:
            return self._memory_cache[index]
        return self._load_item(index)


class BucketSampler(Sampler[list[int]]):
    """Length-bucketed batch sampler minimizing padding waste and stabilizing MAS."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        num_buckets: int | None = None,
        drop_last: bool = False,
        seed: int = 1234,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if num_buckets is not None and num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")

        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        n = len(self.lengths)
        if n == 0:
            self.buckets: list[list[int]] = []
        else:
            sorted_indices = sorted(range(n), key=lambda idx: (self.lengths[idx], idx))
            if num_buckets is None:
                k = max(1, min(16, math.ceil(n / max(self.batch_size * 4, 1))))
            else:
                k = max(1, min(int(num_buckets), n))
            buckets: list[list[int]] = []
            for b_idx in range(k):
                start = (b_idx * n) // k
                end = ((b_idx + 1) * n) // k
                if end > start:
                    buckets.append(sorted_indices[start:end])
            self.buckets = buckets

    def set_epoch(self, epoch: int) -> None:
        """Set deterministic epoch counter for within-bucket and batch-order shuffling."""
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        if not self.buckets:
            return []
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        partial_fallback: list[list[int]] = []

        for bucket in self.buckets:
            shuffled = list(bucket)
            rng.shuffle(shuffled)
            for start in range(0, len(shuffled), self.batch_size):
                chunk = shuffled[start : start + self.batch_size]
                if len(chunk) == self.batch_size or not self.drop_last:
                    batches.append(chunk)
                else:
                    partial_fallback.append(chunk)

        if not batches and partial_fallback:
            batches = partial_fallback

        rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        if not self.buckets:
            return 0
        count = 0
        fallback = 0
        for bucket in self.buckets:
            n = len(bucket)
            if self.drop_last:
                full = n // self.batch_size
                count += full
                if n % self.batch_size:
                    fallback += 1
            else:
                count += math.ceil(n / self.batch_size)
        return count if count > 0 else fallback


def collate_speech_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Tensor]:
    """Pad variable-length cached utterances into a training batch dict."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    batch_size = len(batch)
    max_phone = max(int(item["phone"].shape[0]) for item in batch)
    bert_channels = int(batch[0]["bert"].shape[-1])
    spec_bins = int(batch[0]["spec"].shape[0])
    max_spec = max(int(item["spec"].shape[1]) for item in batch)
    max_audio = max(int(item["audio"].shape[-1]) for item in batch)

    phone = torch.zeros((batch_size, max_phone), dtype=torch.int64)
    phone_lengths = torch.zeros((batch_size,), dtype=torch.int64)
    bert = torch.zeros((batch_size, max_phone, bert_channels), dtype=torch.float32)
    spec = torch.zeros((batch_size, spec_bins, max_spec), dtype=torch.float32)
    spec_lengths = torch.zeros((batch_size,), dtype=torch.int64)
    audio = torch.zeros((batch_size, 1, max_audio), dtype=torch.float32)
    speaker_id = torch.zeros((batch_size,), dtype=torch.int64)

    for idx, item in enumerate(batch):
        p = item["phone"].to(dtype=torch.int64)
        b = item["bert"].to(dtype=torch.float32)
        s = item["spec"].to(dtype=torch.float32)
        a = item["audio"].to(dtype=torch.float32)
        if a.ndim == 2:
            a = a.squeeze(0)

        p_len = int(p.shape[0])
        s_len = int(s.shape[1])
        a_len = int(a.shape[0])

        phone[idx, :p_len] = p
        phone_lengths[idx] = p_len
        bert[idx, :p_len] = b
        spec[idx, :, :s_len] = s
        spec_lengths[idx] = s_len
        audio[idx, 0, :a_len] = a
        speaker_id[idx] = int(item["speaker_id"])

    return {
        "phone": phone,
        "phone_lengths": phone_lengths,
        "bert": bert,
        "spec": spec,
        "spec_lengths": spec_lengths,
        "audio": audio,
        "speaker_id": speaker_id,
    }
