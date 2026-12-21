# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# VITS2/GAN training hyperparameters and adversarial update recipe adapted from:
#   BertVITS2pp (MIT License) — Copyright (c) 2026 KdaiP
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Single-GPU AMP VITS2/GAN trainer with EMA, bucketing, finetuning, eval WAV, and export bridge."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import wave
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from kbertvits.model.config import VITSConfig, tiny_24k_config
from kbertvits.model.discriminator import Discriminator
from kbertvits.model.loss import (
    discriminator_hinge_loss,
    discriminator_loss,
    feature_loss,
    generator_hinge_loss,
    generator_loss,
    kl_loss,
    make_mel_loss,
    stft_ola_consistency_loss,
)
from kbertvits.model.model import VITSModel
from kbertvits.model.segment_sampler import sample_segments, slice_segments
from kbertvits.model.spectral import LogMelSpectrogram
from kbertvits.model.vocos import VocosDecoder

from .dataset import (
    BucketSampler,
    CachedSpeechDataset,
    collate_speech_batch,
    vits_config_from_dict,
)
from .manifest import validate_manifest
from .preprocess import run_g2p_batch


@dataclass
class TrainConfig:
    """Hyperparameters for single-GPU VITS2/GAN pretraining and voice fine-tuning."""

    max_steps: int = 100
    batch_size: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 10
    min_lr_ratio: float = 0.01
    max_grad_norm: float = 1000.0
    mel_loss_factor: float = 15.0
    kl_loss_factor: float = 1.0
    duration_loss_factor: float = 1.0
    feature_loss_factor: float = 1.0
    adversarial_loss_factor: float = 1.0
    ola_loss_factor: float = 0.0
    mel_loss_preset: str = "legacy"
    gan_loss: str = "lsgan"
    mrd_mode: str = "complex"
    mrd_loss_coeff: float = 1.0
    mpd_periods: tuple[int, ...] | None = None
    ema_decay: float = 0.999
    vocoder_lr_scale: float = 1.0
    vocoder_only: bool = False
    val_ratio: float = 0.05
    eval_interval: int = 0
    eval_samples: int = 1
    eval_prompts: tuple[str, ...] | None = None
    runtime_dir: str | None = None
    save_interval: int = 50
    keep_last_checkpoints: int = 0
    num_workers: int = 0
    cache_in_memory: bool = False
    device: str = "auto"
    amp: bool = True
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.batch_size < 1 or self.save_interval < 1:
            raise ValueError("max_steps, batch_size, and save_interval must be >= 1")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if self.keep_last_checkpoints < 0:
            raise ValueError(
                f"keep_last_checkpoints must be >= 0, got {self.keep_last_checkpoints}"
            )
        if self.learning_rate <= 0.0 or self.max_grad_norm <= 0.0 or self.vocoder_lr_scale <= 0.0:
            raise ValueError("learning_rate, max_grad_norm, and vocoder_lr_scale must be > 0")
        if self.ola_loss_factor < 0.0 or self.mrd_loss_coeff < 0.0:
            raise ValueError("ola_loss_factor and mrd_loss_coeff must be >= 0")
        if self.mel_loss_preset not in ("legacy", "speech24k", "vocos100"):
            raise ValueError(f"Unsupported mel_loss_preset: {self.mel_loss_preset!r}")
        if self.gan_loss not in ("lsgan", "hinge"):
            raise ValueError(f"Unsupported gan_loss: {self.gan_loss!r}")
        if self.mrd_mode not in ("complex", "magnitude"):
            raise ValueError(f"Unsupported mrd_mode: {self.mrd_mode!r}")
        if self.warmup_steps < 0 or self.eval_interval < 0 or self.eval_samples < 0:
            raise ValueError("warmup_steps, eval_interval, and eval_samples must be >= 0")
        if not (0.0 < self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in (0, 1], got {self.min_lr_ratio}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if not (0.0 <= self.val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in [0, 1), got {self.val_ratio}")
        if self.eval_prompts is not None:
            if isinstance(self.eval_prompts, str):
                raise TypeError("eval_prompts must be a sequence of strings, not a single str")
            cleaned = tuple(str(p).strip() for p in self.eval_prompts if str(p).strip())
            self.eval_prompts = cleaned or None
        if self.runtime_dir is not None:
            self.runtime_dir = str(self.runtime_dir)


@dataclass(frozen=True)
class TrainSummary:
    """Structured summary returned after single-GPU training or fine-tuning."""

    steps_completed: int
    device: str
    amp_dtype: str | None
    train_items: int
    val_items: int
    num_speakers: int
    final_g_loss: float
    final_d_loss: float
    final_mel_loss: float
    final_kl_loss: float
    final_duration_loss: float
    val_mel_l1: float | None
    eval_wavs: list[str]
    latest_checkpoint: str
    speakers_path: str
    output_dir: str


class ModelEMA:
    """Lightweight exponential moving average shadow tracker for generator weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999, *, warmup: bool = True) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0.0, 1.0), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {
            name: tensor.detach().clone().float() if tensor.is_floating_point() else tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = self.effective_decay()
        for name, tensor in model.state_dict().items():
            target = self.shadow[name]
            src = tensor.detach().to(device=target.device, dtype=target.dtype)
            if target.is_floating_point():
                target.mul_(eff_decay).add_(src, alpha=1.0 - eff_decay)
            else:
                target.copy_(src)

    @torch.no_grad()
    def sync_from(self, model: nn.Module) -> None:
        """Reset shadow weights directly to ``model`` (used after loading finetune weights)."""
        self.num_updates = 0
        for name, tensor in model.state_dict().items():
            target = self.shadow[name]
            target.copy_(tensor.detach().to(device=target.device, dtype=target.dtype))

    def state_dict(self) -> dict[str, Tensor]:
        return {name: tensor.detach().cpu().clone() for name, tensor in self.shadow.items()}

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        for name, target in self.shadow.items():
            if name in state:
                target.copy_(state[name].to(device=target.device, dtype=target.dtype))

    @torch.no_grad()
    def apply_to(self, target_model: nn.Module) -> None:
        ref_state = target_model.state_dict()
        loaded = {
            name: self.shadow[name].to(device=ref.device, dtype=ref.dtype)
            for name, ref in ref_state.items()
        }
        target_model.load_state_dict(loaded, strict=True)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_amp(
    device: torch.device, amp: bool
) -> tuple[bool, torch.dtype | None, str | None, torch.amp.GradScaler | None, torch.amp.GradScaler | None]:
    if not amp or device.type != "cuda":
        return False, None, None, None, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, "bfloat16", None, None
    return (
        True,
        torch.float16,
        "float16",
        torch.amp.GradScaler("cuda"),
        torch.amp.GradScaler("cuda"),
    )


def _build_generator_optimizer(
    model: VITSModel,
    *,
    learning_rate: float,
    weight_decay: float,
    vocoder_lr_scale: float,
) -> torch.optim.AdamW:
    base_params = [
        p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("dec.")
    ]
    vocoder_params = [
        p for name, p in model.named_parameters() if p.requires_grad and name.startswith("dec.")
    ]
    params: list[dict[str, Any]] = []
    if base_params:
        params.append({"name": "base", "params": base_params, "lr": learning_rate})
    if vocoder_params:
        params.append(
            {"name": "vocoder", "params": vocoder_params, "lr": learning_rate * vocoder_lr_scale}
        )
    if not params:
        raise ValueError("Generator has no trainable parameters")
    return torch.optim.AdamW(params, lr=learning_rate, betas=(0.8, 0.99), weight_decay=weight_decay)


def _optimizer_step(
    loss: Tensor,
    optimizer: torch.optim.Optimizer,
    parameters: Iterable[nn.Parameter],
    *,
    max_grad_norm: float,
    scaler: torch.amp.GradScaler | None,
) -> None:
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        optimizer.step()


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def _multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, max_steps - warmup_steps - 1)
        progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _multiplier)


def _load_finetune_weights(generator: VITSModel, ckpt: dict[str, Any]) -> None:
    """Load compatible weights from a base checkpoint, safely adapting speaker embedding rows."""
    src_state: dict[str, Tensor] = ckpt.get("ema_generator") or ckpt["generator"]
    dst_state = generator.state_dict()
    src_vtype = (
        ckpt.get("model_config", {}).get("generator", {}).get("vocoder_type", "oobleck")
        if isinstance(ckpt.get("model_config"), dict)
        else "oobleck"
    )
    dst_vtype = getattr(generator.config.generator, "vocoder_type", "oobleck")
    skip_vocoder = src_vtype != dst_vtype
    merged: dict[str, Tensor] = {}

    for key, dst_tensor in dst_state.items():
        if skip_vocoder and key.startswith("dec."):
            merged[key] = dst_tensor
            continue
        if key not in src_state:
            merged[key] = dst_tensor
            continue
        src_tensor = src_state[key].to(device=dst_tensor.device, dtype=dst_tensor.dtype)
        if src_tensor.shape == dst_tensor.shape:
            merged[key] = src_tensor
        elif (
            key == "speaker_encoder.embedding.weight"
            and src_tensor.ndim == 2
            and dst_tensor.ndim == 2
            and src_tensor.shape[1] == dst_tensor.shape[1]
        ):
            updated = dst_tensor.clone()
            n_copy = min(int(src_tensor.shape[0]), int(dst_tensor.shape[0]))
            updated[:n_copy].copy_(src_tensor[:n_copy])
            if dst_tensor.shape[0] > n_copy and src_tensor.shape[0] > 0:
                updated[n_copy:].copy_(src_tensor.mean(dim=0, keepdim=True))
            merged[key] = updated
        else:
            merged[key] = dst_tensor

    generator.load_state_dict(merged, strict=True)


def _extract_speaker_embeddings(
    state_dict: dict[str, Tensor],
    speaker_to_id: dict[str, int] | None,
) -> dict[str, list[float]]:
    weight = state_dict["speaker_encoder.embedding.weight"].detach().cpu().float()
    if speaker_to_id:
        ordered = sorted(speaker_to_id.items(), key=lambda kv: int(kv[1]))
        return {
            str(name): [float(v) for v in weight[int(idx)].tolist()]
            for name, idx in ordered
            if 0 <= int(idx) < weight.shape[0]
        }
    if weight.shape[0] == 1:
        return {"default": [float(v) for v in weight[0].tolist()]}
    return {
        f"speaker_{idx}": [float(v) for v in weight[idx].tolist()]
        for idx in range(int(weight.shape[0]))
    }


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono 16-bit PCM WAV using pure stdlib ``wave`` (zero FFmpeg)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, target_path)


def _save_checkpoint_and_speakers(
    *,
    output_dir: Path,
    step: int,
    generator: VITSModel,
    ema: ModelEMA | None,
    discriminator: Discriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g: torch.optim.lr_scheduler.LRScheduler,
    sched_d: torch.optim.lr_scheduler.LRScheduler,
    scaler_g: torch.amp.GradScaler | None,
    scaler_d: torch.amp.GradScaler | None,
    model_config: VITSConfig,
    speaker_to_id: dict[str, int],
    train_config: TrainConfig,
) -> tuple[Path, Path]:
    gen_state = {k: v.detach().cpu() for k, v in generator.state_dict().items()}
    ema_state = ema.state_dict() if ema is not None else None
    disc_state = {k: v.detach().cpu() for k, v in discriminator.state_dict().items()}

    payload = {
        "generator": gen_state,
        "ema_generator": ema_state,
        "ema_num_updates": int(ema.num_updates) if ema is not None else 0,
        "discriminator": disc_state,
        "optimizers": {
            "generator": opt_g.state_dict(),
            "discriminator": opt_d.state_dict(),
        },
        "schedulers": {
            "generator": sched_g.state_dict(),
            "discriminator": sched_d.state_dict(),
        },
        "grad_scalers": {
            "generator": scaler_g.state_dict() if scaler_g is not None else None,
            "discriminator": scaler_d.state_dict() if scaler_d is not None else None,
        },
        "step": int(step),
        "model_config": asdict(model_config),
        "speaker_to_id": dict(speaker_to_id),
        "train_config": asdict(train_config),
    }

    step_ckpt = output_dir / f"checkpoint_step_{step}.pt"
    latest_ckpt = output_dir / "checkpoint_latest.pt"
    _atomic_torch_save(payload, step_ckpt)
    _atomic_torch_save(payload, latest_ckpt)

    if train_config.keep_last_checkpoints > 0:
        step_ckpts = sorted(
            (
                (int(p.stem.removeprefix("checkpoint_step_")), p)
                for p in output_dir.glob("checkpoint_step_*.pt")
                if p.stem.removeprefix("checkpoint_step_").isdigit()
            ),
            key=lambda item: item[0],
        )
        for _, old_ckpt in step_ckpts[: -train_config.keep_last_checkpoints]:
            old_ckpt.unlink(missing_ok=True)

    speaker_source = ema_state if ema_state is not None else gen_state
    speakers_map = _extract_speaker_embeddings(speaker_source, speaker_to_id)
    speakers_path = output_dir / "speakers.json"
    speakers_path.write_text(
        json.dumps(speakers_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return latest_ckpt, speakers_path


@torch.no_grad()
def _run_validation_and_eval_wavs(
    *,
    generator: VITSModel,
    ema: ModelEMA | None,
    val_dataset: CachedSpeechDataset,
    train_dataset: CachedSpeechDataset,
    mel_transform: LogMelSpectrogram,
    model_config: VITSConfig,
    device: torch.device,
    output_dir: Path,
    step: int,
    eval_samples: int,
    prompt_phones: Sequence[tuple[int, list[int]]] | None = None,
) -> tuple[float | None, list[str]]:
    """Compute held-out Log-Mel L1 and synthesize deterministic eval WAVs using EMA weights."""
    orig_state: dict[str, Tensor] | None = None
    was_training = generator.training
    if ema is not None:
        orig_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
        ema.apply_to(generator)
    generator.eval()

    hop_length = int(model_config.mel.hop_length)
    segment_size = int(model_config.segment_size)
    sample_rate = int(model_config.mel.sample_rate)

    val_mel_l1: float | None = None
    eval_wavs: list[str] = []

    try:
        if len(val_dataset) > 0:
            losses: list[float] = []
            for idx in range(len(val_dataset)):
                item = val_dataset[idx]
                spec = item["spec"].unsqueeze(0).to(device)
                spec_len = torch.tensor([spec.shape[-1]], dtype=torch.int64, device=device)
                speaker_id = torch.tensor([item["speaker_id"]], dtype=torch.int64, device=device)
                audio = item["audio"].view(1, 1, -1).to(device)

                g = generator.speaker_encoder.inference(speaker_id=speaker_id)
                z, _, _, _ = generator.enc_q(spec, spec_len, g)
                max_start = max(0, int(spec.shape[-1]) - segment_size)
                start_frame = torch.tensor([max_start // 2], dtype=torch.int64, device=device)
                z_slice = slice_segments(z, start_frame, segment_size)
                y_hat = generator.dec(z_slice, g)
                y_real = slice_segments(audio, start_frame * hop_length, segment_size * hop_length)
                mel_real = mel_transform(y_real.float())
                mel_hat = mel_transform(y_hat.float())
                losses.append(float(F.l1_loss(mel_hat, mel_real).item()))
            if losses:
                val_mel_l1 = float(sum(losses) / len(losses))

        if prompt_phones:
            bert_channels = int(model_config.text_encoder.bert_channels)
            for prompt_idx, phone_ids in prompt_phones:
                if not phone_ids:
                    continue
                phone = torch.tensor([phone_ids], dtype=torch.int64, device=device)
                phone_lengths = torch.tensor([len(phone_ids)], dtype=torch.int64, device=device)
                bert = torch.zeros((1, len(phone_ids), bert_channels), dtype=torch.float32, device=device)
                speaker_id = torch.zeros((1,), dtype=torch.int64, device=device)

                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(1234 + prompt_idx)
                    audio_hat, _, _, _ = generator.infer(
                        phone,
                        phone_lengths,
                        bert,
                        speaker_id,
                        noise_scale=0.667,
                        length_scale=1.0,
                        noise_scale_w=0.8,
                        sdp_ratio=0.5,
                    )
                wav_np = audio_hat.squeeze().detach().cpu().float().numpy()
                wav_path = output_dir / "eval" / f"step_{step}_prompt_{prompt_idx}.wav"
                _write_pcm16_wav(wav_path, wav_np, sample_rate)
                eval_wavs.append(str(wav_path))
        else:
            wav_source = val_dataset if len(val_dataset) > 0 else train_dataset
            n_samples = min(int(eval_samples), len(wav_source))
            for idx in range(n_samples):
                item = wav_source[idx]
                phone = item["phone"].unsqueeze(0).to(device)
                phone_lengths = torch.tensor([phone.shape[1]], dtype=torch.int64, device=device)
                bert = item["bert"].unsqueeze(0).to(device)
                speaker_id = torch.tensor([item["speaker_id"]], dtype=torch.int64, device=device)

                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(1234 + idx)
                    audio_hat, _, _, _ = generator.infer(
                        phone,
                        phone_lengths,
                        bert,
                        speaker_id,
                        noise_scale=0.667,
                        length_scale=1.0,
                        noise_scale_w=0.8,
                        sdp_ratio=0.5,
                    )
                wav_np = audio_hat.squeeze().detach().cpu().float().numpy()
                wav_path = output_dir / "eval" / f"step_{step}_{item['id']}.wav"
                _write_pcm16_wav(wav_path, wav_np, sample_rate)
                eval_wavs.append(str(wav_path))
    finally:
        if orig_state is not None:
            generator.load_state_dict(orig_state, strict=True)
        generator.train(was_training)

    return val_mel_l1, eval_wavs


def train_model(
    cache_dir: str | Path,
    output_dir: str | Path,
    *,
    config: VITSConfig | None = None,
    max_steps: int = 100,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 10,
    min_lr_ratio: float = 0.01,
    max_grad_norm: float = 1000.0,
    mel_loss_factor: float = 15.0,
    kl_loss_factor: float = 1.0,
    duration_loss_factor: float = 1.0,
    feature_loss_factor: float = 1.0,
    adversarial_loss_factor: float = 1.0,
    ola_loss_factor: float = 0.0,
    mel_loss_preset: str = "legacy",
    gan_loss: str = "lsgan",
    mrd_mode: str = "complex",
    mrd_loss_coeff: float = 1.0,
    mpd_periods: Sequence[int] | None = None,
    ema_decay: float = 0.999,
    vocoder_lr_scale: float = 1.0,
    vocoder_only: bool = False,
    val_ratio: float = 0.05,
    eval_interval: int = 0,
    eval_samples: int = 1,
    eval_prompts: Sequence[str] | None = None,
    runtime_dir: str | Path | None = None,
    save_interval: int = 50,
    keep_last_checkpoints: int = 0,
    num_workers: int = 0,
    cache_in_memory: bool = False,
    generator_activation: str | None = None,
    vocoder_type: str | None = None,
    vocoder_channels: int | None = None,
    vocos_dim: int | None = None,
    vocos_layers: int | None = None,
    flow_n_layers: int | None = None,
    segment_size: int | None = None,
    resume_from: str | Path | None = None,
    finetune_from: str | Path | None = None,
    device: str = "auto",
    amp: bool = True,
    seed: int = 1234,
) -> TrainSummary:
    """Train or fine-tune a KBertViTs model on a single GPU (BF16/FP16 AMP) or CPU."""
    if resume_from is not None and finetune_from is not None:
        raise ValueError("Cannot specify both resume_from and finetune_from simultaneously")

    train_cfg = TrainConfig(
        max_steps=max_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        max_grad_norm=max_grad_norm,
        mel_loss_factor=mel_loss_factor,
        kl_loss_factor=kl_loss_factor,
        duration_loss_factor=duration_loss_factor,
        feature_loss_factor=feature_loss_factor,
        adversarial_loss_factor=adversarial_loss_factor,
        ola_loss_factor=ola_loss_factor,
        mel_loss_preset=mel_loss_preset,
        gan_loss=gan_loss,
        mrd_mode=mrd_mode,
        mrd_loss_coeff=mrd_loss_coeff,
        mpd_periods=tuple(int(p) for p in mpd_periods) if mpd_periods is not None else None,
        ema_decay=ema_decay,
        vocoder_lr_scale=vocoder_lr_scale,
        vocoder_only=vocoder_only,
        val_ratio=val_ratio,
        eval_interval=eval_interval,
        eval_samples=eval_samples,
        eval_prompts=tuple(eval_prompts) if eval_prompts is not None and not isinstance(eval_prompts, str) else eval_prompts,  # type: ignore[arg-type]
        runtime_dir=str(runtime_dir) if runtime_dir is not None else None,
        save_interval=save_interval,
        keep_last_checkpoints=keep_last_checkpoints,
        num_workers=num_workers,
        cache_in_memory=cache_in_memory,
        device=device,
        amp=amp,
        seed=seed,
    )

    cache_path = Path(cache_dir)
    validate_manifest(cache_path / "index.jsonl", check_audio_exists=False)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta_path = cache_path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Cache meta.json not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ckpt: dict[str, Any] | None = None
    if resume_from is not None:
        ckpt_path = Path(resume_from)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    elif finetune_from is not None:
        ckpt_path = Path(finetune_from)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Finetune checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    # Resolve VITSConfig from explicit arg, checkpoint, or cache meta.json.
    if resume_from is not None and ckpt is not None and "model_config" in ckpt:
        model_cfg = vits_config_from_dict(ckpt["model_config"])
    elif config is not None:
        model_cfg = copy.deepcopy(config)
    elif finetune_from is not None and ckpt is not None and "model_config" in ckpt:
        model_cfg = vits_config_from_dict(ckpt["model_config"])
    elif "config" in meta:
        model_cfg = vits_config_from_dict(meta["config"])
    else:
        model_cfg = tiny_24k_config()

    if generator_activation is not None:
        model_cfg.generator.activation = str(generator_activation)
    if vocoder_type is not None:
        model_cfg.generator.vocoder_type = str(vocoder_type)
    if vocoder_channels is not None:
        if int(vocoder_channels) < 1:
            raise ValueError(f"vocoder_channels must be >= 1, got {vocoder_channels}")
        model_cfg.generator.channels = int(vocoder_channels)
    if vocos_dim is not None:
        if int(vocos_dim) < 1:
            raise ValueError(f"vocos_dim must be >= 1, got {vocos_dim}")
        model_cfg.generator.vocos_dim = int(vocos_dim)
        model_cfg.generator.vocos_intermediate_dim = int(vocos_dim) * 3
    if vocos_layers is not None:
        if int(vocos_layers) < 1:
            raise ValueError(f"vocos_layers must be >= 1, got {vocos_layers}")
        model_cfg.generator.vocos_num_layers = int(vocos_layers)
    if flow_n_layers is not None:
        if int(flow_n_layers) < 1:
            raise ValueError(f"flow_n_layers must be >= 1, got {flow_n_layers}")
        model_cfg.flow.n_layers = int(flow_n_layers)
    if segment_size is not None:
        if int(segment_size) < 1:
            raise ValueError(f"segment_size must be >= 1, got {segment_size}")
        model_cfg.segment_size = int(segment_size)

    train_dataset = CachedSpeechDataset(
        cache_path,
        segment_size=model_cfg.segment_size,
        val_ratio=train_cfg.val_ratio,
        split="train",
        seed=train_cfg.seed,
        cache_in_memory=train_cfg.cache_in_memory,
    )
    val_dataset = CachedSpeechDataset(
        cache_path,
        segment_size=model_cfg.segment_size,
        val_ratio=train_cfg.val_ratio,
        split="val",
        seed=train_cfg.seed,
        cache_in_memory=train_cfg.cache_in_memory,
    )
    if len(train_dataset) == 0:
        raise ValueError(
            f"No eligible training items in '{cache_path}' for segment_size={model_cfg.segment_size}"
        )

    num_speakers = max(1, train_dataset.num_speakers)
    if resume_from is not None and model_cfg.speaker_encoder.num_speakers != num_speakers:
        raise ValueError(
            f"Resume speaker count mismatch: checkpoint has {model_cfg.speaker_encoder.num_speakers}, "
            f"dataset has {num_speakers}"
        )
    model_cfg.speaker_encoder.num_speakers = num_speakers
    if finetune_from is not None:
        # Disable MAS exploration noise when fine-tuning from a converged base checkpoint.
        model_cfg.aligner_noise_scale_initial = 0.0
    model_cfg.resolve_dimensions()

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    target_device = _resolve_device(train_cfg.device)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.set_float32_matmul_precision("high")

    amp_enabled, amp_dtype, amp_dtype_name, scaler_g, scaler_d = _resolve_amp(
        target_device, train_cfg.amp
    )

    generator = VITSModel(model_cfg).to(target_device)
    if train_cfg.vocoder_only:
        for name, param in generator.named_parameters():
            param.requires_grad_(name.startswith("dec."))
    mrd_fft_sizes = (
        (512, 1024, 2048)
        if train_cfg.mrd_mode == "magnitude"
        else (
            (256, 512, 1024, 2048)
            if model_cfg.generator.vocoder_type == "vocos"
            else (2048, 1024, 512)
        )
    )
    resolved_mpd_periods = (
        train_cfg.mpd_periods
        if train_cfg.mpd_periods is not None
        else (2, 3, 5, 7, 11, 17, 23, 37)
    )
    discriminator = Discriminator(
        periods=resolved_mpd_periods,
        fft_sizes=mrd_fft_sizes,
        mrd_mode=train_cfg.mrd_mode,
    ).to(target_device)
    use_weighted_disc = (
        train_cfg.mrd_mode == "magnitude"
        or train_cfg.gan_loss == "hinge"
        or train_cfg.mrd_loss_coeff != 1.0
    )
    disc_weights: list[float] | None = (
        [1.0] * discriminator.num_mpd + [float(train_cfg.mrd_loss_coeff)] * discriminator.num_mrd
        if use_weighted_disc
        else None
    )
    mel_loss_fn = make_mel_loss(
        sample_rate=model_cfg.mel.sample_rate,
        preset=train_cfg.mel_loss_preset,
    ).to(target_device)
    val_mel_transform = LogMelSpectrogram(model_cfg.mel).to(target_device)
    vocos_head = (
        generator.dec.vocoder.head
        if isinstance(generator.dec.vocoder, VocosDecoder)
        else None
    )
    track_ola = vocos_head is not None and train_cfg.ola_loss_factor > 0.0
    if vocos_head is not None:
        vocos_head._track_stft = track_ola

    opt_g = _build_generator_optimizer(
        generator,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        vocoder_lr_scale=train_cfg.vocoder_lr_scale,
    )
    opt_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=train_cfg.learning_rate,
        betas=(0.8, 0.99),
        weight_decay=train_cfg.weight_decay,
    )
    sched_g = _make_warmup_cosine_scheduler(
        opt_g,
        warmup_steps=train_cfg.warmup_steps,
        max_steps=train_cfg.max_steps,
        min_lr_ratio=train_cfg.min_lr_ratio,
    )
    sched_d = _make_warmup_cosine_scheduler(
        opt_d,
        warmup_steps=train_cfg.warmup_steps,
        max_steps=train_cfg.max_steps,
        min_lr_ratio=train_cfg.min_lr_ratio,
    )

    ema: ModelEMA | None = (
        ModelEMA(generator, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0.0 else None
    )
    step = 0

    if resume_from is not None and ckpt is not None:
        step = int(ckpt["step"])
        if step >= train_cfg.max_steps:
            raise ValueError(
                f"Resume checkpoint is already at step {step} >= max_steps ({train_cfg.max_steps})"
            )
        generator.load_state_dict(ckpt["generator"], strict=True)
        if ema is not None and ckpt.get("ema_generator") is not None:
            ema.load_state_dict(ckpt["ema_generator"])
            ema.num_updates = int(ckpt.get("ema_num_updates", step))
        if ckpt.get("discriminator") is not None:
            discriminator.load_state_dict(ckpt["discriminator"], strict=True)

        opt_state = ckpt.get("optimizers")
        if isinstance(opt_state, dict):
            opt_g.load_state_dict(opt_state["generator"])
            opt_d.load_state_dict(opt_state["discriminator"])
        sched_state = ckpt.get("schedulers")
        if isinstance(sched_state, dict):
            sched_g.load_state_dict(sched_state["generator"])
            sched_d.load_state_dict(sched_state["discriminator"])
        # Re-sync generator base LRs so resuming with a modified vocoder_lr_scale takes effect cleanly.
        sched_g.base_lrs = [
            (
                train_cfg.learning_rate * train_cfg.vocoder_lr_scale
                if group.get("name") == "vocoder"
                else train_cfg.learning_rate
            )
            for group in opt_g.param_groups
        ]
        synced_lrs = [
            base_lr * lmbda(sched_g.last_epoch)
            for base_lr, lmbda in zip(sched_g.base_lrs, sched_g.lr_lambdas, strict=True)
        ]
        for group, base_lr, lr_val in zip(
            opt_g.param_groups, sched_g.base_lrs, synced_lrs, strict=True
        ):
            group["initial_lr"] = base_lr
            group["lr"] = lr_val
        sched_g._last_lr = synced_lrs
        scaler_state = ckpt.get("grad_scalers")
        if isinstance(scaler_state, dict):
            if scaler_g is not None and isinstance(scaler_state.get("generator"), dict):
                scaler_g.load_state_dict(scaler_state["generator"])
            if scaler_d is not None and isinstance(scaler_state.get("discriminator"), dict):
                scaler_d.load_state_dict(scaler_state["discriminator"])
    elif finetune_from is not None and ckpt is not None:
        _load_finetune_weights(generator, ckpt)
        if ckpt.get("discriminator") is not None:
            disc_src = ckpt["discriminator"]
            disc_dst = discriminator.state_dict()
            if set(disc_src.keys()) == set(disc_dst.keys()) and all(
                disc_src[k].shape == disc_dst[k].shape for k in disc_dst
            ):
                discriminator.load_state_dict(disc_src, strict=True)
        if ema is not None:
            ema = ModelEMA(generator, decay=train_cfg.ema_decay)
        step = 0

    sampler = BucketSampler(
        train_dataset.lengths,
        batch_size=train_cfg.batch_size,
        drop_last=False,
        seed=train_cfg.seed,
    )
    loader_workers = 0 if train_cfg.cache_in_memory else train_cfg.num_workers
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        collate_fn=collate_speech_batch,
        num_workers=loader_workers,
        persistent_workers=loader_workers > 0,
        pin_memory=target_device.type == "cuda",
    )

    prompt_phones: list[tuple[int, list[int]]] | None = None
    if train_cfg.eval_interval > 0 and train_cfg.eval_prompts:
        prompt_records = [
            SimpleNamespace(id=f"prompt_{idx}", text=prompt)
            for idx, prompt in enumerate(train_cfg.eval_prompts)
        ]
        g2p_prompts = run_g2p_batch(prompt_records, runtime_dir=train_cfg.runtime_dir)
        prompt_phones = [
            (idx, [int(p) for p in g2p_prompts[f"prompt_{idx}"].get("phoneIds", [])])
            for idx in range(len(train_cfg.eval_prompts))
        ]

    hop_length = int(model_cfg.mel.hop_length)
    segment_size = int(model_cfg.segment_size)
    last_metrics = {
        "g_total": 0.0,
        "d_total": 0.0,
        "mel": 0.0,
        "kl": 0.0,
        "duration": 0.0,
    }
    val_mel_l1: float | None = None
    eval_wavs: list[str] = []
    latest_ckpt = out_path / "checkpoint_latest.pt"
    speakers_path = out_path / "speakers.json"

    if train_cfg.vocoder_only:
        generator.eval()
        generator.dec.train()
    else:
        generator.train()
    discriminator.train()
    trainable_g_params = [p for p in generator.parameters() if p.requires_grad]
    epoch = 0

    while step < train_cfg.max_steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for raw_batch in loader:
            batch = {
                k: v.to(target_device, non_blocking=target_device.type == "cuda")
                for k, v in raw_batch.items()
            }

            if train_cfg.vocoder_only:
                with torch.no_grad():
                    g = generator.speaker_encoder.inference(speaker_id=batch["speaker_id"])
                    z, _, _, _ = generator.enc_q(batch["spec"], batch["spec_lengths"], g)
                    z_slice, ids_slice, _ = sample_segments(
                        z, batch["spec_lengths"], segment_size
                    )
                with torch.amp.autocast(
                    device_type=target_device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    audio_hat = generator.dec(z_slice, g)
                y_real = slice_segments(
                    batch["audio"], ids_slice * hop_length, segment_size * hop_length
                )
                l_length = torch.zeros((), device=target_device)
                spec_mask = None
                latent = None
            else:
                with torch.amp.autocast(
                    device_type=target_device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    audio_hat, l_length, _, ids_slice, _, spec_mask, latent = generator(
                        batch["phone"],
                        batch["phone_lengths"],
                        batch["bert"],
                        batch["spec"],
                        batch["spec_lengths"],
                        batch["speaker_id"],
                        global_step=step,
                    )
                    y_real = slice_segments(
                        batch["audio"], ids_slice * hop_length, segment_size * hop_length
                    )
            if audio_hat.shape != y_real.shape:
                raise ValueError(
                    f"Generator/audio segment mismatch: {tuple(audio_hat.shape)} != {tuple(y_real.shape)}"
                )

            # 1. Discriminator update
            spec_ri_pred = vocos_head.pop_last_stft_ri() if vocos_head is not None else None
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=target_device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                y_d_r, y_d_g, _, _ = discriminator(y_real, audio_hat.detach())
                if train_cfg.gan_loss == "hinge":
                    loss_d, _, _ = discriminator_hinge_loss(y_d_r, y_d_g, weights=disc_weights)
                else:
                    loss_d, _, _ = discriminator_loss(y_d_r, y_d_g, weights=disc_weights)

            _optimizer_step(
                loss_d,
                opt_d,
                discriminator.parameters(),
                max_grad_norm=train_cfg.max_grad_norm,
                scaler=scaler_d,
            )

            # 2. Generator update
            opt_g.zero_grad(set_to_none=True)
            discriminator.requires_grad_(False)
            try:
                with torch.amp.autocast(
                    device_type=target_device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    _, y_d_g_for_g, fmap_r, fmap_g = discriminator(y_real, audio_hat)
                    if train_cfg.gan_loss == "hinge":
                        loss_adv, _ = generator_hinge_loss(y_d_g_for_g, weights=disc_weights)
                    else:
                        loss_adv, _ = generator_loss(y_d_g_for_g, weights=disc_weights)
                    loss_fm = feature_loss(
                        fmap_r,
                        fmap_g,
                        weights=disc_weights,
                        normalize_per_disc=use_weighted_disc,
                    )

                with torch.amp.autocast(device_type=target_device.type, enabled=False):
                    loss_mel = mel_loss_fn(y_real.float(), audio_hat.float())
                    if track_ola and spec_ri_pred is not None and vocos_head is not None:
                        loss_ola = stft_ola_consistency_loss(
                            audio_hat.float(),
                            spec_ri_pred,
                            n_fft=vocos_head.n_fft,
                            hop_length=vocos_head.hop_length,
                        )
                    else:
                        loss_ola = torch.zeros((), device=target_device)
                    if train_cfg.vocoder_only:
                        loss_kl = torch.zeros((), device=target_device)
                        loss_dur = torch.zeros((), device=target_device)
                        loss_g = (
                            train_cfg.adversarial_loss_factor * loss_adv.float()
                            + train_cfg.feature_loss_factor * loss_fm.float()
                            + train_cfg.mel_loss_factor * loss_mel
                            + train_cfg.ola_loss_factor * loss_ola
                        )
                    else:
                        assert latent is not None and spec_mask is not None
                        _, z_p, m_p, logs_p, _, logs_q = latent
                        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, spec_mask)
                        loss_dur = l_length.float().sum()
                        loss_g = (
                            train_cfg.adversarial_loss_factor * loss_adv.float()
                            + train_cfg.feature_loss_factor * loss_fm.float()
                            + train_cfg.mel_loss_factor * loss_mel
                            + train_cfg.ola_loss_factor * loss_ola
                            + train_cfg.kl_loss_factor * loss_kl
                            + train_cfg.duration_loss_factor * loss_dur
                        )

                _optimizer_step(
                    loss_g,
                    opt_g,
                    trainable_g_params,
                    max_grad_norm=train_cfg.max_grad_norm,
                    scaler=scaler_g,
                )
            finally:
                discriminator.requires_grad_(True)

            sched_d.step()
            sched_g.step()
            if ema is not None:
                ema.update(generator)

            step += 1
            last_metrics = {
                "g_total": float(loss_g.detach().item()),
                "d_total": float(loss_d.detach().item()),
                "mel": float(loss_mel.detach().item()),
                "adv": float(loss_adv.detach().item()),
                "fm": float(loss_fm.detach().item()),
                "ola": float(loss_ola.detach().item()),
                "kl": float(loss_kl.detach().item()),
                "duration": float(loss_dur.detach().item()),
            }
            if step == 1 or step % 100 == 0 or step == train_cfg.max_steps:
                with (out_path / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps({"step": step, "lr": float(opt_g.param_groups[0]["lr"]), **last_metrics})
                        + "\n"
                    )

            if train_cfg.eval_interval > 0 and (
                step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps
            ):
                val_mel_l1, eval_wavs = _run_validation_and_eval_wavs(
                    generator=generator,
                    ema=ema,
                    val_dataset=val_dataset,
                    train_dataset=train_dataset,
                    mel_transform=val_mel_transform,
                    model_config=model_cfg,
                    device=target_device,
                    output_dir=out_path,
                    step=step,
                    eval_samples=train_cfg.eval_samples,
                    prompt_phones=prompt_phones,
                )
                if train_cfg.vocoder_only:
                    generator.eval()
                    generator.dec.train()

            if step % train_cfg.save_interval == 0 or step == train_cfg.max_steps:
                latest_ckpt, speakers_path = _save_checkpoint_and_speakers(
                    output_dir=out_path,
                    step=step,
                    generator=generator,
                    ema=ema,
                    discriminator=discriminator,
                    opt_g=opt_g,
                    opt_d=opt_d,
                    sched_g=sched_g,
                    sched_d=sched_d,
                    scaler_g=scaler_g,
                    scaler_d=scaler_d,
                    model_config=model_cfg,
                    speaker_to_id=train_dataset.speaker_to_id,
                    train_config=train_cfg,
                )

            if step >= train_cfg.max_steps:
                break

    return TrainSummary(
        steps_completed=step,
        device=str(target_device),
        amp_dtype=amp_dtype_name,
        train_items=len(train_dataset),
        val_items=len(val_dataset),
        num_speakers=num_speakers,
        final_g_loss=last_metrics["g_total"],
        final_d_loss=last_metrics["d_total"],
        final_mel_loss=last_metrics["mel"],
        final_kl_loss=last_metrics["kl"],
        final_duration_loss=last_metrics["duration"],
        val_mel_l1=val_mel_l1,
        eval_wavs=eval_wavs,
        latest_checkpoint=str(latest_ckpt),
        speakers_path=str(speakers_path),
        output_dir=str(out_path),
    )


def load_checkpoint_for_export(
    checkpoint_path: str | Path,
    *,
    use_ema: bool = True,
) -> tuple[VITSModel, dict[str, list[float]]]:
    """Load a training checkpoint into an eval-mode :class:`VITSModel` + speakers map for ONNX export."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "generator" not in ckpt:
        raise ValueError(f"Invalid KBertViTs training checkpoint: {ckpt_file}")

    model_cfg = vits_config_from_dict(ckpt.get("model_config"))
    model = VITSModel(model_cfg)

    state_dict = (
        ckpt["ema_generator"]
        if use_ema and ckpt.get("ema_generator") is not None
        else ckpt["generator"]
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    speakers = _extract_speaker_embeddings(model.state_dict(), ckpt.get("speaker_to_id"))
    return model, speakers
