# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Preprocess and single-GPU AMP trainer for KBertViTs v3 OT-CFM + CosyVoice3 HiFTNet."""

from __future__ import annotations

import copy
import json
import random
import time
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from kbertvits.model.cfm import CFMAcousticModel, CFMConfig, cfm_config_from_dict
from kbertvits.model.hift import cosyvoice3_mel_config, load_cosyvoice3_hift
from kbertvits.model.spectral import LogMelSpectrogram

from .dataset import BucketSampler
from .manifest import resolve_audio_path, validate_manifest
from .preprocess import (
    _compute_bert_features_batch,
    _resolve_bert_backend,
    _validate_safe_item_id,
    load_audio_mono,
    normalize_loudness,
    run_g2p_batch,
    trim_leading_trailing_silence,
)
from .trainer import (
    ModelEMA,
    _make_warmup_cosine_scheduler,
    _optimizer_step,
    _resolve_amp,
    _resolve_device,
)


@dataclass(frozen=True)
class CFMPreprocessSummary:
    cache_dir: str
    total_records: int
    kept_records: int
    skipped_records: int
    num_speakers: int
    sample_rate: int
    hop_length: int
    n_mels: int
    mel_mean: float
    mel_std: float


def preprocess_cfm_dataset(
    manifest_path: str | Path,
    cache_dir: str | Path,
    *,
    bert_model_or_path: Any = None,
    runtime_dir: str | Path | None = None,
    trim_silence: bool = True,
    target_dbfs: float = -20.0,
    min_frames: int = 16,
    max_frames: int = 1000,
    device: str = "auto",
    bert_batch_size: int = 64,
    g2p_timeout_sec: float = 300.0,
) -> CFMPreprocessSummary:
    """Validate manifest, run single-source JS G2P + ModernBERT, and cache 50 Hz 80-Mel tensors."""
    m_path = Path(manifest_path)
    summary_val = validate_manifest(m_path, check_audio_exists=True)
    records = summary_val.records

    out_dir = Path(cache_dir)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    g2p_map = run_g2p_batch(records, runtime_dir=runtime_dir, timeout_sec=g2p_timeout_sec)
    mel_cfg = cosyvoice3_mel_config()
    mel_extractor = LogMelSpectrogram(mel_cfg)
    bert_backend = _resolve_bert_backend(bert_model_or_path, device=device)

    ordered_g2p = [g2p_map[rec.id] for rec in records]
    bert_feats = _compute_bert_features_batch(
        ordered_g2p,
        bert_channels=256,
        backend=bert_backend,
        batch_size=bert_batch_size,
    )

    speaker_ids = sorted({rec.speaker_id for rec in records})
    speaker_to_id = {spk: idx for idx, spk in enumerate(speaker_ids)}

    sum_mel = torch.zeros(mel_cfg.n_mels, dtype=torch.float64)
    sum_sq_mel = torch.zeros(mel_cfg.n_mels, dtype=torch.float64)
    total_frames = 0

    kept_rows: list[dict[str, Any]] = []
    skipped = 0
    for rec, g2p, bert in zip(records, ordered_g2p, bert_feats, strict=True):
        safe_id = _validate_safe_item_id(rec.id)
        phone_ids = [int(p) for p in g2p.get("phoneIds", [])]
        if len(phone_ids) < 2:
            skipped += 1
            continue

        audio_path = resolve_audio_path(rec.audio_path, m_path.parent)
        audio = load_audio_mono(audio_path, target_sample_rate=mel_cfg.sample_rate)
        if trim_silence:
            audio = trim_leading_trailing_silence(audio, sample_rate=mel_cfg.sample_rate)
        audio = normalize_loudness(audio, target_dbfs=target_dbfs)

        # Pad/align to hop_length=480 multiple cleanly
        usable = (len(audio) // mel_cfg.hop_length) * mel_cfg.hop_length
        if usable < min_frames * mel_cfg.hop_length:
            skipped += 1
            continue
        wav_t = torch.from_numpy(audio[:usable].astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            mel = mel_extractor(wav_t).squeeze(0).contiguous()  # (80, T_mel)

        t_mel = int(mel.shape[-1])
        if t_mel < len(phone_ids) + 2 or t_mel < min_frames or t_mel > max_frames:
            skipped += 1
            continue

        sum_mel += mel.double().sum(dim=-1)
        sum_sq_mel += mel.double().square().sum(dim=-1)
        total_frames += t_mel

        item_rel = f"items/{safe_id}.pt"
        torch.save(
            {
                "id": rec.id,
                "speaker_id": speaker_to_id[rec.speaker_id],
                "phone": torch.tensor(phone_ids, dtype=torch.long),
                "bert": bert.to(dtype=torch.float16).contiguous(),
                "mel": mel.to(dtype=torch.float16).contiguous(),
            },
            out_dir / item_rel,
        )
        kept_rows.append(
            {
                "id": rec.id,
                "item_path": item_rel,
                "audio_path": str(audio_path),
                "text": rec.text,
                "language": rec.language,
                "speaker_id": rec.speaker_id,
                "speaker_idx": speaker_to_id[rec.speaker_id],
                "source_id": rec.source_id,
                "license": rec.license,
                "provenance": rec.provenance,
                "teacher_model_id": rec.teacher_model_id,
                "anti_distill_free": rec.anti_distill_free,
                "phone_len": len(phone_ids),
                "mel_frames": t_mel,
            }
        )

    if total_frames == 0 or not kept_rows:
        raise ValueError(f"No valid utterances remained after CFM preprocessing of {manifest_path}")

    mean_vec = (sum_mel / float(total_frames)).float()
    var_vec = (sum_sq_mel / float(total_frames) - mean_vec.double().square()).clamp_min(1e-4)
    std_vec = torch.sqrt(var_vec).float()

    index_path = out_dir / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    cfg = CFMConfig(num_speakers=len(speaker_to_id))
    cfg.resolve_dimensions()
    meta = {
        "format": "kbertvits_cfm_v3",
        "sample_rate": mel_cfg.sample_rate,
        "hop_length": mel_cfg.hop_length,
        "n_fft": mel_cfg.n_fft,
        "n_mels": mel_cfg.n_mels,
        "num_speakers": len(speaker_to_id),
        "speaker_to_id": speaker_to_id,
        "mel_mean": [float(v) for v in mean_vec.tolist()],
        "mel_std": [float(v) for v in std_vec.tolist()],
        "config": asdict(cfg),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return CFMPreprocessSummary(
        cache_dir=str(out_dir),
        total_records=len(records),
        kept_records=len(kept_rows),
        skipped_records=skipped,
        num_speakers=len(speaker_to_id),
        sample_rate=mel_cfg.sample_rate,
        hop_length=mel_cfg.hop_length,
        n_mels=mel_cfg.n_mels,
        mel_mean=float(mean_vec.mean().item()),
        mel_std=float(std_vec.mean().item()),
    )


class CFMCachedDataset(Dataset[dict[str, Any]]):
    """Dataset of cached 50 Hz 80-Mel + phoneme + ModernBERT tensors for OT-CFM training."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        val_ratio: float = 0.02,
        split: str = "train",
        seed: int = 1234,
        cache_in_memory: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.speaker_to_id: dict[str, int] = {
            str(k): int(v) for k, v in meta["speaker_to_id"].items()
        }
        self.num_speakers = len(self.speaker_to_id)
        self.mel_mean = torch.tensor(meta["mel_mean"], dtype=torch.float32)
        self.mel_std = torch.tensor(meta["mel_std"], dtype=torch.float32)

        all_rows = [
            json.loads(line)
            for line in (self.cache_dir / "index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eligible = [r for r in all_rows if int(r["mel_frames"]) >= int(r["phone_len"]) + 2]
        rng = random.Random(seed)
        indices = list(range(len(eligible)))
        rng.shuffle(indices)
        n_val = round(len(indices) * val_ratio) if val_ratio > 0.0 else 0
        if val_ratio > 0.0 and n_val == 0 and len(indices) >= 2:
            n_val = 1
        val_set = set(indices[:n_val])

        if split == "val":
            self.rows = [eligible[i] for i in range(len(eligible)) if i in val_set]
        else:
            self.rows = [eligible[i] for i in range(len(eligible)) if i not in val_set]
        self.lengths = [int(r["mel_frames"]) for r in self.rows]

        self._mem_cache: list[dict[str, Any]] | None = None
        if cache_in_memory:
            self._mem_cache = [
                torch.load(self.cache_dir / r["item_path"], map_location="cpu", weights_only=True)
                for r in self.rows
            ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._mem_cache is not None:
            item = self._mem_cache[idx]
        else:
            item = torch.load(
                self.cache_dir / self.rows[idx]["item_path"], map_location="cpu", weights_only=True
            )
        return {
            "phone": item["phone"].long(),
            "bert": item["bert"].float(),
            "mel": item["mel"].float(),
            "speaker_id": int(item["speaker_id"]),
        }


def collate_cfm_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Tensor]:
    """Pad variable-length phoneme, BERT, and 80-Mel tensors into a training batch."""
    bsz = len(batch)
    max_ph = max(int(item["phone"].numel()) for item in batch)
    max_mel = max(int(item["mel"].shape[-1]) for item in batch)
    bert_dim = int(batch[0]["bert"].shape[-1])
    n_mels = int(batch[0]["mel"].shape[0])

    phone = torch.zeros((bsz, max_ph), dtype=torch.long)
    phone_lengths = torch.zeros(bsz, dtype=torch.long)
    bert = torch.zeros((bsz, max_ph, bert_dim), dtype=torch.float32)
    mel = torch.zeros((bsz, n_mels, max_mel), dtype=torch.float32)
    mel_lengths = torch.zeros(bsz, dtype=torch.long)
    speaker_id = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        lp = int(item["phone"].numel())
        lm = int(item["mel"].shape[-1])
        phone[i, :lp] = item["phone"]
        phone_lengths[i] = lp
        bert[i, :lp] = item["bert"]
        mel[i, :, :lm] = item["mel"]
        mel_lengths[i] = lm
        speaker_id[i] = int(item["speaker_id"])

    return {
        "phone": phone,
        "phone_lengths": phone_lengths,
        "bert": bert,
        "mel": mel,
        "mel_lengths": mel_lengths,
        "speaker_id": speaker_id,
    }


def remap_cfm_checkpoint_speakers(
    base_ckpt_path: str | Path,
    target_speaker_to_id: dict[str, int],
    out_path: str | Path,
) -> Path:
    """Remap speaker embedding rows by exact speaker name for Stage-2 fine-tuning."""
    ckpt = torch.load(str(base_ckpt_path), map_location="cpu", weights_only=True)
    base_spk_map = {str(k): int(v) for k, v in ckpt["speaker_to_id"].items()}
    n_tgt = len(target_speaker_to_id)
    for key in ("model", "ema_model"):
        sd = ckpt.get(key)
        if not isinstance(sd, dict) or "speaker_emb.weight" not in sd:
            continue
        old_w = sd["speaker_emb.weight"]
        new_w = torch.empty((n_tgt, old_w.shape[1]), dtype=old_w.dtype)
        for name, new_id in target_speaker_to_id.items():
            if name not in base_spk_map:
                raise KeyError(f"Speaker {name!r} missing from base checkpoint {base_ckpt_path}")
            new_w[int(new_id)] = old_w[int(base_spk_map[name])]
        sd["speaker_emb.weight"] = new_w
    ckpt["speaker_to_id"] = dict(target_speaker_to_id)
    if isinstance(ckpt.get("model_config"), dict):
        ckpt["model_config"]["num_speakers"] = n_tgt
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dest)
    return dest


@dataclass(frozen=True)
class CFMTrainSummary:
    steps_completed: int
    device: str
    amp_dtype: str | None
    train_items: int
    val_items: int
    num_speakers: int
    final_total_loss: float
    final_cfm_loss: float
    final_prior_loss: float
    final_duration_loss: float
    val_mel_l1: float | None
    latest_checkpoint: str


def _write_pcm16_wav(path: Path, wav: np.ndarray, sample_rate: int = 24000) -> None:
    clipped = np.clip(wav, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def train_cfm_model(
    cache_dir: str | Path,
    output_dir: str | Path,
    *,
    config: CFMConfig | None = None,
    max_steps: int = 1000,
    batch_size: int = 32,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    min_lr_ratio: float = 0.05,
    max_grad_norm: float = 1.0,
    ema_decay: float = 0.999,
    val_ratio: float = 0.01,
    eval_interval: int = 0,
    eval_samples: int = 4,
    save_interval: int = 5000,
    keep_last_checkpoints: int = 2,
    num_workers: int = 0,
    cache_in_memory: bool = False,
    hift_weights: str | Path | None = None,
    resume_from: str | Path | None = None,
    finetune_from: str | Path | None = None,
    device: str = "auto",
    amp: bool = True,
    seed: int = 1234,
) -> CFMTrainSummary:
    """Train or fine-tune the v3 decoupled OT-CFM acoustic model on a single GPU or CPU."""
    if resume_from is not None and finetune_from is not None:
        raise ValueError("Cannot specify both resume_from and finetune_from")

    cache_path = Path(cache_dir)
    validate_manifest(cache_path / "index.jsonl", check_audio_exists=False)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds = CFMCachedDataset(
        cache_path, val_ratio=val_ratio, split="train", seed=seed, cache_in_memory=cache_in_memory
    )
    val_ds = CFMCachedDataset(
        cache_path, val_ratio=val_ratio, split="val", seed=seed, cache_in_memory=cache_in_memory
    )
    if len(train_ds) == 0:
        raise ValueError(f"No eligible CFM training items in {cache_path}")

    ckpt: dict[str, Any] | None = None
    if resume_from is not None:
        ckpt = torch.load(str(resume_from), map_location="cpu", weights_only=True)
    elif finetune_from is not None:
        ckpt = torch.load(str(finetune_from), map_location="cpu", weights_only=True)

    if resume_from is not None and ckpt is not None and "model_config" in ckpt:
        model_cfg = cfm_config_from_dict(ckpt["model_config"])
    elif config is not None:
        model_cfg = copy.deepcopy(config)
    elif finetune_from is not None and ckpt is not None and "model_config" in ckpt:
        model_cfg = cfm_config_from_dict(ckpt["model_config"])
    else:
        meta = json.loads((cache_path / "meta.json").read_text(encoding="utf-8"))
        model_cfg = cfm_config_from_dict(meta["config"]) if "config" in meta else CFMConfig()

    model_cfg.num_speakers = max(1, train_ds.num_speakers)
    if finetune_from is not None:
        model_cfg.aligner_noise_scale_initial = 0.0
    model_cfg.resolve_dimensions()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    target_device = _resolve_device(device)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    amp_enabled, amp_dtype, amp_dtype_name, scaler, _ = _resolve_amp(target_device, amp)

    model = CFMAcousticModel(model_cfg).to(target_device)
    model.set_mel_stats(train_ds.mel_mean, train_ds.mel_std)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.99),
        weight_decay=weight_decay,
    )
    sched = _make_warmup_cosine_scheduler(
        opt,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )
    ema: ModelEMA | None = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    step = 0

    if resume_from is not None and ckpt is not None:
        step = int(ckpt["step"])
        model.load_state_dict(ckpt["model"], strict=True)
        if ema is not None and ckpt.get("ema_model") is not None:
            ema.load_state_dict(ckpt["ema_model"])
            ema.num_updates = int(ckpt.get("ema_num_updates", step))
        if isinstance(ckpt.get("optimizer"), dict):
            opt.load_state_dict(ckpt["optimizer"])
        if isinstance(ckpt.get("scheduler"), dict):
            sched.load_state_dict(ckpt["scheduler"])
        if scaler is not None and isinstance(ckpt.get("grad_scaler"), dict):
            scaler.load_state_dict(ckpt["grad_scaler"])
    elif finetune_from is not None and ckpt is not None:
        src = ckpt.get("ema_model") or ckpt["model"]
        dst = model.state_dict()
        merged: dict[str, Tensor] = {}
        for k, v in dst.items():
            if k in src and src[k].shape == v.shape:
                merged[k] = src[k].to(device=v.device, dtype=v.dtype)
            elif k == "speaker_emb.weight" and k in src:
                rows = min(v.shape[0], src[k].shape[0])
                out_w = v.clone()
                out_w[:rows] = src[k][:rows].to(device=v.device, dtype=v.dtype)
                merged[k] = out_w
            else:
                merged[k] = v
        model.load_state_dict(merged, strict=True)
        if ema is not None:
            ema = ModelEMA(model, decay=ema_decay)
        step = 0

    hift = (
        load_cosyvoice3_hift(hift_weights, device=target_device, fuse=True)
        if hift_weights is not None and eval_interval > 0
        else None
    )

    sampler = BucketSampler(train_ds.lengths, batch_size=batch_size, drop_last=False, seed=seed)
    loader_workers = 0 if cache_in_memory else num_workers
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_cfm_batch,
        num_workers=loader_workers,
        persistent_workers=loader_workers > 0,
        pin_memory=target_device.type == "cuda",
    )

    last_metrics = {"total": 0.0, "cfm": 0.0, "prior": 0.0, "duration": 0.0}
    val_mel_l1: float | None = None
    latest_ckpt = out_path / "checkpoint_latest.pt"
    saved_step_ckpts: list[Path] = []
    epoch = 0
    t_start = time.monotonic()
    start_step = step

    model.train()
    while step < max_steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for raw_batch in loader:
            batch = {
                k: v.to(target_device, non_blocking=target_device.type == "cuda")
                for k, v in raw_batch.items()
            }
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=target_device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                losses = model(
                    batch["phone"],
                    batch["phone_lengths"],
                    batch["bert"],
                    batch["mel"],
                    batch["mel_lengths"],
                    batch["speaker_id"],
                    global_step=step,
                )

            _optimizer_step(
                losses["total"],
                opt,
                model.parameters(),
                max_grad_norm=max_grad_norm,
                scaler=scaler,
            )
            sched.step()
            if ema is not None:
                ema.update(model)

            step += 1
            last_metrics = {k: float(v.detach().item()) for k, v in losses.items()}
            if step == 1 or step % 100 == 0 or step == max_steps:
                lr_now = float(opt.param_groups[0]["lr"])
                with (out_path / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "lr": lr_now, **last_metrics}) + "\n")
                if step == 1 or step % 500 == 0 or step == max_steps:
                    elapsed = max(1e-3, time.monotonic() - t_start)
                    sps = (step - start_step) / elapsed
                    eta_min = ((max_steps - step) / max(sps, 1e-6)) / 60.0
                    print(
                        f"[CFM] step {step}/{max_steps} | total={last_metrics['total']:.4f} "
                        f"cfm={last_metrics['cfm']:.4f} prior={last_metrics['prior']:.4f} "
                        f"dur={last_metrics['duration']:.4f} | lr={lr_now:.2e} | "
                        f"{sps:.2f} it/s | ETA {eta_min:.1f}m",
                        flush=True,
                    )

            if eval_interval > 0 and (step % eval_interval == 0 or step == max_steps) and len(val_ds) > 0:
                eval_model = copy.deepcopy(model).eval()
                if ema is not None:
                    ema.apply_to(eval_model)
                eval_dir = out_path / "eval"
                eval_dir.mkdir(parents=True, exist_ok=True)
                mel_errs: list[float] = []
                n_eval = min(eval_samples, len(val_ds))
                with torch.no_grad():
                    for i in range(n_eval):
                        sample = val_ds[i]
                        ph = sample["phone"].unsqueeze(0).to(target_device)
                        ph_l = torch.tensor([ph.shape[1]], device=target_device, dtype=torch.long)
                        bt = sample["bert"].unsqueeze(0).to(target_device)
                        sid = torch.tensor([sample["speaker_id"]], device=target_device, dtype=torch.long)
                        mel_pred, _, _ = eval_model.infer_mel(
                            ph, ph_l, bt, sid, n_steps=10, cfg_scale=0.7, temperature=0.667, seed=42
                        )
                        mel_gt = sample["mel"].unsqueeze(0).to(target_device)
                        n_fr = min(mel_pred.shape[-1], mel_gt.shape[-1])
                        mel_errs.append(float((mel_pred[..., :n_fr] - mel_gt[..., :n_fr]).abs().mean().item()))
                        if hift is not None:
                            wav = hift(mel_pred).squeeze().cpu().numpy()
                            rec_id = val_ds.rows[i]["id"]
                            _write_pcm16_wav(eval_dir / f"step_{step}_{rec_id}.wav", wav, 24000)
                val_mel_l1 = float(np.mean(mel_errs)) if mel_errs else None
                print(
                    f"[CFM EVAL] step {step} | val_mel_l1={val_mel_l1:.4f}"
                    if val_mel_l1 is not None
                    else f"[CFM EVAL] step {step}",
                    flush=True,
                )
                del eval_model

            if step % save_interval == 0 or step == max_steps:
                payload = {
                    "format": "kbertvits_cfm_v3",
                    "step": step,
                    "model_config": asdict(model_cfg),
                    "speaker_to_id": train_ds.speaker_to_id,
                    "model": model.state_dict(),
                    "ema_model": ema.state_dict() if ema is not None else None,
                    "ema_num_updates": ema.num_updates if ema is not None else 0,
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "grad_scaler": scaler.state_dict() if scaler is not None else None,
                }
                step_ckpt = out_path / f"checkpoint_step_{step}.pt"
                torch.save(payload, step_ckpt)
                torch.save(payload, latest_ckpt)
                print(f"[CFM SAVE] {step_ckpt}", flush=True)
                saved_step_ckpts.append(step_ckpt)
                if keep_last_checkpoints > 0 and len(saved_step_ckpts) > keep_last_checkpoints:
                    for old in saved_step_ckpts[:-keep_last_checkpoints]:
                        old.unlink(missing_ok=True)
                    saved_step_ckpts = saved_step_ckpts[-keep_last_checkpoints:]

            if step >= max_steps:
                break

    return CFMTrainSummary(
        steps_completed=step,
        device=str(target_device),
        amp_dtype=amp_dtype_name,
        train_items=len(train_ds),
        val_items=len(val_ds),
        num_speakers=train_ds.num_speakers,
        final_total_loss=last_metrics["total"],
        final_cfm_loss=last_metrics["cfm"],
        final_prior_loss=last_metrics["prior"],
        final_duration_loss=last_metrics["duration"],
        val_mel_l1=val_mel_l1,
        latest_checkpoint=str(latest_ckpt),
    )
