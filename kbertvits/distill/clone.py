# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end 15-second voice cloning orchestrator (record -> augment -> fine-tune -> ONNX)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kbertvits.train.manifest import ComplianceError

from .augment import (
    ALLOWED_CONSENT,
    DEFAULT_ASR_MODEL,
    DEFAULT_TEACHER_LICENSE,
    DEFAULT_TEACHER_MODEL,
    AugmentSummary,
    augment_voice_corpus,
)

DEFAULT_PREVIEW_TEXT = "你好，这是刚克隆完成的本地离线专属语音，API v3.0 已经准备就绪。"


@dataclass(frozen=True)
class CloneSummary:
    speaker_id: str
    consent: str
    work_dir: str
    reference_audio: str
    reference_text: str
    manifest_path: str
    kept_records: int
    checkpoint_path: str
    out_onnx_dir: str
    quant_mode: str
    preview_wav: str | None


def _default_runtime_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "runtime"


def _default_base_ckpt() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "exports" / "release" / "kbertvits-v3-base" / "kbertvits-v3-base.pt",
        root / "kbertvits-v3-base.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _default_hift_path() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    p = root / "pretrained" / "cosyvoice3-hift" / "hift.pt"
    return p if p.is_file() else None


def _default_bert_path() -> str:
    root = Path(__file__).resolve().parents[2]
    local = root / "pretrained" / "ModernBERT-CJE-tiny"
    return str(local) if local.is_dir() else "KdaiP/ModernBERT-CJE-tiny"


def _resolve_reference_inputs(
    *,
    speaker_id: str,
    work_dir: Path,
    ref_audio: str | Path | None,
    ref_text: str | None,
    record_dir: str | Path | None,
    launch_recorder: bool,
    runtime_dir: Path,
    recorder_runner: Callable[[Path, str], tuple[Path, str]] | None = None,
) -> tuple[Path, str]:
    if ref_audio is not None:
        audio_path = Path(ref_audio).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")
        text = (ref_text or "").strip()
        if not text:
            for ext in (".txt", ".lab"):
                sidecar = audio_path.with_suffix(ext)
                if sidecar.is_file():
                    text = sidecar.read_text(encoding="utf-8-sig").strip()
                    if text:
                        break
        if not text:
            raise ValueError(
                f"Reference transcript required: pass --ref-text or place a sidecar "
                f"'{audio_path.with_suffix('.txt').name}' next to {audio_path.name}"
            )
        return audio_path, text

    if record_dir is not None:
        rec_path = Path(record_dir).resolve()
        session_file = rec_path / "recording_session.json"
        if session_file.is_file():
            data = json.loads(session_file.read_text(encoding="utf-8"))
            audio_p = Path(data["referenceAudio"]).resolve()
            text_s = str(data.get("referenceText") or "").strip()
            if audio_p.is_file() and text_s:
                return audio_p, text_s
        merged_wav = rec_path / "reference_merged.wav"
        merged_txt = rec_path / "reference_merged.txt"
        if merged_wav.is_file() and merged_txt.is_file():
            return merged_wav, merged_txt.read_text(encoding="utf-8-sig").strip()
        raise FileNotFoundError(
            f"No recording_session.json or reference_merged.wav found in --record-dir: {rec_path}"
        )

    if launch_recorder:
        rec_out = work_dir / "recording"
        if recorder_runner is not None:
            return recorder_runner(rec_out, speaker_id)
        cli_mjs = runtime_dir / "cli.mjs"
        if not cli_mjs.is_file():
            raise FileNotFoundError(f"Runtime CLI not found: {cli_mjs}")
        cmd = [
            "node",
            str(cli_mjs),
            "record",
            "--out",
            str(rec_out),
            "--speaker",
            speaker_id,
            "--mode",
            "clone",
            "--json",
        ]
        print(f"[clone] Launching popup recorder: {' '.join(cmd)}", file=sys.stderr, flush=True)
        env = dict(os.environ)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Popup recorder exited with code {proc.returncode}: {proc.stderr.strip()}"
            )
        summary = json.loads(proc.stdout)
        if summary.get("cancelled"):
            raise RuntimeError("Voice recording was cancelled by user.")
        return Path(summary["referenceAudio"]).resolve(), str(summary["referenceText"]).strip()

    raise ValueError(
        "Provide one of --ref-audio, --record-dir, or --record to supply the 15s reference voice."
    )


def clone_voice(
    *,
    speaker_id: str,
    consent: str,
    work_dir: str | Path,
    out_onnx_dir: str | Path,
    ref_audio: str | Path | None = None,
    ref_text: str | None = None,
    record_dir: str | Path | None = None,
    launch_recorder: bool = False,
    base_ckpt: str | Path | None = None,
    hift_path: str | Path | None = None,
    bert_model: str | None = None,
    runtime_dir: str | Path | None = None,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_license: str = DEFAULT_TEACHER_LICENSE,
    anti_distill_free: bool = True,
    teacher_python: str | Path | None = None,
    prompts_file: str | Path | None = None,
    count: int = 120,
    candidates_per_prompt: int = 1,
    asr_model: str = DEFAULT_ASR_MODEL,
    max_cer: float = 0.10,
    min_speaker_sim: float = 0.65,
    max_steps: int = 1500,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    quant_mode: str = "int8-hybrid",
    verify_onnx: bool = True,
    preview_text: str | None = DEFAULT_PREVIEW_TEXT,
    device: str = "auto",
    dtype: str = "bfloat16",
    overwrite: bool = False,
    seed: int = 1234,
    # Injectable stage hooks for fast deterministic tests:
    recorder_runner: Callable[[Path, str], tuple[Path, str]] | None = None,
    augment_fn: Callable[..., AugmentSummary] | None = None,
    preprocess_fn: Callable[..., Any] | None = None,
    train_fn: Callable[..., Any] | None = None,
    export_fn: Callable[..., Any] | None = None,
    preview_fn: Callable[[Path, str, str, Path], Path | None] | None = None,
) -> CloneSummary:
    """Run the complete 15-second voice cloning loop into a zero-Python ONNX bundle."""
    clean_consent = str(consent or "").strip().lower()
    if clean_consent not in ALLOWED_CONSENT:
        raise ComplianceError(
            f"Explicit voice authorization required via --consent ({sorted(ALLOWED_CONSENT)}), "
            f"got {consent!r} (DATA_POLICY.md §2.2 / §2.3.2)."
        )

    spk = speaker_id.strip()
    if not spk:
        raise ValueError("speaker_id must be non-empty")

    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out_onnx = Path(out_onnx_dir).resolve()
    rt_dir = Path(runtime_dir).resolve() if runtime_dir is not None else _default_runtime_dir()

    resolved_base = Path(base_ckpt).resolve() if base_ckpt is not None else _default_base_ckpt()
    if train_fn is None and (resolved_base is None or not resolved_base.is_file()):
        raise FileNotFoundError(
            "v3 base fine-tuning checkpoint not found. Download kbertvits-v3-base.pt and pass --base-ckpt."
        )

    resolved_hift = Path(hift_path).resolve() if hift_path is not None else _default_hift_path()
    if export_fn is None and (resolved_hift is None or not resolved_hift.is_file()):
        raise FileNotFoundError(
            "CosyVoice3 HiFTNet vocoder weights (hift.pt) not found. Pass --hift <path-to-hift.pt>."
        )

    resolved_bert = bert_model or _default_bert_path()

    # Stage 1: Resolve or record 15s reference audio
    ref_wav, ref_txt = _resolve_reference_inputs(
        speaker_id=spk,
        work_dir=work,
        ref_audio=ref_audio,
        ref_text=ref_text,
        record_dir=record_dir,
        launch_recorder=launch_recorder,
        runtime_dir=rt_dir,
        recorder_runner=recorder_runner,
    )

    # Stage 2: Isolated open-teacher augmentation + Whisper CER filtering
    aug_dir = work / "augment"
    run_augment = augment_fn or augment_voice_corpus
    aug_summary = run_augment(
        ref_audio=ref_wav,
        ref_text=ref_txt,
        speaker_id=spk,
        consent=clean_consent,
        out_dir=aug_dir,
        teacher_model=teacher_model,
        teacher_license=teacher_license,
        anti_distill_free=anti_distill_free,
        teacher_python=teacher_python,
        prompts_file=prompts_file,
        count=count,
        candidates_per_prompt=candidates_per_prompt,
        asr_model=asr_model,
        max_cer=max_cer,
        min_speaker_sim=min_speaker_sim,
        device=device,
        dtype=dtype,
        overwrite=overwrite,
        seed=seed,
    )
    manifest_path = Path(aug_summary.output_manifest)

    # Stage 3: Preprocess 50 Hz 80-Mel + single-source JS G2P + ModernBERT cache
    cache_dir = work / "cfm_cache"
    if preprocess_fn is not None:
        preprocess_fn(
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            bert_model=resolved_bert,
            runtime_dir=rt_dir,
            device=device,
        )
    else:
        from kbertvits.train.cfm_trainer import preprocess_cfm_dataset

        preprocess_cfm_dataset(
            manifest_path,
            cache_dir,
            bert_model_or_path=resolved_bert,
            runtime_dir=rt_dir,
            device=device,
        )

    # Stage 4: Single-GPU AMP fine-tuning from kbertvits-v3-base.pt
    ckpt_dir = work / "cfm_ckpt"
    if train_fn is not None:
        train_res = train_fn(
            cache_dir=cache_dir,
            output_dir=ckpt_dir,
            finetune_from=resolved_base,
            max_steps=max_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            seed=seed,
        )
        latest_ckpt = Path(
            train_res.latest_checkpoint
            if hasattr(train_res, "latest_checkpoint")
            else str(train_res)
        )
    else:
        from kbertvits.train.cfm_trainer import train_cfm_model

        train_summary = train_cfm_model(
            cache_dir,
            ckpt_dir,
            max_steps=max_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=min(200, max(20, max_steps // 10)),
            save_interval=max(250, max_steps // 3),
            keep_last_checkpoints=2,
            cache_in_memory=True,
            finetune_from=resolved_base,
            device=device,
            seed=seed,
        )
        latest_ckpt = Path(train_summary.latest_checkpoint)

    # Stage 5: Export compact int8-hybrid ONNX bundle + parity gate
    if export_fn is not None:
        export_fn(
            checkpoint_path=latest_ckpt,
            hift_path=resolved_hift,
            bert_model=resolved_bert,
            out_onnx_dir=out_onnx,
            speaker_id=spk,
            quant_mode=quant_mode,
            verify=verify_onnx,
        )
    else:
        from kbertvits.export.cfm_onnx import (
            export_cfm_model_dir,
            load_cfm_checkpoint_for_export,
            verify_cfm_onnx_parity,
        )

        cfm_model, speakers_map = load_cfm_checkpoint_for_export(latest_ckpt, use_ema=True)
        filtered_speakers = {spk: speakers_map[spk]} if spk in speakers_map else speakers_map
        export_cfm_model_dir(
            cfm_model,
            out_onnx,
            hift_weights=resolved_hift,
            speakers=filtered_speakers,
            default_voice=spk,
            bert_model_or_path=resolved_bert,
            quant=quant_mode,
        )
        if verify_onnx:
            verify_cfm_onnx_parity(cfm_model, out_onnx)

    # Stage 6: Optional instant verification preview WAV via zero-Python Node runtime
    preview_out: Path | None = None
    if preview_text and preview_text.strip():
        target_preview = work / f"preview_{spk}.wav"
        if preview_fn is not None:
            preview_out = preview_fn(out_onnx, spk, preview_text.strip(), target_preview)
        else:
            cli_mjs = rt_dir / "cli.mjs"
            if cli_mjs.is_file():
                cmd = [
                    "node",
                    str(cli_mjs),
                    "synth",
                    "--model-dir",
                    str(out_onnx),
                    "--provider",
                    "auto",
                    "--voice",
                    spk,
                    "--text",
                    preview_text.strip(),
                    "--out",
                    str(target_preview),
                    "--json",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and target_preview.is_file():
                    preview_out = target_preview
                else:
                    print(
                        f"[clone] Warning: preview synthesis failed: {proc.stderr.strip()}",
                        file=sys.stderr,
                    )

    return CloneSummary(
        speaker_id=spk,
        consent=clean_consent,
        work_dir=str(work),
        reference_audio=str(ref_wav),
        reference_text=ref_txt,
        manifest_path=str(manifest_path),
        kept_records=aug_summary.total_manifest_records,
        checkpoint_path=str(latest_ckpt),
        out_onnx_dir=str(out_onnx),
        quant_mode=quant_mode,
        preview_wav=str(preview_out) if preview_out is not None else None,
    )
