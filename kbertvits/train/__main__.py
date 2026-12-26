# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thin CLI for manifest compliance audit, zero-FFmpeg preprocessing, and single-GPU training."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence

from .cfm_trainer import (
    augment_manifest_with_multisentence_stitching,
    preprocess_cfm_dataset,
    train_cfm_model,
)
from .manifest import ComplianceError, validate_manifest
from .preprocess import preprocess_dataset
from .trainer import train_model
from .voice_prep import prepare_voice_manifest, strip_cfm_base_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kbertvits.train",
        description="KBertViTs compliant manifest audit, preprocessing, and single-GPU training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Validate a JSONL manifest against DATA_POLICY.md.")
    p_audit.add_argument("--manifest", required=True, help="Path to manifest.jsonl.")
    p_audit.add_argument(
        "--check-audio",
        action="store_true",
        help="Verify that every audio_path exists on disk.",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    # preprocess
    p_pre = sub.add_parser(
        "preprocess", help="Condition audio, run single-source JS G2P, and cache training features."
    )
    p_pre.add_argument("--manifest", required=True, help="Path to compliant manifest.jsonl.")
    p_pre.add_argument("--cache-dir", required=True, help="Output cache directory.")
    p_pre.add_argument(
        "--bert",
        default=None,
        help="Optional local ModernBERT directory or HuggingFace model ID.",
    )
    p_pre.add_argument("--runtime-dir", default=None, help="Optional path to runtime/ directory.")
    p_pre.add_argument(
        "--no-trim-silence",
        action="store_true",
        help="Disable leading/trailing silence trimming.",
    )
    p_pre.add_argument(
        "--target-dbfs",
        type=float,
        default=-20.0,
        help="Target RMS loudness in dBFS (default: -20.0).",
    )
    p_pre.add_argument("--device", default="auto", help="Device for ModernBERT feature extraction.")
    p_pre.add_argument("--bert-batch-size", type=int, default=16, help="BERT inference batch size.")
    p_pre.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    # train
    p_tr = sub.add_parser("train", help="Run single-GPU AMP VITS2/GAN training or fine-tuning.")
    p_tr.add_argument("--cache-dir", required=True, help="Preprocessed cache directory.")
    p_tr.add_argument("--output-dir", required=True, help="Checkpoint and eval output directory.")
    p_tr.add_argument("--max-steps", type=int, default=100, help="Total training steps.")
    p_tr.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    p_tr.add_argument("--learning-rate", type=float, default=2e-4, help="Peak learning rate.")
    p_tr.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    p_tr.add_argument("--warmup-steps", type=int, default=10, help="Linear warmup steps.")
    p_tr.add_argument("--min-lr-ratio", type=float, default=0.01, help="Cosine minimum LR ratio.")
    p_tr.add_argument("--max-grad-norm", type=float, default=1000.0, help="Gradient clipping norm.")
    p_tr.add_argument("--mel-loss-factor", type=float, default=15.0)
    p_tr.add_argument("--kl-loss-factor", type=float, default=1.0)
    p_tr.add_argument("--duration-loss-factor", type=float, default=1.0)
    p_tr.add_argument("--feature-loss-factor", type=float, default=1.0)
    p_tr.add_argument("--adversarial-loss-factor", type=float, default=1.0)
    p_tr.add_argument(
        "--ola-loss-factor",
        type=float,
        default=0.0,
        help="Weight for self-supervised Vocos STFT-OLA phase consistency loss (e.g. 2.0).",
    )
    p_tr.add_argument(
        "--mel-loss-preset",
        choices=("legacy", "speech24k", "vocos100"),
        default="legacy",
        help="Mel loss window preset (speech24k removes sub-pitch-period 32..256 windows).",
    )
    p_tr.add_argument(
        "--gan-loss",
        choices=("lsgan", "hinge"),
        default="lsgan",
        help="GAN loss family (hinge matches official Vocos/BigVGAN).",
    )
    p_tr.add_argument(
        "--mrd-mode",
        choices=("complex", "magnitude"),
        default="complex",
        help="MRD spectrogram input mode (magnitude is phase-invariant log1p(10*|STFT|)).",
    )
    p_tr.add_argument(
        "--mrd-loss-coeff",
        type=float,
        default=1.0,
        help="Relative weight for MRD adversarial and FM losses (e.g. 0.1 for official Vocos).",
    )
    p_tr.add_argument(
        "--mpd-periods",
        default=None,
        help="Optional comma-separated MPD periods (e.g. '2,3,5,7,11').",
    )
    p_tr.add_argument("--ema-decay", type=float, default=0.999, help="Generator EMA decay.")
    p_tr.add_argument(
        "--vocoder-lr-scale",
        type=float,
        default=1.0,
        help="Relative LR multiplier for dec.* vocoder parameters.",
    )
    p_tr.add_argument(
        "--vocoder-only",
        action="store_true",
        help="Freeze enc_p/dp/flow/enc_q/speaker_encoder and train ONLY dec.* + discriminator.",
    )
    p_tr.add_argument("--val-ratio", type=float, default=0.05, help="Validation split fraction.")
    p_tr.add_argument(
        "--eval-interval", type=int, default=0, help="Validation/eval WAV step interval (0=off)."
    )
    p_tr.add_argument("--eval-samples", type=int, default=1, help="Number of eval WAVs per eval.")
    p_tr.add_argument(
        "--eval-prompt",
        action="append",
        default=None,
        help="Optional fixed eval prompt text to synthesize via JS G2P (repeatable).",
    )
    p_tr.add_argument("--runtime-dir", default=None, help="Optional path to runtime/ directory.")
    p_tr.add_argument("--save-interval", type=int, default=50, help="Checkpoint save interval.")
    p_tr.add_argument(
        "--keep-last-checkpoints",
        type=int,
        default=0,
        help="Keep only the N most recent step checkpoints (0=keep all).",
    )
    p_tr.add_argument(
        "--segment-size",
        type=int,
        default=None,
        help="Optional override for training audio segment length in frames (e.g. 64 on A100).",
    )
    p_tr.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    p_tr.add_argument(
        "--cache-in-memory",
        action="store_true",
        help="Preload cached .pt tensors into RAM for maximum single-GPU utilization.",
    )
    p_tr.add_argument(
        "--activation",
        choices=("silu", "snake", "leakyrelu"),
        default=None,
        help="Optional override for OobleckDecoder activation (default: silu).",
    )
    p_tr.add_argument(
        "--vocoder-type",
        choices=("oobleck", "vocos"),
        default=None,
        help="Optional override for vocoder architecture (default: oobleck).",
    )
    p_tr.add_argument(
        "--vocoder-channels",
        type=int,
        default=None,
        help="Optional override for OobleckDecoder base channels (e.g. 96 for v2).",
    )
    p_tr.add_argument(
        "--vocos-dim",
        type=int,
        default=None,
        help="Optional override for VocosDecoder ConvNeXt hidden dim (default: 512).",
    )
    p_tr.add_argument(
        "--vocos-layers",
        type=int,
        default=None,
        help="Optional override for VocosDecoder ConvNeXt layer count (default: 8).",
    )
    p_tr.add_argument(
        "--flow-layers",
        type=int,
        default=None,
        help="Optional override for Transformer layers per Flow block (e.g. 4 for v2).",
    )
    p_tr.add_argument("--resume-from", default=None, help="Checkpoint path to resume from.")
    p_tr.add_argument("--finetune-from", default=None, help="Base checkpoint path to finetune.")
    p_tr.add_argument("--device", default="auto", help="Training device (auto/cuda/cpu).")
    p_tr.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    p_tr.add_argument("--seed", type=int, default=1234, help="Random seed.")
    p_tr.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    # stitch-cfm (multi-sentence prosody stitching augmentation)
    p_scfm = sub.add_parser(
        "stitch-cfm",
        help="Augment a compliant manifest with 2-3 sentence stitched utterances and natural room-tone pauses.",
    )
    p_scfm.add_argument("--manifest", required=True, help="Input compliant manifest.jsonl.")
    p_scfm.add_argument("--out-manifest", required=True, help="Output augmented manifest.jsonl.")
    p_scfm.add_argument("--wav-dir", required=True, help="Directory to write stitched 24 kHz WAV clips.")
    p_scfm.add_argument("--stitch-ratio", type=float, default=0.35, help="Fraction of stitched utterances to add.")
    p_scfm.add_argument("--max-sentences", type=int, default=3, help="Max sentences per stitched utterance.")
    p_scfm.add_argument("--max-duration", type=float, default=15.0, help="Max stitched clip duration in seconds.")
    p_scfm.add_argument("--min-pause", type=float, default=0.28, help="Min inter-sentence pause in seconds.")
    p_scfm.add_argument("--max-pause", type=float, default=0.46, help="Max inter-sentence pause in seconds.")
    p_scfm.add_argument("--seed", type=int, default=1234)
    p_scfm.add_argument("--json", action="store_true")

    # preprocess-cfm (v3 50 Hz 80-Mel for CosyVoice3 HiFTNet)
    p_pcfm = sub.add_parser(
        "preprocess-cfm",
        help="Preprocess manifest into 50 Hz 80-Mel cache for v3 OT-CFM + CosyVoice3 HiFTNet.",
    )
    p_pcfm.add_argument("--manifest", required=True, help="Path to compliant manifest.jsonl.")
    p_pcfm.add_argument("--cache-dir", required=True, help="Output CFM cache directory.")
    p_pcfm.add_argument("--bert", default=None, help="Local ModernBERT directory or HF model ID.")
    p_pcfm.add_argument("--runtime-dir", default=None, help="Optional path to runtime/ directory.")
    p_pcfm.add_argument("--no-trim-silence", action="store_true")
    p_pcfm.add_argument(
        "--trim-pad-ms",
        type=float,
        default=100.0,
        help="Natural leading/trailing breath margin preserved when trimming silence (default: 100.0 ms).",
    )
    p_pcfm.add_argument(
        "--no-punct-bert",
        action="store_true",
        help="Legacy v3.0 mode: zero out ModernBERT features on punctuation tokens.",
    )
    p_pcfm.add_argument("--target-dbfs", type=float, default=-20.0)
    p_pcfm.add_argument("--device", default="auto")
    p_pcfm.add_argument("--bert-batch-size", type=int, default=64)
    p_pcfm.add_argument("--json", action="store_true")

    # train-cfm (v3 decoupled OT-CFM Mel acoustic model)
    p_tcfm = sub.add_parser(
        "train-cfm",
        help="Train or fine-tune v3 decoupled OT-CFM Mel acoustic model (zero GAN).",
    )
    p_tcfm.add_argument("--cache-dir", required=True)
    p_tcfm.add_argument("--output-dir", required=True)
    p_tcfm.add_argument("--max-steps", type=int, default=60000)
    p_tcfm.add_argument("--batch-size", type=int, default=32)
    p_tcfm.add_argument("--learning-rate", type=float, default=2e-4)
    p_tcfm.add_argument("--weight-decay", type=float, default=0.01)
    p_tcfm.add_argument("--warmup-steps", type=int, default=500)
    p_tcfm.add_argument("--min-lr-ratio", type=float, default=0.05)
    p_tcfm.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tcfm.add_argument("--ema-decay", type=float, default=0.999)
    p_tcfm.add_argument("--val-ratio", type=float, default=0.01)
    p_tcfm.add_argument("--eval-interval", type=int, default=0)
    p_tcfm.add_argument("--eval-samples", type=int, default=4)
    p_tcfm.add_argument("--save-interval", type=int, default=5000)
    p_tcfm.add_argument("--keep-last-checkpoints", type=int, default=2)
    p_tcfm.add_argument("--num-workers", type=int, default=0)
    p_tcfm.add_argument("--cache-in-memory", action="store_true")
    p_tcfm.add_argument("--hift-weights", default=None, help="Optional hift.pt for eval WAVs.")
    p_tcfm.add_argument("--resume-from", default=None)
    p_tcfm.add_argument("--finetune-from", default=None)
    p_tcfm.add_argument("--device", default="auto")
    p_tcfm.add_argument("--no-amp", action="store_true")
    p_tcfm.add_argument("--seed", type=int, default=1234)
    p_tcfm.add_argument("--json", action="store_true")

    # prepare-voice (AI-native folder -> compliant manifest.jsonl)
    p_prep = sub.add_parser(
        "prepare-voice",
        help="Scan an authorized voice folder (wav+txt or transcripts) into a DATA_POLICY.md-validated manifest.jsonl.",
    )
    p_prep.add_argument("--audio-dir", required=True, help="Directory with .wav/.flac/.ogg audio files.")
    p_prep.add_argument("--out", required=True, help="Output compliant manifest.jsonl path.")
    p_prep.add_argument("--speaker", required=True, help="Target voice / speaker ID (e.g. my_voice).")
    p_prep.add_argument("--source-id", required=True, help="Dataset or recording provenance identifier.")
    p_prep.add_argument(
        "--license",
        required=True,
        help="Permissive or cleared license (e.g. Commercial-Licensed, Apache-2.0, CC-BY-4.0, CC0-1.0).",
    )
    p_prep.add_argument(
        "--provenance",
        choices=("licensed_actor", "real_public", "synthetic_open"),
        default="licensed_actor",
        help="Data provenance class per DATA_POLICY.md (default: licensed_actor).",
    )
    p_prep.add_argument(
        "--language",
        choices=("auto", "zh", "en", "mix"),
        default="auto",
        help="Language tag or auto-detect per utterance (default: auto).",
    )
    p_prep.add_argument(
        "--transcripts",
        default=None,
        help="Optional TSV / pipe-delimited / CSV / JSONL transcript file (falls back to <stem>.txt/.lab).",
    )
    p_prep.add_argument(
        "--teacher-model",
        default=None,
        help="Required when --provenance synthetic_open (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base).",
    )
    p_prep.add_argument(
        "--anti-distill-free",
        action="store_true",
        help="Confirm open teacher license has no anti-distillation restriction.",
    )
    p_prep.add_argument(
        "--relative-paths",
        action="store_true",
        help="Store audio_path relative to the output manifest directory when possible.",
    )
    p_prep.add_argument("--json", action="store_true")

    # strip-base (export compact EMA-only v3 CFM checkpoint for community fine-tuning)
    p_strip = sub.add_parser(
        "strip-base",
        help="Strip optimizer states from a v3 CFM checkpoint into a compact fine-tuning base .pt.",
    )
    p_strip.add_argument("--checkpoint", required=True, help="Source kbertvits_cfm_v3 checkpoint .pt.")
    p_strip.add_argument("--out", required=True, help="Output stripped base checkpoint .pt.")
    p_strip.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Weight storage dtype (mel_mean/mel_std stay FP32; default: fp16).",
    )
    p_strip.add_argument(
        "--speakers",
        default=None,
        help="Optional comma-separated speaker names to retain in speaker_emb.weight.",
    )
    p_strip.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA.")
    p_strip.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        try:
            summary = validate_manifest(args.manifest, check_audio_exists=args.check_audio)
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": str(exc),
                            "violations": exc.violations,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2

        payload = {
            "ok": True,
            "total_records": summary.total_records,
            "speaker_ids": summary.speaker_ids,
            "provenance_counts": summary.provenance_counts,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Manifest OK: {summary.total_records} records, "
                f"{len(summary.speaker_ids)} speaker(s), provenance={summary.provenance_counts}"
            )
        return 0

    if args.command == "preprocess":
        try:
            summary = preprocess_dataset(
                args.manifest,
                args.cache_dir,
                bert_model_or_path=args.bert,
                runtime_dir=args.runtime_dir,
                trim_silence=not args.no_trim_silence,
                target_dbfs=args.target_dbfs,
                device=args.device,
                bert_batch_size=args.bert_batch_size,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2

        report = dataclasses.asdict(summary)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(
                f"Preprocessed {summary.kept_records}/{summary.total_records} records -> "
                f"{summary.cache_dir} ({summary.num_speakers} speaker(s), {summary.sample_rate} Hz)"
            )
        return 0

    if args.command == "train":
        try:
            summary = train_model(
                args.cache_dir,
                args.output_dir,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
                max_grad_norm=args.max_grad_norm,
                mel_loss_factor=args.mel_loss_factor,
                kl_loss_factor=args.kl_loss_factor,
                duration_loss_factor=args.duration_loss_factor,
                feature_loss_factor=args.feature_loss_factor,
                adversarial_loss_factor=args.adversarial_loss_factor,
                ola_loss_factor=args.ola_loss_factor,
                mel_loss_preset=args.mel_loss_preset,
                gan_loss=args.gan_loss,
                mrd_mode=args.mrd_mode,
                mrd_loss_coeff=args.mrd_loss_coeff,
                mpd_periods=(
                    tuple(int(p.strip()) for p in args.mpd_periods.split(",") if p.strip())
                    if args.mpd_periods
                    else None
                ),
                ema_decay=args.ema_decay,
                vocoder_lr_scale=args.vocoder_lr_scale,
                vocoder_only=args.vocoder_only,
                val_ratio=args.val_ratio,
                eval_interval=args.eval_interval,
                eval_samples=args.eval_samples,
                eval_prompts=args.eval_prompt,
                runtime_dir=args.runtime_dir,
                save_interval=args.save_interval,
                keep_last_checkpoints=args.keep_last_checkpoints,
                num_workers=args.num_workers,
                cache_in_memory=args.cache_in_memory,
                generator_activation=args.activation,
                vocoder_type=args.vocoder_type,
                vocoder_channels=args.vocoder_channels,
                vocos_dim=args.vocos_dim,
                vocos_layers=args.vocos_layers,
                flow_n_layers=args.flow_layers,
                segment_size=args.segment_size,
                resume_from=args.resume_from,
                finetune_from=args.finetune_from,
                device=args.device,
                amp=not args.no_amp,
                seed=args.seed,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2
        report = dataclasses.asdict(summary)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(
                f"Training finished at step {summary.steps_completed} ({summary.device}, "
                f"amp={summary.amp_dtype}): g={summary.final_g_loss:.4f} "
                f"d={summary.final_d_loss:.4f} mel={summary.final_mel_loss:.4f} -> "
                f"{summary.latest_checkpoint}"
            )
        return 0

    if args.command == "stitch-cfm":
        try:
            summary_scfm = augment_manifest_with_multisentence_stitching(
                args.manifest,
                args.out_manifest,
                args.wav_dir,
                stitch_ratio=args.stitch_ratio,
                max_sentences=args.max_sentences,
                max_duration_sec=args.max_duration,
                min_pause_sec=args.min_pause,
                max_pause_sec=args.max_pause,
                seed=args.seed,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(dataclasses.asdict(summary_scfm), indent=2, ensure_ascii=False))
        else:
            print(
                f"Stitched +{summary_scfm.stitched_records} multi-sentence clips "
                f"({summary_scfm.source_records} -> {summary_scfm.total_records}) -> "
                f"{summary_scfm.out_manifest}"
            )
        return 0

    if args.command == "preprocess-cfm":
        try:
            summary_pcfm = preprocess_cfm_dataset(
                args.manifest,
                args.cache_dir,
                bert_model_or_path=args.bert,
                runtime_dir=args.runtime_dir,
                trim_silence=not args.no_trim_silence,
                trim_pad_ms=args.trim_pad_ms,
                include_punct_bert=not args.no_punct_bert,
                target_dbfs=args.target_dbfs,
                device=args.device,
                bert_batch_size=args.bert_batch_size,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(dataclasses.asdict(summary_pcfm), indent=2, ensure_ascii=False))
        else:
            print(
                f"Preprocessed CFM {summary_pcfm.kept_records}/{summary_pcfm.total_records} -> "
                f"{summary_pcfm.cache_dir} ({summary_pcfm.num_speakers} spks, 50 Hz 80-Mel)"
            )
        return 0

    if args.command == "train-cfm":
        try:
            summary_tcfm = train_cfm_model(
                args.cache_dir,
                args.output_dir,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
                max_grad_norm=args.max_grad_norm,
                ema_decay=args.ema_decay,
                val_ratio=args.val_ratio,
                eval_interval=args.eval_interval,
                eval_samples=args.eval_samples,
                save_interval=args.save_interval,
                keep_last_checkpoints=args.keep_last_checkpoints,
                num_workers=args.num_workers,
                cache_in_memory=args.cache_in_memory,
                hift_weights=args.hift_weights,
                resume_from=args.resume_from,
                finetune_from=args.finetune_from,
                device=args.device,
                amp=not args.no_amp,
                seed=args.seed,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(dataclasses.asdict(summary_tcfm), indent=2, ensure_ascii=False))
        else:
            print(
                f"CFM finished at step {summary_tcfm.steps_completed} ({summary_tcfm.device}, "
                f"amp={summary_tcfm.amp_dtype}): total={summary_tcfm.final_total_loss:.4f} "
                f"cfm={summary_tcfm.final_cfm_loss:.4f} prior={summary_tcfm.final_prior_loss:.4f} "
                f"dur={summary_tcfm.final_duration_loss:.4f} -> {summary_tcfm.latest_checkpoint}"
            )
        return 0

    if args.command == "prepare-voice":
        try:
            summary_prep = prepare_voice_manifest(
                args.audio_dir,
                args.out,
                speaker_id=args.speaker,
                source_id=args.source_id,
                license_name=args.license,
                provenance=args.provenance,
                language=args.language,
                transcripts=args.transcripts,
                teacher_model_id=args.teacher_model,
                anti_distill_free=args.anti_distill_free,
                relative_paths=args.relative_paths,
            )
        except ComplianceError as exc:
            if args.json:
                print(
                    json.dumps(
                        {"ok": False, "error": str(exc), "violations": exc.violations},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"ok": True, **dataclasses.asdict(summary_prep)}, indent=2, ensure_ascii=False))
        else:
            print(
                f"Prepared compliant manifest: {summary_prep.written_records}/{summary_prep.total_audio_files} "
                f"utterances for speaker={summary_prep.speaker_id} -> {summary_prep.manifest}"
            )
        return 0

    if args.command == "strip-base":
        spk_filter = (
            [s.strip() for s in args.speakers.split(",") if s.strip()] if args.speakers else None
        )
        summary_strip = strip_cfm_base_checkpoint(
            args.checkpoint,
            args.out,
            dtype=args.dtype,
            speakers=spk_filter,
            use_ema=not args.no_ema,
        )
        if args.json:
            print(json.dumps(dataclasses.asdict(summary_strip), indent=2, ensure_ascii=False))
        else:
            print(
                f"Stripped v3 CFM base checkpoint ({summary_strip.dtype}, {summary_strip.num_speakers} spks): "
                f"{summary_strip.source_mb} MiB -> {summary_strip.out_mb} MiB ({summary_strip.out_checkpoint})"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
