# AGENTS.md — KBertViTs Engineering & Compliance Rules

This repository (`KBertViTs`) is a **clean-room, MPL-2.0 licensed, commercial-safe**
non-autoregressive TTS engine developed by Wei Zhang (张伟) / KodaX-AI for
embedding into closed-source commercial desktop products (such as KBot) and
open-source distribution.

Every agent working in this repository MUST obey the rules below.

---

## 1. Non-Negotiable Compliance Guardrails

1. **Zero GPL / AGPL Contamination**:
   - NEVER copy code from `fishaudio/Bert-VITS2` (AGPL-3.0) or any GPL/AGPL repo.
   - When referencing `C:\Works\PubProj\BertVITS2pp` (MIT), **DO NOT** copy
     `models/modules/monotonic_align/core.py` (it closely mirrors AGPL-3.0
     `Bert-VITS2/monotonic_align/core.py`). Write `kbertvits/align/` cleanly
     from scratch using the standard MAS dynamic programming equations.
2. **Permissive Dependencies Only**:
   - Allowed licenses: `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`,
     `ISC`, `Unlicense`, `CC0-1.0`, `MPL-2.0`.
   - **NEVER** add `av` (PyAV), `torchcodec`, GPL FFmpeg builds, or any
     GPL/AGPL library. Use stdlib `wave` / `numpy` / `scipy` / `soundfile`
     (with dynamic linking awareness) for audio I/O.
   - Update `THIRD_PARTY_NOTICES.md` whenever adding a new dependency or
     adapting any MIT upstream module.
3. **Standard MPL-2.0 File Header**:
   - Every new source file MUST begin with:
     ```python
     # SPDX-License-Identifier: MPL-2.0
     # Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
     #
     # This Source Code Form is subject to the terms of the Mozilla Public
     # License, v. 2.0. If a copy of the MPL was not distributed with this
     # file, You can obtain one at https://mozilla.org/MPL/2.0/.
     ```
   - If a file adapts an approved MIT upstream file (e.g., from `BertVITS2pp`
     or `stable-audio-tools`), preserve the upstream copyright notice directly
     below the SPDX header.
4. **Weights & Audio Hygiene**:
   - NEVER commit checkpoints, ONNX weights, datasets, or copyrighted audio to Git.
   - NEVER use `KdaiP/BertVITS2pp_finetuned` (CC-BY-NC-SA-4.0), game voice rips,
     or commercial TTS API outputs for training. Follow `DATA_POLICY.md`.

---

## 2. Reference Audit Map (`C:\Works\PubProj\BertVITS2pp`)

Use this audit table when bootstrapping `kbertvits/` from the MIT reference
`C:\Works\PubProj\BertVITS2pp`:

| BertVITS2pp Path | Disposition | Notes |
| :--- | :--- | :--- |
| `models/model.py`, `text_encoder.py`, `posterior_encoder.py`, `flow.py`, `duration_predictor.py`, `generator.py`, `speaker_encoder.py`, `discriminator.py`, `loss.py` | **Adapt & Refactor (MIT)** | Parameterize `bert_channels` (256 for `ModernBERT-CJE-tiny`, 1024 for `large`) and sample rate (`24000` / `44100`). Keep inference path 100% ONNX-exportable. |
| `models/modules/transformer.py`, `wavenet.py`, `stable_audio.py`, `speaker_encoder.py`, `masking.py`, `segment_sampler.py`, `audio_utils.py` | **Adapt & Refactor (MIT)** | Preserve `stable-audio-tools` MIT attribution on `OobleckDecoder`/`SnakeBeta`. Remove any `torchaudio`/`torchcodec` coupling where pure PyTorch STFT/Mel suffices. |
| `models/modules/monotonic_align/*` | **DO NOT COPY — Clean-Room Rewrite** | Implement clean-room MAS in `kbertvits/align/` for training only; never import in inference. |
| `models/aligner.py` | **Split & Rewrite** | Put inference `alignment_from_durations` + `expand_prior` in inference-safe module (ONNX-friendly ops); keep training `Aligner` separate. |
| `tokenizer/gpt_sovits_tokenizer/*` | **Selective Clean Port (MIT)** | Start with minimal **ZH + EN** G2P & normalization only. Drop `pyopenjtalk-plus`, `SudachiPy`, `mecab-python3`, `g2pk2`, `ToJyutping` from core dependencies. Preserve RVC-Boss MIT notice. |
| `wrappers/inference.py`, `frontend.py`, `trainer.py`, `preprocessor.py` | **Re-architect** | Remove `av`, `torchcodec`, `Qwen3-ASR` coupling. Build clean typed APIs and streaming sentence synthesis. |
| `webui/*` | **DROP** | Not needed for `KBertViTs`. |

---

## 3. Architectural Priorities & Feature Roadmap

Design for **KBot desktop embedding** and **Agent-first operation (Core Library + thin CLI + Skill, zero WebUI, MCP deferred)** first. Keep it lean — avoid over-engineering. Full design: `docs/ARCHITECTURE.md`; tracked features: `docs/FEATURE_LIST.md`.

- **v0.1.0 — Desktop-Verified Engine & Zero-Python Runtime**:
  - `FEATURE_001` (**M0**): Clean acoustic backbone (focused on `tiny-24k`, `VITSConfig` parameterized for future `44k`/`large`, pure PyTorch Slaney Mel/STFT without `torchaudio`) + clean-room MAS in `kbertvits/align/` verified against brute-force reference.
  - `FEATURE_002` (**M1**): ONNX export (`modernbert.onnx` + `vits_infer.onnx`, `weight_norm` fused, dynamic axes, deterministic parity check) + real CPU / DirectML RTF & memory benchmark (validate desktop feasibility first).
  - `FEATURE_003` (**M2**): Single-source pure-JS ZH/EN G2P + zero-Python Node ESM `runtime/` (`onnxruntime-node`, `pinyin-pro`, streaming clause WAV synthesis compatible with KBot) + thin CLI (`synth`/`bench`) + `skills/kbertvits/SKILL.md`.
- **v0.2.0 — Compliant Single-GPU Training & Synthetic Filtering**:
  - `FEATURE_004` (**M3**): `DATA_POLICY.md`-validated `manifest.jsonl` + zero-FFmpeg preprocessing (batch-calling `runtime` G2P for 100% train/infer parity) + single-GPU AMP pretraining & voice fine-tuning (`kbertvits/train/`) + pragmatic synthetic audio CER/speaker-sim filtering script (`kbertvits/distill/`).

---

## 4. Development & Verification Standards

- Follow the `feature-manager` lifecycle (`docs/FEATURE_LIST.md` + `docs/features/v{VERSION}.md`): every feature goes through `/to-spec` → `/to-tickets` → implementation.
- Always write unit tests under `tests/` for every new module (model forward &
  infer shapes, clean-room MAS correctness, cross-language G2P golden parity,
  ONNX export parity, and compliance gate).
- Keep `runtime/` strictly free of `torch`, `torchaudio`, `transformers`, and
  FFmpeg dependencies, and align with KBot's built-in `onnxruntime-node` & `pinyin-pro`.
- Run a license check before merging new dependencies and keep
  `THIRD_PARTY_NOTICES.md` up to date.

---

## 5. Cloud Training Workflow (Google Drive + Colab GPU)

When full base-model training or multi-speaker fine-tuning is needed (beyond quick local smoke tests):

1. **Author & Verify Locally First**: Implement model/data/runtime changes and pass both `pytest` and `node --test` locally.
2. **Package Clean Repo Tarball & Turnkey Notebook**: Pack tracked source (`kbertvits/`, `runtime/`, `pyproject.toml`, etc., excluding `.venv/`, `node_modules/`, weights, datasets) into `kbertvits_repo_v<X>.tar.gz`, and generate a self-contained Colab notebook (`KBertViTs_v<X>_Colab.ipynb`) that:
   - Mounts Google Drive under `/content/drive/MyDrive/KBertViTs_v2/`,
   - Pulls datasets/pretrained weights on Colab's high-speed network,
   - Supports resumable checkpoints and status tracking (`results/status.json`),
   - **Tees ALL stdout/stderr and uncaught exception tracebacks live to `results/run.log` on Drive** (and writes `stage: "FAILED", error: ...` into `results/status.json` on any error), so the agent can inspect real-time progress and diagnose failures 100% autonomously even after the user closes the Colab browser tab,
   - Exports checkpoints / ONNX bundles / evaluation WAVs directly to Drive,
   - Waits 30s to flush Drive and calls `runtime.unassign()` automatically when finished.
3. **Upload via `gdrive` Plugin**: Upload the tarball and `.ipynb` (`--mime-type "application/vnd.google.colaboratory"`) directly to the user's `KBertViTs_v2` Drive folder and hand the user the direct Colab URL so they can select **G4 / A100 GPU** and click **Run all** (do NOT rely on `colab` CLI to snag GPUs).
4. **Monitor & Pull Back**: Monitor via `gdrive readonly download` on `results/status.json`, `results/run.log`, and `checkpoints/.../metrics.jsonl`, and check active Colab GPU assignment/balance via `ssh icetomoyo@192.168.1.249 'PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH" colab --auth adc sessions && colab --auth adc usage'` (use `--auth adc` over non-interactive SSH to avoid macOS keychain lock `-25308`). Once finished, pull back the exported ONNX bundle & eval WAVs locally and run desktop CPU/DirectML verification.
