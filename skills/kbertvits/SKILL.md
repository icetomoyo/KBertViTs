---
name: kbertvits
description: Synthesize 24 kHz ZH/EN speech or benchmark desktop CPU/DirectML RTF with the zero-Python Node runtime (`runtime/cli.mjs` / `kbertvits-rt`), pop up a minimal 15-second local voice recorder (`node runtime/cli.mjs record`), clone authorized voices in 15 seconds via isolated open-teacher augmentation + v3 OT-CFM fine-tuning (`python -m kbertvits.distill clone|augment|score-asr|filter`), customize studio voice folders (`python -m kbertvits.train prepare-voice`, `preprocess-cfm`, `train-cfm`, `strip-base`), export `int8-hybrid` ONNX bundles (`python -m kbertvits.export`), or embed `@kbertvits/runtime` into KBot/Electron with `AbortSignal` barge-in. Use for offline TTS synthesis, RTF benchmarking, 15s voice cloning, popup recording, voice fine-tuning, ONNX export, single-source ZH/EN G2P, Electron TTS integration, or TTS compliance auditing. Do not use for persistent WebUI hosting, FFmpeg transcoding, inference-time zero-shot cloning, or NC/SA/unlicensed audio.
---

# KBertViTs — AI-Native Operations & Voice Customization Guide

KBertViTs is a clean-room, **MPL-2.0**, zero-WebUI, agent-first bilingual (`zh` / `en` / `zh-en`) TTS engine split into two stacks:
- `runtime/` (Node ESM `>=22.13`, **zero Python / PyTorch / FFmpeg**): single-source ZH/EN G2P (`pinyin-pro` + `CMUdict`), `onnxruntime-node` streaming inference (`cfm_hift_v3` & legacy `vits_v2`), `AbortSignal` step-level barge-in, and thin `--json` CLI.
- `kbertvits/` (Python): `v3` decoupled **ModernBERT + Clean-Room MAS + 10-Step OT-CFM + Apache-2.0 Fun-CosyVoice3 HiFTNet** training, voice fine-tuning, `DATA_POLICY.md` manifest auditing, and `int8-hybrid` ONNX export.

---

## 1. Zero-Python Synthesis & Benchmarking (Node)

```powershell
# Download 144.77 MiB 4-voice offline ONNX bundle (HuggingFace or ModelScope)
hf download icetomoyo/kbertvits-v3-4spk --local-dir ./kbertvits-v3-4spk
# or: modelscope download --model icetomoyo/kbertvits-v3-4spk --local_dir ./kbertvits-v3-4spk

# Synthesize 24 kHz WAV (provider: auto|cpu|dml|cuda|coreml; optional --device-id, --pause-scale)
node runtime/cli.mjs synth `
  --model-dir ./kbertvits-v3-4spk `
  --provider auto --voice kbot_lin `
  --text "你好，本地离线语音引擎已经就绪。API v3.1 准备完毕！" `
  --out out.wav --json

# Benchmark end-to-end RTF & peak RSS (auto / cpu / dml / cuda / coreml)
node runtime/cli.mjs bench `
  --model-dir ./kbertvits-v3-4spk `
  --provider auto --threads 4 --runs 5 --warmup 1 --json
```

Built-in voices in `kbertvits-v3-4spk`: `kbot_lin` (default ZH/EN female), `kbot_mio` (warm ZH/ZH-EN female), `kbot_chen` (steady ZH/EN male), `kbot_su` (lively ZH/ZH-EN female).

---

## 2. 15-Second Voice Cloning (Agent-Driven Popup Recorder + Isolated Open Teacher -> 145 MiB ONNX)

**Agent Execution Protocol (NEVER dump CLI commands for the user to run manually)**:
When a user asks to clone their voice (e.g., *"帮我克隆我的声音"* / *"clone my voice"*):
1. Confirm the desired voice ID (e.g. `my_voice`) and authorization (`self` or `licensed_actor`).
2. Check whether `.venv-teacher` exists; if missing, create and populate it yourself (keep main `.venv` untouched).
3. **Run `node runtime/cli.mjs record ...` yourself** so the minimal 24 kHz browser window pops up automatically on the user's screen, and tell the user to record 1–3 clips (~15s) or drag in a clean WAV and click **完成并保存**.
4. Once `record` exits with JSON (`cancelled: false`), **automatically run `python -m kbertvits.distill clone ...` yourself** through augmentation, Whisper CER filtering, single-GPU fine-tuning, ONNX export, and preview WAV synthesis, then hand the user the final ONNX bundle and playable preview WAV.

```powershell
# One-time setup (Agent runs if .venv-teacher is missing; keeps main .venv clean)
uv venv .venv-teacher --python 3.12
uv pip install --python .venv-teacher/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match torch==2.14.1+cu130 qwen-tts soundfile

# Step A: Agent pops up the 24 kHz browser recorder for the user (closes automatically on Finish)
node runtime/cli.mjs record `
  --out ./work/my_voice_rec `
  --speaker my_voice `
  --mode clone --json

# Step B: Agent runs one-stop clone (augment -> Whisper CER filter -> preprocess -> train -> export ONNX + preview WAV)
python -m kbertvits.distill clone `
  --speaker my_voice `
  --consent self `
  --record-dir ./work/my_voice_rec `
  --work-dir ./work/my_voice_clone `
  --out-onnx ./exports/my_voice_onnx `
  --base-ckpt ./exports/release/kbertvits-v3.1-base/kbertvits-v3.1-base.pt `
  --hift ./pretrained/cosyvoice3-hift/hift.pt `
  --count 120 --max-steps 1500 --quant int8-hybrid --json
```

Tip: Pass `--record` directly to `python -m kbertvits.distill clone` to launch the popup recorder automatically, or pass `--ref-audio ./clip.wav --ref-text "exact text"` if you already have a clean 10–20s WAV. For multi-sentence direct studio recording without a teacher, run `node runtime/cli.mjs record --out ./my_voice_wavs --speaker my_voice --mode studio --preset quick --json` and follow Section 3 below.

---

## 3. Direct Studio Voice Fine-Tuning (Single GPU, No Teacher)

KBertViTs v3.1 customizes new voices via **single-GPU fine-tuning** from the compact EMA base checkpoint (`kbertvits-v3.1-base.pt`, `134.91 MiB` FP16) rather than inference-time zero-shot cloning. Prepare a folder of authorized `.wav`/`.flac`/`.ogg` clips paired with `<stem>.txt` sidecars (or a TSV/CSV/JSONL `--transcripts` file), then run the 4-step pipeline:

```powershell
# 1. Build & validate a DATA_POLICY.md-compliant manifest.jsonl from your voice folder
python -m kbertvits.train prepare-voice `
  --audio-dir ./my_voice_wavs `
  --out ./work/manifest.jsonl `
  --speaker my_voice `
  --source-id my_studio_recording_v1 `
  --license Commercial-Licensed `
  --provenance licensed_actor `
  --language auto --json

# 2. Zero-FFmpeg 50 Hz 80-Mel + single-source JS G2P + ModernBERT feature cache
python -m kbertvits.train preprocess-cfm `
  --manifest ./work/manifest.jsonl `
  --cache-dir ./work/cfm_cache `
  --bert KdaiP/ModernBERT-CJE-tiny --json

# 3. Single-GPU AMP fine-tuning from kbertvits-v3.1-base.pt (zero GAN instability)
python -m kbertvits.train train-cfm `
  --cache-dir ./work/cfm_cache `
  --output-dir ./work/cfm_ckpt `
  --finetune-from ./kbertvits-v3.1-base.pt `
  --max-steps 2000 --batch-size 16 --learning-rate 1e-4 `
  --cache-in-memory --save-interval 500 --json

# 4. Export compact int8-hybrid ONNX bundle + PyTorch vs ORT Mel-L1 parity gate
python -m kbertvits.export `
  --checkpoint ./work/cfm_ckpt/checkpoint_latest.pt `
  --hift ./pretrained/cosyvoice3-hift/hift.pt `
  --bert KdaiP/ModernBERT-CJE-tiny `
  --speakers my_voice --default-voice my_voice `
  --quant int8-hybrid --out ./exports/my_voice_onnx --verify --json
```

Optional helpers:
- **Strip a compact fine-tuning base checkpoint** from a full training checkpoint (removes optimizer/scheduler states):
  ```powershell
  python -m kbertvits.train strip-base --checkpoint <full_ckpt.pt> --out kbertvits-v3.1-base.pt --dtype fp16 --json
  ```
- **Audit any existing manifest** against `DATA_POLICY.md` (exits `2` on any NC/SA/commercial-API/rip violation):
  ```powershell
  python -m kbertvits.train audit --manifest <manifest.jsonl> --check-audio --json
  ```
- **Filter open-licensed synthetic teacher corpora** (CER + RMS/clipping + speaker similarity + Best-of-K):
  ```powershell
  python -m kbertvits.distill --candidates <candidates.jsonl> --out <manifest.jsonl> --teacher-model <id> --teacher-license Apache-2.0 --anti-distill-free --max-cer 0.02 --json
  ```
- **Batch single-source JS G2P** (`{"id","text"}` JSONL stdin → `{"id","normText","phoneIds","word2ph","segments"}` JSONL stdout):
  ```powershell
  Get-Content utterances.jsonl | node runtime/g2p-batch.mjs > phones.jsonl
  ```

---

## 4. Electron / KBot In-Process Embedding (`@kbertvits/runtime`)

```js
import { createSynthesizer, encodeWavPcm16 } from "@kbertvits/runtime";

const synth = await createSynthesizer({
  modelDir,
  provider: "auto", // Win: dml(deviceId)->dml->cpu | Linux: cuda->cpu | macOS: cpu (explicit "coreml" supported)
  deviceId,         // optional non-negative GPU adapter index (e.g. discrete GPU on dual-GPU laptops)
  intraOpNumThreads: 4,
});

const controller = new AbortController(); // call controller.abort() for instant barge-in
try {
  for await (const chunk of synth.synthesizeStream(text, {
    voice: "kbot_lin",
    signal: controller.signal, // checked between clauses AND before every ODE step
  })) {
    const wavBytes = encodeWavPcm16(chunk.pcm, chunk.sampleRate);
    postAudioChunk(wavBytes, chunk);
  }
} finally {
  await synth.close(); // always release ORT sessions before worker exit or dir cleanup
}
```

---

## 5. Non-Negotiable Compliance Guardrails

- **Source & Dependencies** — [`LICENSE`](../../LICENSE) (`MPL-2.0`), [`NOTICE`](../../NOTICE), [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md):
  - Strictly permissive dependencies (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `Unlicense`, `CC0-1.0`, `MPL-2.0`).
  - Zero GPL/AGPL code, zero `torchaudio`, `torchcodec`, `av` (PyAV), or GPL FFmpeg builds.
- **Training & Voice Data** — [`DATA_POLICY.md`](../../DATA_POLICY.md):
  - Train and customize exclusively with cleared public corpora (`AISHELL-3` Apache-2.0, `LibriTTS-R` CC-BY-4.0), signed/authorized recordings, or `Apache-2.0`/`MIT` open-teacher distillation passing CER/quality gates.
  - Reject `CC-BY-NC-*` / `CC-BY-SA-*` checkpoints, unlicensed weights, game/anime/film rips, unconsented voices, and commercial TTS API outputs.
  - Keep checkpoints, ONNX binaries, and audio datasets out of Git.
