---
name: kbertvits
description: Export KBertViTs ONNX voice models (`python -m kbertvits.export`), synthesize WAV audio or benchmark CPU/DirectML RTF with the zero-Python Node runtime (`runtime/cli.mjs` / `kbertvits-rt`), batch-run single-source ZH/EN G2P (`runtime/g2p-batch.mjs`), or embed `@kbertvits/runtime` into KBot/Electron with `AbortSignal` barge-in. Use when exporting checkpoints, generating speech WAVs, measuring desktop RTF/RSS, preprocessing ZH/EN phonemes, integrating Electron TTS, or verifying TTS license/data compliance. Do not use for WebUI hosting, FFmpeg transcoding, or training with NC/SA/unlicensed audio.
---

# KBertViTs Operations & Embedding Guide

KBertViTs is a clean-room, MPL-2.0 non-autoregressive ZH/EN TTS engine split into two stacks:
- `kbertvits/` (Python): acoustic backbone (`tiny-24k`), clean-room training MAS, and ONNX export.
- `runtime/` (Node ESM `>=22.13`, zero Python / PyTorch / FFmpeg): single-source ZH/EN G2P, `onnxruntime-node` streaming inference, and thin CLI.

## 1. Quickstart Commands

### Export ONNX Model Directory + Parity Gate + Benchmark (Python)

```powershell
python -m kbertvits.export --out <model-dir> [--checkpoint <ckpt.pt>] [--bert <local-dir-or-hf-id>] [--fp16] --verify --bench --provider cpu --json
```

Produces a flat 5-file model directory consumed directly by `runtime/` and KBot:
`config.json`, `vits_infer.onnx`, `modernbert.onnx` (optional), `tokenizer.json` (with ModernBERT), and `speakers.json`.
Parity gate (`--verify`) checks deterministic PyTorch vs ORT FP32 (`max_abs_diff < 1e-4`).

### Synthesize WAV (Zero-Python Node)

```powershell
node runtime/cli.mjs synth --model-dir <model-dir> --text "你好，API v0.1.39 准备就绪。" [--voice default] [--provider cpu|dml] [--length-scale 1.0] [--noise-scale 0.667] [--noise-scale-w 0.8] [--sdp-ratio 0.5] [--stream] --out out.wav --json
```

JSON fields returned: `command`, `out`, `sampleRate`, `durationSec`, `inferSec`, `rtf`, `wavBytes`, `voice`, `provider`, `stream`.

### Benchmark End-to-End Node RTF & RSS

```powershell
node runtime/cli.mjs bench --model-dir <model-dir> [--text "..."] [--voice default] [--provider cpu|dml] [--runs 5] [--warmup 1] --json
```

JSON fields returned: `command`, `modelDir`, `provider`, `voice`, `runs`, `warmup`, `sampleRate`, `meanInferSec`, `p95InferSec`, `audioSeconds`, `rtf`, `peakRssMb`.

### Single-Source ZH/EN G2P Batch (for Training & Parity)

```powershell
Get-Content utterances.jsonl | node runtime/g2p-batch.mjs > phones.jsonl
```

Reads `{"id": "...", "text": "..."}` JSONL on stdin and writes `{"id", "normText", "phoneIds", "word2ph", "segments"}` JSONL on stdout. Use this single JS source for training preprocessing so train and desktop inference share 100% identical phoneme IDs and `word2ph` alignments.

## 2. KBot / Electron Embedding (`@kbertvits/runtime`)

Import directly inside an Electron worker (e.g., `voice-inference-worker.mjs`), reusing host `onnxruntime-node` and `pinyin-pro`:

```js
import { createSynthesizer, encodeWavPcm16 } from "@kbertvits/runtime";

const synth = await createSynthesizer({
  modelDir,
  provider: "cpu", // or "dml" on Windows (auto-falls back to "cpu")
  intraOpNumThreads: 4,
});

const controller = new AbortController(); // call controller.abort() on user barge-in
try {
  for await (const chunk of synth.synthesizeStream(text, {
    voice: "default",
    signal: controller.signal,
  })) {
    // chunk: { clause, pcm: Float32Array, sampleRate, index, total, durationSec, inferSec }
    const wavBytes = encodeWavPcm16(chunk.pcm, chunk.sampleRate);
    postAudioChunk(wavBytes, chunk);
  }
} finally {
  await synth.close(); // always release ORT sessions before worker exit or dir cleanup
}
```

## 3. Compliance Guardrails (Non-Negotiable)

Verify provenance before adding dependencies, models, or audio:

- **Source & Dependencies** — read [`LICENSE`](../../LICENSE) (MPL-2.0), [`NOTICE`](../../NOTICE), and [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md):
  - Use strictly permissive packages (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `CC0-1.0`, `MPL-2.0`) and record every new package in `THIRD_PARTY_NOTICES.md`.
  - Keep audio I/O on pure-JS `encodeWavPcm16`, Python stdlib `wave`/`soundfile`/`scipy`, and pure-PyTorch STFT/Mel; exclude GPL/AGPL code, `torchaudio`, `torchcodec`, `av` (PyAV), and GPL FFmpeg builds.
- **Training & Distillation Audio** — read [`DATA_POLICY.md`](../../DATA_POLICY.md):
  - Train and distill exclusively with cleared public corpora (e.g., AISHELL-3 `Apache-2.0`, LibriTTS-R `CC-BY-4.0`), contracted first-party recordings, or `Apache-2.0`/`MIT` teacher distillation passing CER/quality/speaker-similarity gates.
  - Reject `CC-BY-NC-*` / `CC-BY-SA-*` checkpoints (e.g., `KdaiP/BertVITS2pp_finetuned`), unlicensed weights, game/anime/film rips, unconsented human voices, and commercial TTS API outputs.
  - Keep checkpoints, ONNX binaries, and audio datasets out of Git.
