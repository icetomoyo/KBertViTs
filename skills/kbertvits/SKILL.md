---
name: kbertvits
description: Export KBertViTs ONNX voice models (`python -m kbertvits.export`), audit/preprocess/train single-GPU voice models (`python -m kbertvits.train`), filter compliant synthetic teacher corpora (`python -m kbertvits.distill`), synthesize WAV audio or benchmark CPU/DirectML RTF with the zero-Python Node runtime (`runtime/cli.mjs` / `kbertvits-rt`), batch-run single-source ZH/EN G2P (`runtime/g2p-batch.mjs`), or embed `@kbertvits/runtime` into KBot/Electron with `AbortSignal` barge-in. Use when auditing manifests, preprocessing datasets, training or fine-tuning voices, filtering synthetic distillation audio, exporting checkpoints, generating speech WAVs, measuring desktop RTF/RSS, preprocessing ZH/EN phonemes, integrating Electron TTS, or verifying TTS license/data compliance. Do not use for WebUI hosting, FFmpeg transcoding, or training with NC/SA/unlicensed audio.
---

# KBertViTs Operations & Embedding Guide

KBertViTs is a clean-room, MPL-2.0 non-autoregressive ZH/EN TTS engine split into two stacks:
- `kbertvits/` (Python): acoustic backbones (`v3 OT-CFM + Apache-2.0 CosyVoice3 HiFTNet` and `v2 tiny-24k VITS`), clean-room training MAS, compliant single-GPU training & synthetic filtering, and ONNX export.
- `runtime/` (Node ESM `>=22.13`, zero Python / PyTorch / FFmpeg): single-source ZH/EN G2P, `onnxruntime-node` streaming inference (auto-detects `cfm_hift_v3` and legacy `vits_v2`), and thin CLI.

## 1. Quickstart Commands

### Export ONNX Model Directory + Parity Gate + Benchmark (Python)

```powershell
# v3 OT-CFM + Apache-2.0 CosyVoice3 HiFTNet (recommended, zero tremolo)
python -m kbertvits.export --checkpoint <cfm_ckpt.pt> --hift <hift.pt> --bert <modernbert-dir> --speakers kbot_lin,kbot_mio,kbot_chen,kbot_su --default-voice kbot_lin --quant int8-hybrid --out <model-dir> --verify --json

# Legacy v2 VITS
python -m kbertvits.export --out <model-dir> [--checkpoint <ckpt.pt>] [--bert <local-dir-or-hf-id>] [--fp16] --verify --bench --provider cpu --json
```

For v3 (`architecture: "cfm_hift_v3"`), writes `config.json`, `speakers.json`, `cfm_encoder.onnx`, `cfm_estimator.onnx`, `hift_vocoder.onnx`, and optional `modernbert.onnx` + `tokenizer.json`.
Parity gate (`--verify`) checks deterministic PyTorch vs ORT Mel-L1 parity (`cfm_hift_v3`) or waveform parity (`vits_v2`).

### Synthesize WAV (Zero-Python Node)

```powershell
node runtime/cli.mjs synth --model-dir <model-dir> --text "你好，API v3.0 准备就绪。" [--voice kbot_lin] [--provider cpu|dml] [--length-scale 1.0] [--n-steps 10] [--cfg-scale 0.7] [--temperature 0.667] [--seed 1234] [--stream] --out out.wav --json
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

### Compliant Training & Synthetic Distillation (Python, v0.2.0)

```powershell
# 1. Audit manifest.jsonl against DATA_POLICY.md (exits 2 on any NC/SA/commercial-API/rip violation)
python -m kbertvits.train audit --manifest <manifest.jsonl> [--check-audio] --json

# 2. Zero-FFmpeg audio conditioning (trim + -20 dBFS norm) + single-source JS G2P + ModernBERT cache
python -m kbertvits.train preprocess --manifest <manifest.jsonl> --cache-dir <cache-dir> [--bert <local-dir-or-hf-id>] --json

# 3. Single-GPU AMP pretraining or voice fine-tuning (EMA + BucketSampler + eval WAVs)
python -m kbertvits.train train --cache-dir <cache-dir> --output-dir <out-dir> [--max-steps 5000] [--batch-size 8] [--finetune-from <base.pt> --vocoder-lr-scale 0.25] [--resume-from <latest.pt>] --json

# 4. Filter open-licensed synthetic teacher candidates (signal quality + CER + speaker sim + Best-of-K -> manifest.jsonl)
python -m kbertvits.distill --candidates <candidates.jsonl> --out <manifest.jsonl> --teacher-model <id> --teacher-license Apache-2.0 --anti-distill-free [--max-cer 0.02] [--min-speaker-sim 0.75] --json
```

`kbertvits.distill` reads precomputed `asr_text` (and optional `speaker_sim`) fields from each candidate JSONL line in offline CLI mode, enforces `DATA_POLICY.md` before writing output, and verifies the resulting `manifest.jsonl` with `validate_manifest`.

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
