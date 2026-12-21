# KBertViTs Desktop Runtime (`@kbertvits/runtime`)

Zero-Python, zero-PyTorch, zero-FFmpeg pure-ESM Node runtime (`>=22.13`) designed
for direct embedding into desktop applications (such as KBot on Windows x64) and
Agent CLI workflows.

## Components

- **Single-source ZH/EN G2P** (`src/g2p.mjs`, `g2p-batch.mjs`): `pinyin-pro` +
  CMUdict (`cmu-pronouncing-dictionary`) with Mandarin tone sandhi, technical
  ZH/EN text normalization, clause splitting (`splitClauses`), and stdin/stdout
  JSONL batch mode for 100% train/inference parity.
- **ModernBERT tokenizer & alignment** (`src/tokenizer.mjs`): pure-JS HuggingFace
  `tokenizer.json` (BPE / WordPiece) loader with character-offset `word2ph`
  feature pooling.
- **Streaming ONNX Runtime synthesizer** (`src/synthesizer.mjs`): `createSynthesizer`,
  `resolveProviderCandidates`, `resolveDefaultIntraOpThreads`, `pickMelBucket`,
  `warmup`, `synthesize`, and `synthesizeStream` over `onnxruntime-node`
  (`auto | cpu | dml | cuda | coreml` with optional `deviceId`, DirectML hybrid
  CPU frontend + 320-frame Mel bucketing, and graceful multi-tier CPU fallback)
  plus `AbortSignal` step-level barge-in.
- **Pure-JS WAV encoder** (`src/wav.mjs`): 44-byte RIFF/WAVE PCM16 mono encoder
  (`encodeWavPcm16`).
- **Thin CLI** (`cli.mjs` / bin `kbertvits-rt`): `synth` and `bench` subcommands
  with `--json` output.

## Cross-Platform Hardware Acceleration (`provider: "auto"`)

`createSynthesizer({ modelDir, provider = "cpu", deviceId })` keeps `"cpu"` as default for backward compatibility; production apps should pass `provider: "auto"`:

| Platform | `provider: "auto"` Fallback Chain | Explicit Providers | Notes |
| :--- | :--- | :--- | :--- |
| **Windows (`win32`)** | `dml(deviceId)` → `dml` (default) → `cpu` (or `dml` → `cpu` if `deviceId` omitted) | `dml`, `cpu` | Works on NVIDIA / AMD / Intel GPUs with **zero CUDA install**. On dual-GPU laptops, pass discrete GPU `deviceId` (e.g. from Electron `app.getGPUInfo('basic')`). |
| **Linux (`linux`)** | `cuda(deviceId)` / `cuda` → `cpu` | `cuda`, `cpu` | Uses CUDA EP when local CUDA/cuDNN runtime is installed; otherwise falls back silently to CPU. |
| **macOS (`darwin`)** | `cpu` | `coreml` (experimental → `cpu`), `cpu` | Conservative CPU default avoids dynamic-shape CoreML compilation jitter until Apple Silicon benchmarks complete. |

All failed candidate sessions are released cleanly before falling back. Inspect `synth.provider` (`"dml" | "cuda" | "coreml" | "cpu"`), `synth.deviceId` (`number | null`), and `synth.melBuckets` (`readonly number[] | null`). On Windows DirectML, `cfm_hift_v3` automatically keeps lightweight `modernbert` / `cfm_encoder` on CPU and pads `cfm_estimator` / `hift_vocoder` to fixed Mel buckets (`[320, 512]`, slicing exact PCM) so clauses share a single pre-compiled GPU graph; call `await synth.warmup({ voice, signal })` once after startup for zero cold-compile delay on the first utterance.

## Quick Usage

```powershell
# Synthesize WAV (recommended: --provider auto; optional --device-id <int> for multi-GPU)
node runtime/cli.mjs synth --model-dir <model-dir> --provider auto --text "你好，API v3.0 准备就绪。" --out out.wav --json

# Benchmark end-to-end RTF & RSS
node runtime/cli.mjs bench --model-dir <model-dir> --provider auto --runs 5 --warmup 1 --json

# Batch G2P (JSONL stdin -> JSONL stdout)
Get-Content input.jsonl | node runtime/g2p-batch.mjs

# Run Node test suite (Seam 4 + Seam 5 + cross-platform fallback)
npm --prefix runtime test
```

## Hard Constraints

- **No** Python runtime, PyTorch, `transformers`, `av`, `torchcodec`, or GPL
  dependencies.
- All runtime dependencies must be permissive (`MIT`, `Apache-2.0`, `BSD-*`,
  `ISC`, `MPL-2.0`) and listed in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
