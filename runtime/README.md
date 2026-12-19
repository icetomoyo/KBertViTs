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
  `synthesize`, and `synthesizeStream` over `onnxruntime-node` (`cpu` / `dml`
  with CPU fallback) with `AbortSignal` barge-in cancellation.
- **Pure-JS WAV encoder** (`src/wav.mjs`): 44-byte RIFF/WAVE PCM16 mono encoder
  (`encodeWavPcm16`).
- **Thin CLI** (`cli.mjs` / bin `kbertvits-rt`): `synth` and `bench` subcommands
  with `--json` output.

## Quick Usage

```powershell
# Synthesize WAV
node runtime/cli.mjs synth --model-dir <model-dir> --text "你好，API v0.1.39 准备就绪。" --out out.wav --json

# Benchmark end-to-end RTF & RSS
node runtime/cli.mjs bench --model-dir <model-dir> --provider cpu --runs 5 --warmup 1 --json

# Batch G2P (JSONL stdin -> JSONL stdout)
Get-Content input.jsonl | node runtime/g2p-batch.mjs

# Run Node test suite (Seam 4 + Seam 5)
npm --prefix runtime test
```

## Hard Constraints

- **No** Python runtime, PyTorch, `transformers`, `av`, `torchcodec`, or GPL
  dependencies.
- All runtime dependencies must be permissive (`MIT`, `Apache-2.0`, `BSD-*`,
  `ISC`, `MPL-2.0`) and listed in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
