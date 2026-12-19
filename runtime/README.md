# KBertViTs Desktop Runtime

Zero-Python, zero-PyTorch, zero-FFmpeg inference runtime designed for direct
embedding into desktop applications (such as KBot on Windows x64).

## Target Components

- **Inference backend**: `onnxruntime-node` (Node.js / Electron Worker) or
  lightweight native Rust/C++ ONNX Runtime wrapper supporting CPU and Windows
  DirectML execution providers.
- **Text frontend**: Deterministic lightweight ZH/EN G2P matching the exact
  phoneme vocabulary and `word2ph` alignment spec defined in
  `kbertvits/frontend/`.
- **Streaming synthesis**: Sentence/clause chunking with incremental PCM / WAV
  output for low time-to-first-audio.

## Hard Constraints

- **No** Python runtime, PyTorch, `transformers`, `av`, `torchcodec`, or GPL
  dependencies.
- All runtime dependencies must be permissive (`MIT`, `Apache-2.0`, `BSD-*`,
  `ISC`, `MPL-2.0`) and listed in `../THIRD_PARTY_NOTICES.md`.
