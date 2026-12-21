# Third-Party Notices & Clean-Room Boundary

`KBertViTs` is designed from Day 1 to maintain a **clean, auditable, commercial-safe**
dependency and code provenance boundary.

- **Allowed upstream / dependency licenses**: `MIT`, `Apache-2.0`, `BSD-2-Clause`,
  `BSD-3-Clause`, `ISC`, `Unlicense`, `CC0-1.0`, `MPL-2.0`.
- **Strictly prohibited in this repository**: `GPL-*`, `AGPL-*`, `SSPL`,
  `CC-BY-NC-*`, `CC-BY-SA-*` (for code/weights intended for proprietary
  distribution), and unlicensed/all-rights-reserved third-party code or audio.

---

## 1. Upstream Open-Source Projects (MIT)

When modules derived from or inspired by the following MIT-licensed projects
are incorporated into `KBertViTs`, their original copyright notices and MIT
license terms are preserved below and in file-level headers.

### 1.1 BertVITS2pp (MIT)

- Upstream: https://github.com/KdaiP/BertVITS2pp
- Scope of reference/adaptation: Acoustic model architecture design
  (RoPE/QK-Norm Transformer, AdaLN-Zero Flow, Transformer Duration Predictor,
  OobleckDecoder integration, ModernBERT text conditioning), inference/training
  structure.
- **Explicit Exclusions (NOT imported into KBertViTs)**:
  - `models/modules/monotonic_align/core.py` (excluded due to similarity to
    AGPL-3.0 `Bert-VITS2/monotonic_align/core.py`; KBertViTs uses a
    clean-room implementation for training alignment and removes MAS entirely
    from inference).
  - `webui/` (excluded).
  - `torchcodec` and `av` / FFmpeg-coupled audio I/O paths (excluded).
  - HuggingFace checkpoints (`KdaiP/BertVITS2pp_finetuned` is CC-BY-NC-SA-4.0;
    `KdaiP/BertVITS2pp_pretrained` has no explicit license) are **NOT** bundled
    or depended upon for commercial distribution.

```text
MIT License

Copyright (c) 2026 KdaiP

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.2 GPT-SoVITS Tokenizer / Text Frontend (MIT)

- Upstream: https://github.com/RVC-Boss/GPT-SoVITS
- Scope of reference/adaptation: Minimal Chinese/English G2P & text
  normalization rules (only permissive, audited subsets; Japanese/Korean heavy
  external dependencies excluded from the core desktop runtime unless added as
  optional extras).

```text
MIT License

Copyright (c) 2024 RVC-Boss

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.3 Stable Audio Tools (MIT)

- Upstream: https://github.com/Stability-AI/stable-audio-tools
- Scope of reference/adaptation: `OobleckDecoder` / `SnakeBeta` waveform
  generator architecture code (MIT-licensed source code only; no Stability AI
  Community License weights are used).

```text
MIT License

Copyright (c) 2023 Stability AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.4 ModernBERT-CJE (MIT)

- Upstream: https://github.com/KdaiP/ModernBERT-CJE
- Weights: `KdaiP/ModernBERT-CJE-tiny` (MIT) and `KdaiP/ModernBERT-CJE-large` (MIT)
- Scope: Optional multilingual text feature encoder (`transformers` / `safetensors`).

### 1.5 VITS (MIT)

- Upstream: https://github.com/jaywalnut310/vits
- Scope: Foundational VITS acoustic architecture concepts (WaveNet posterior
  encoder, normalizing flow, multi-period discriminator, KL/GAN losses).

### 1.6 Fun-CosyVoice3 / CosyVoice HiFTNet Vocoder (Apache-2.0)

- Upstream: https://github.com/FunAudioLLM/CosyVoice
- Weights: `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` (`hift.pt`, Apache-2.0)
- Scope of reference/adaptation: `CausalHiFTGenerator`, `CausalConvRNNF0Predictor`,
  `SourceModuleHnNSF`, `SineGen2`, and causal Conv1d blocks adapted in
  `kbertvits/model/hift.py` for ONNX-exportable 24 kHz Mel-to-waveform synthesis.

```text
Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### 1.7 Matcha-TTS (MIT)

- Upstream: https://github.com/shivammehta25/Matcha-TTS
- Scope: Optimal-Transport Conditional Flow Matching (OT-CFM) Mel acoustic
  modeling formulation and Gaussian MAS alignment-to-Mel concepts.

---

## 2. Dependency License Ledger

Every newly added Python, Node.js, or native dependency MUST be recorded below
before merging.

| Package | Role | License | Status |
| :--- | :--- | :--- | :--- |
| `torch` | Training / ONNX export | BSD-3-Clause | Allowed (training/export only; excluded from desktop runtime) |
| `transformers` | ModernBERT loading & export | Apache-2.0 | Allowed (training/export only) |
| `numpy` | Array math | BSD-3-Clause | Allowed |
| `scipy` | Signal processing / resampling | BSD-3-Clause | Allowed |
| `soundfile` | Audio I/O (WAV/FLAC via libsndfile LGPL-2.1 dynamic) | BSD-3-Clause (wrapper) | Allowed (verify LGPL dynamic linking if bundled; prefer stdlib `wave` for pure PCM/WAV in desktop runtime) |
| `onnx` | ONNX model serialization | Apache-2.0 | Allowed |
| `onnxruntime` / `onnxruntime-node` | Desktop CPU / DirectML inference | MIT | Allowed (primary desktop runtime) |
| `numba` | Optional clean-room MAS JIT acceleration (training only) | BSD-2-Clause | Allowed (optional training extra) |
| `pinyin-pro` | Single-source Node ESM Chinese G2P (`runtime/`) | MIT | Allowed (aligned with KBot desktop) |
| `cmu-pronouncing-dictionary` | Node ESM English pronunciation dictionary (`runtime/`, CMUdict data) | ISC (wrapper) / BSD-2-Clause (CMUdict data) | Allowed |
| `pypinyin` | Chinese G2P (optional reference only; not used in `runtime/`) | MIT | Allowed |
| `jieba` | Chinese word segmentation (optional reference only; not used in `runtime/`) | MIT | Allowed |
| `cmudict` | English pronunciation dictionary (optional reference only; not used in `runtime/`) | BSD-2-Clause | Allowed |
| `openai/whisper-small` *(model weights via `transformers`)* | Zero-FFmpeg ASR round-trip CER quality gate (`kbertvits/distill/asr_scorer.py`, offline training only) | MIT | Allowed (optional distillation QA only; excluded from desktop runtime) |
| `qwen-tts` + `Qwen/Qwen3-TTS-12Hz-1.7B-Base` *(isolated `.venv-teacher` only)* | Optional offline Zero-Shot teacher for 15s voice augmentation (`kbertvits/distill/teacher_worker.py`) | Apache-2.0 | Allowed (strictly isolated in optional `.venv-teacher`; never installed into main `.venv` or desktop runtime) |

> **Hard Gate**: Do NOT add `av` (PyAV), `torchcodec`, `ffmpeg-python` with GPL
> binaries, or any `GPL`/`AGPL` package to this repository.
