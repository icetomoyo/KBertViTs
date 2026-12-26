# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Package self-contained HuggingFace & ModelScope release directories for KBertViTs v3.

Builds three gitignored staging folders under ``exports/release/``:
  1. ``kbertvits-v3-4spk-hf/``          — HuggingFace upload-ready ONNX bundle + audio samples + HF README.md
  2. ``kbertvits-v3-4spk-modelscope/``  — ModelScope upload-ready ONNX bundle + audio samples + CN README.md
  3. ``kbertvits-v3-base/``             — Compact FP16 EMA fine-tuning base checkpoint (132.58 MiB) + README.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_DIR = ROOT / "exports" / "kbot_4spk_v3_1_onnx"
DEFAULT_BASE_CKPT = ROOT / "exports" / "release" / "kbertvits-v3.1-base" / "kbertvits-v3.1-base.pt"
DEFAULT_RELEASE_ROOT = ROOT / "exports" / "release"

ONNX_BUNDLE_FILES: tuple[str, ...] = (
    "modernbert.onnx",
    "tokenizer.json",
    "cfm_encoder.onnx",
    "cfm_estimator.onnx",
    "hift_vocoder.onnx",
    "speakers.json",
    "config.json",
)

SAMPLE_SOURCES: list[tuple[str, Path]] = [
    ("kbot_lin_mix_pr.wav", ROOT / "outputs" / "kbot_v3_1_release_samples" / "kbot_lin_v3_1_mix.wav"),
    ("kbot_mio_warm.wav", ROOT / "outputs" / "kbot_v3_1_release_samples" / "kbot_mio_v3_1_warm.wav"),
    ("kbot_chen_en.wav", ROOT / "outputs" / "kbot_v3_1_release_samples" / "kbot_chen_v3_1_en.wav"),
    ("kbot_su_lively.wav", ROOT / "outputs" / "kbot_v3_1_release_samples" / "kbot_su_v3_1_lively.wav"),
    ("kbot_lin_multiline.wav", ROOT / "outputs" / "kbot_v3_1_release_samples" / "kbot_lin_v3_1_multiline.wav"),
    ("prosody_v3_1_lin.wav", ROOT / "outputs" / "kbot_v3_1_node_verify" / "v3_1_lin_single.wav"),
    ("prosody_v3_0_lin.wav", ROOT / "outputs" / "kbot_v3_1_node_verify" / "v3_0_lin_compare.wav"),
    ("ab_01_zh_kbertvits.wav", ROOT / "outputs" / "ab_vs_moss" / "01_zh_assistant_kbertvits_v3_cpu.wav"),
    ("ab_01_zh_moss_nano.wav", ROOT / "outputs" / "ab_vs_moss" / "01_zh_assistant_moss_nano_int8_cpu.wav"),
    ("ab_02_mix_kbertvits.wav", ROOT / "outputs" / "ab_vs_moss" / "02_zh_en_tech_kbertvits_v3_cpu.wav"),
    ("ab_02_mix_moss_nano.wav", ROOT / "outputs" / "ab_vs_moss" / "02_zh_en_tech_moss_nano_int8_cpu.wav"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def render_hf_readme(file_ledger: dict[str, dict[str, Any]], total_mib: float, repo_id: str) -> str:
    rows = []
    roles = {
        "modernbert.onnx": ("Per-channel INT8 / FP32", "ModernBERT-CJE-tiny semantic encoder w/ punct BERT (MIT)"),
        "cfm_encoder.onnx": ("**FP16** / FP32", "8L RoPE TextEncoder + 2L Transformer Prosody DP (0-frame drift)"),
        "cfm_estimator.onnx": ("Per-channel INT8 / FP32", "8L 384d OT-CFM DiT velocity estimator (10-Step)"),
        "hift_vocoder.onnx": ("**FP16 (F0 FP32)** / FP32", "Fun-CosyVoice3 HiFTNet 24 kHz vocoder (Apache-2.0)"),
        "tokenizer.json": ("JSON", "Pure-JS HuggingFace tokenizer vocabulary"),
        "speakers.json": ("FP32 512-d × 4", "4 locked commercial-clean KBot voices"),
        "config.json": ("JSON", "`architecture: cfm_hift_v3`, `prosody_version: 2`, Mel stats & defaults"),
    }
    for name in ONNX_BUNDLE_FILES:
        info = file_ledger[name]
        prec, role = roles[name]
        rows.append(
            f"| `{name}` | `{info['size_mib']:.2f}` | {prec} | `{info['sha256'][:16]}` | {role} |"
        )
    table_md = "\n".join(rows)

    return f"""---
license: mpl-2.0
language:
  - zh
  - en
library_name: onnx
pipeline_tag: text-to-speech
tags:
  - tts
  - text-to-speech
  - onnx
  - zero-python
  - nodejs
  - electron
  - ot-cfm
  - flow-matching
  - hiftnet
  - modernbert
  - bilingual
  - code-switching
  - real-time
---

# KBertViTs v3.1 · 145 MB Natural-Cadence Bilingual TTS (2.2× CPU · up to 35× GPU)

<p>
  <a href="https://github.com/icetomoyo/KBertViTs"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-icetomoyo%2FKBertViTs-171717?style=flat-square&logo=github" /></a>
  <a href="https://modelscope.cn/models/{repo_id}"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-%E5%9B%BD%E5%86%85%E9%AB%98%E9%80%9F%E9%95%9C%E5%83%8F-624AFF?style=flat-square" /></a>
  <img alt="Bundle {total_mib:.2f} MiB" src="https://img.shields.io/badge/Offline%20Bundle-{total_mib:.2f}%20MiB%20ONNX-0062CC?style=flat-square" />
  <img alt="Speed 2.2x CPU to 35x GPU" src="https://img.shields.io/badge/Speed-2.2%C3%97%20CPU%20%C2%B7%204%C3%97%20iGPU%20%C2%B7%20up%20to%2035%C3%97%20GPU-166534?style=flat-square" />
  <img alt="License MPL-2.0" src="https://img.shields.io/badge/License-MPL--2.0-166534?style=flat-square" />
</p>

<img alt="KBertViTs v3.1 Overview" src="assets/hero-light.svg" width="100%" />

**`{repo_id}`** (`v3.1`, requires `@kbertvits/runtime >= 0.1.3`) is a compact (`110.85M` params, **`{total_mib:.2f} MiB`**), commercial-safe **Mandarin / English / Code-Switching (`zh-en`)** 24 kHz non-autoregressive TTS model (**ModernBERT-CJE-tiny + 2L RoPE Transformer Prosody DP + 10-Step OT-CFM + Apache-2.0 Fun-CosyVoice3 HiFTNet**). Compared to `v3.0`, **`v3.1` upgrades multi-sentence cadence, breathing, and newline/paragraph pauses** natively via a full-utterance Transformer duration predictor, contextual punctuation ModernBERT features, `SP`/`;` pause tiers, and multi-sentence training — delivering **`2.2×–2.8×` real-time on pure CPU**, **`4.0×` on Intel iGPU**, and **up to `35×` on RTX 5080 DirectML** (`Mel-L1 Δ = 0.0155`, duration diff `0.0` frames).

**`{repo_id}`（`v3.1` 自然韵律版，需配套 `@kbertvits/runtime >= 0.1.3`）** 是轻量高速、可商用的**中英双语 / 混读** 24 kHz 非自回归语音合成模型（`110.85M` 参数，完整四音色包 **`{total_mib:.2f} MiB`**）：升级全句 RoPE Transformer 韵律时长预测器与标点 ModernBERT 语义特征，原生掌握两三句连读的自然停顿与换气，同时支持列表单换行与空行分段停顿。完整源码与 15 秒一键克隆 CLI 见 [GitHub: icetomoyo/KBertViTs](https://github.com/icetomoyo/KBertViTs)。

---

## Audio Samples / v3.1 自然停顿、四音色与对比试听 (`24 kHz`, Pure Node Runtime)

All clips below were synthesized directly by `node runtime/cli.mjs` (`v0.1.3`) with zero post-processing:

### v3.1 Natural Multi-Sentence Pauses &amp; Built-in 4 Commercial-Clean Voices

| Voice / Showcase | Role &amp; Languages | Audition (`24 kHz` WAV) |
|---|---|---|
| **`kbot_lin`** *(default)* | Lin (林清) · Multi-sentence ZH-EN + `：` / `、` pauses | <audio controls src="samples/kbot_lin_mix_pr.wav"></audio> |
| **`kbot_mio`** | Mio (暖暖) · Warm 3-sentence conversational cadence | <audio controls src="samples/kbot_mio_warm.wav"></audio> |
| **`kbot_chen`** | Chen (陈默) · Steady multi-sentence EN + colon/comma pauses | <audio controls src="samples/kbot_chen_en.wav"></audio> |
| **`kbot_su`** | Su (苏悦) · Lively 2-sentence expressive rhythm | <audio controls src="samples/kbot_su_lively.wav"></audio> |
| **`kbot_lin` · Multi-line &amp; Paragraph** | Heading + unpunctuated `\n` list + `\n\n` paragraph + 2 sentences | <audio controls src="samples/kbot_lin_multiline.wav"></audio> |

### v3.0 vs v3.1 Cadence Comparison (Same 3-Sentence Prompt, Same Seed)

| Prompt | `KBertViTs v3.1` *(Native Pauses &amp; Breath)* | `KBertViTs v3.0` *(Previous Conv1d DP)* |
|---|---|---|
| `"好的。我马上帮你处理，大概两分钟就能跑完。你先喝口水歇一会儿吧！"` | `6.04s` (`+0.68s` natural inter-sentence breath)<br/><audio controls src="samples/prosody_v3_1_lin.wav"></audio> | `5.36s` (tighter transitions)<br/><audio controls src="samples/prosody_v3_0_lin.wav"></audio> |

### Head-to-Head A/B vs `MOSS-TTS-Nano-INT8` (Same Machine, Same Node Process, 4T CPU)

| Prompt | `KBertViTs v3` (`Non-AR`) | `MOSS-TTS-Nano-INT8` (`375.93 MiB`, AR) |
|---|---|---|
| **Case 1 · ZH Assistant** ("你好，我是你的本地离线语音助手...") | `3.27s` CPU 4T / `204ms` RTX 5080 DML · `5.74s` audio<br/><audio controls src="samples/ab_01_zh_kbertvits.wav"></audio> | `5.59s` CPU 4T · `9.04s` audio (`+57%` drag)<br/><audio controls src="samples/ab_01_zh_moss_nano.wav"></audio> |
| **Case 2 · ZH-EN Tech Mix** ("今天的 PR review 已经整理好了，API v3.0...") | `4.35s` CPU 4T / `759ms` RTX 5080 DML (`512f`) · `7.26s` audio<br/><audio controls src="samples/ab_02_mix_kbertvits.wav"></audio> | `5.82s` CPU 4T · `8.96s` audio<br/><audio controls src="samples/ab_02_mix_moss_nano.wav"></audio> |

---

## Benchmarks / 跨平台实测性能对比 (`v0.1.1`)

<img alt="KBertViTs v3 vs MOSS-TTS-Nano-INT8 Benchmarks" src="assets/benchmarks-light.svg" width="100%" />

### Cross-Platform 5-Sentence Continuous Synthesis (`1.50 s – 6.14 s`, `provider: "auto"` + `warmup()`)

| Platform &amp; Hardware | Load | Warmup | Steady Latency (per Sentence) | Best RTF (`6.14 s`) |
|---|---:|---:|---|---|
| **Windows · NVIDIA RTX 5080** (`DirectML dev 0`) | `1.81 s` | `1.42 s` | **`169–176 ms`** *(320f bucket, 0 jitter)* | **`0.029`** (**`35×` RT**) |
| **Windows · Intel iGPU** (`DirectML dev 1`) | `2.50 s` | `7.60 s` | **`1,477–1,535 ms`** *(320f bucket, 0 jitter)* | **`0.250`** (**`4.0×` RT**) |
| **Linux aarch64** (Colima Docker 6 vCPU, `CPU 6T`) | `721 ms` | `~110 ms` | **`2,227 ms`** *(6.14 s clause)* | **`0.363`** (**`2.8×` RT**) |
| **macOS · Apple M2 Max** (`CPU 6T`) | `662 ms` | `114 ms` | **`636–2,431 ms`** *(1.50–6.14 s)* | **`0.386`** (**`2.6×` RT**) |
| **Windows · Core Ultra 7 270K** (`CPU 6T`) | `1.38 s` | `109 ms` | **`2,881 ms`** *(6.14 s clause)* | **`0.469`** (**`2.1×` RT**) |

*On DirectML, `≤ 6.40 s` clauses share a fixed pre-compiled `320`-frame bucket, so RTF scales from `~8.9×` (`1.5 s`) up to `35×` (`6.14 s`) on RTX 5080 and `~1.0×–4.0×` on Intel iGPU.*

### Open-Source Desktop TTS Landscape

| Engine / Backend | Params | Offline Footprint | Latency / RTF | Runtime Stack |
|---|---:|---:|---|---|
| **`KBertViTs v3.1` — DirectML GPU** *(Ours)* | **`110.9M`** | **`144.77 MiB`** (`1×`) | **RTX 5080 `~170–298 ms` (`24×–35×`)** · **Intel iGPU `~1.5 s` (`4.0×`)** | **Zero Python** (in-process Node ESM) |
| **`KBertViTs v3.1` — Pure CPU 6T** *(Ours)* | **`110.9M`** | **`144.77 MiB`** (`1×`) | **Win `2.2×` · M2 Max `2.6×` · Linux `2.8×`** | **Zero Python** (`764 MiB` RSS) |
| `MOSS-TTS-Nano-INT8` — CPU 4T (AR) | `~100M+` | `375.93 MiB` (`2.6×`) | `5.42 s` 4-case avg (`0.624 RTF`, `+45%` AR drag) | Node ONNX (CPU-only AR KV-cache) |
| `Qwen3-TTS-0.6B-CustomVoice` (`Q8_0`) | `~0.9B` | `1.59 GiB` + `56 MiB` (`11.7×`) | Vulkan GPU / heavy multi-core CPU | External `audio.cpp` C++ HTTP sidecar |
| `Fun-CosyVoice3-0.5B-2512` | `~1.0B+` | `~3.4+ GB` (`~24×`) | Server / discrete CUDA GPU | Python + PyTorch + CUDA + FFmpeg |

---

## Bundle Files (`{total_mib:.2f} MiB`, `int8-hybrid`)

| File | Size (MiB) | Storage / Compute | SHA-256 (first 16) | Role |
|---|---:|---|---|---|
{table_md}

*Heavy compute modules (`modernbert`, `cfm_estimator`) use Per-Channel INT8 weights with FP32 compute, while `cfm_encoder` (`FP16`) and HiFTNet vocoder (`FP16 + FP32 F0`) stay in half/full precision for **`0.0`-frame duration drift**, **`Mel-L1 Δ = 0.0155`**, and zero tremolo.*

---

## 60-Second Quick Start (Zero Python)

```bash
# 1. Download offline bundle
hf download {repo_id} --local-dir ./kbertvits-v3-4spk

# 2. Run pure-ESM Node CLI (Node >= 22.13, zero Python/PyTorch/FFmpeg)
git clone https://github.com/icetomoyo/KBertViTs.git
cd KBertViTs/runtime && npm install
node cli.mjs synth --model-dir ../../kbertvits-v3-4spk --provider auto --voice kbot_lin \\
  --text "你好，本地离线语音引擎已经就绪，API v3.0 准备完毕。" --out out.wav --json
```

### Embed in Electron / Node.js (Cross-Platform Auto Acceleration)

```js
import {{ createSynthesizer, encodeWavPcm16 }} from '@kbertvits/runtime';

const synth = await createSynthesizer({{
  modelDir: './kbertvits-v3-4spk',
  provider: 'auto', // Win: dml(deviceId)->dml->cpu | Linux: cuda->cpu | macOS: cpu (explicit 'coreml' supported)
}});
await synth.warmup({{ voice: 'kbot_lin' }}); // pre-compile 320-frame DirectML bucket once on startup

for await (const chunk of synth.synthesizeStream('你好，API v3.0 准备完毕。', {{ voice: 'kbot_lin' }})) {{
  playAudio(encodeWavPcm16(chunk.pcm, chunk.sampleRate));
}}
await synth.close();
```

| Platform | `provider: "auto"` Fallback | Explicit Providers | Notes |
|---|---|---|---|
| **Windows** | `dml(deviceId)` → `dml` → `cpu` | `dml`, `cpu` | Zero CUDA install; pass discrete GPU `deviceId` on dual-GPU laptops |
| **Linux** | `cuda(deviceId)` / `cuda` → `cpu` | `cuda`, `cpu` | Requires local CUDA/cuDNN runtime; auto-falls back to CPU |
| **macOS** | `cpu` | `coreml` *(experimental → `cpu`)*, `cpu` | Conservative CPU default avoids CoreML dynamic-shape jitter |

### Customize Your Own Voice (AI-Native Single-GPU Fine-Tuning)

Download the compact `134.91 MiB` EMA base checkpoint (`icetomoyo/kbertvits-v3-base`) and follow [`skills/kbertvits/SKILL.md`](https://github.com/icetomoyo/KBertViTs/blob/main/skills/kbertvits/SKILL.md) (`record` → `augment` → `preprocess-cfm` → `train-cfm` → `export`).

---

## License &amp; Provenance

- **License**: **Mozilla Public License 2.0 (`MPL-2.0`)** — file-level weak copyleft; embedding into closed-source commercial software is permitted with standard attribution (`LICENSE` + `NOTICE`).
- **Upstream Assets &amp; Training Data (Zero GPL / Zero NC / Zero SA)**: `KdaiP/ModernBERT-CJE-tiny` (`MIT`), `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` HiFTNet (`Apache-2.0`), `AISHELL-3` (`Apache-2.0`), `LibriTTS-R` (`CC-BY-4.0`), `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`Apache-2.0`, 4 purely fictional voices, zero unconsented human voice clones).
- Pairs with **[KVoice (`icetomoyo/kvoice-turn-hybrid`, `17.26 MB`)](https://huggingface.co/icetomoyo/kvoice-turn-hybrid)** for a complete zero-Python offline desktop duplex voice stack.
"""


def render_modelscope_readme(file_ledger: dict[str, dict[str, Any]], total_mib: float, repo_id: str) -> str:
    rows = []
    roles = {
        "modernbert.onnx": ("Per-channel INT8 / FP32", "ModernBERT-CJE-tiny 语义编码器（含标点上下文，MIT）"),
        "cfm_encoder.onnx": ("**FP16** / FP32", "8 层 RoPE 音素编码器 + 2 层 Transformer 韵律时长预测器（零帧漂移）"),
        "cfm_estimator.onnx": ("Per-channel INT8 / FP32", "8 层 384d OT-CFM DiT 速度估计器（10-Step）"),
        "hift_vocoder.onnx": ("**FP16（F0 保 FP32）** / FP32", "Fun-CosyVoice3 HiFTNet 24 kHz 声码器（Apache-2.0）"),
        "tokenizer.json": ("JSON", "纯 JS HuggingFace 分词词表"),
        "speakers.json": ("FP32 512 维 × 4", "4 个开箱商用合规 KBot 音色向量"),
        "config.json": ("JSON", "`architecture: cfm_hift_v3`、`prosody_version: 2`、Mel 统计量与默认参数"),
    }
    for name in ONNX_BUNDLE_FILES:
        info = file_ledger[name]
        prec, role = roles[name]
        rows.append(
            f"| `{name}` | `{info['size_mib']:.2f}` | {prec} | `{info['sha256'][:16]}` | {role} |"
        )
    table_md = "\n".join(rows)

    return f"""---
license: mpl-2.0
language:
  - zh
  - en
tasks:
  - text-to-speech
frameworks:
  - onnx
tags:
  - 语音合成
  - TTS
  - ONNX
  - 零Python
  - Electron
  - OT-CFM
  - HiFTNet
  - 中英混读
---

# KBertViTs v3.1 · 145 MB 自然停顿中英语音合成（CPU 2.2× · 最高 35× 实时）

<p>
  <a href="https://github.com/icetomoyo/KBertViTs"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-icetomoyo%2FKBertViTs-171717?style=flat-square&logo=github" /></a>
  <a href="https://huggingface.co/{repo_id}"><img alt="HuggingFace" src="https://img.shields.io/badge/HuggingFace-%E5%85%A8%E7%90%83%E8%8A%82%E7%82%B9-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <img alt="离线包 {total_mib:.2f} MiB" src="https://img.shields.io/badge/%E7%A6%BB%E7%BA%BF%E5%8C%85-{total_mib:.2f}%20MiB%20ONNX-0062CC?style=flat-square" />
  <img alt="跨平台实测速度" src="https://img.shields.io/badge/%E9%80%9F%E5%BA%A6-CPU%202.2%C3%97%20%C2%B7%20%E6%A0%B8%E6%98%BE%204%C3%97%20%C2%B7%20%E7%8B%AC%E6%98%BE%E6%9C%80%E9%AB%98%2035%C3%97-166534?style=flat-square" />
  <img alt="MPL-2.0 可商用" src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MPL--2.0%20%E5%8F%AF%E5%95%86%E7%94%A8-166534?style=flat-square" />
</p>

<img alt="KBertViTs v3.1 中文概览" src="assets/hero-zh-light.svg" width="100%" />

**`{repo_id}`（`v3.1` 自然韵律版，需配套 `@kbertvits/runtime >= 0.1.3`）** 是 **KodaX-AI** 开源的轻量高速、可商用**普通话 / 英语 / 中英混读（`zh-en`）** 24 kHz 非自回归语音合成模型（`110.85M` 参数，完整四音色包 **`{total_mib:.2f} MiB`**）：升级**全句 RoPE Transformer 韵律时长预测器 + 标点 ModernBERT 上下文特征 + `SP`/`;` 停顿分级 + 多句原生语料训练**，彻底解决多句连读缺乏停顿与节奏偏赶问题，同时支持无标点换行（`340 ms`）与空行分段（`480 ms`）自然停顿。纯 CPU `2.2×–2.8×` 实时，Intel 核显 `4.0×` 实时，RTX 5080 DirectML 最高 `35×` 实时。

完整源码、15 秒一键克隆 CLI 与 `SKILL.md` 见 [GitHub: icetomoyo/KBertViTs](https://github.com/icetomoyo/KBertViTs)。

---

## v3.1 自然停顿、四音色与对比试听（`24 kHz` 纯 Node 实机直出）

### 4 个内置商用合规音色（`v3.1` 原生多句节奏与多段换行）

| 音色 / 场景 | 角色与停顿亮点 | 在线试听（24 kHz WAV） |
|---|---|---|
| **`kbot_lin`** *（默认）* | 林清 · 中英混读多句 + `：` / `、` 顿挫 | <audio controls src="samples/kbot_lin_mix_pr.wav"></audio> |
| **`kbot_mio`** | 暖暖 · 温暖三句连读自然呼吸 | <audio controls src="samples/kbot_mio_warm.wav"></audio> |
| **`kbot_chen`** | 陈默 · 英文多句播报 + 冒号逗号停顿 | <audio controls src="samples/kbot_chen_en.wav"></audio> |
| **`kbot_su`** | 苏悦 · 轻快双句自然起伏 | <audio controls src="samples/kbot_su_lively.wav"></audio> |
| **`kbot_lin` · 换行与分段** | 无标点标题 + 列表单换行 `\n` + 空行分段 `\n\n` + 双句连读 | <audio controls src="samples/kbot_lin_multiline.wav"></audio> |

### 同句对比：`v3.1` 自然韵律版 vs `v3.0`（同词同种子直出）

| 测试句 | `KBertViTs v3.1` *（原生句间停顿与换气）* | `KBertViTs v3.0` *（旧版 Conv1d DP）* |
|---|---|---|
| `"好的。我马上帮你处理，大概两分钟就能跑完。你先喝口水歇一会儿吧！"` | 时长 `6.04s`（原生多出 `~0.68s` 句间呼吸与停顿）<br/><audio controls src="samples/prosody_v3_1_lin.wav"></audio> | 时长 `5.36s`（句间衔接偏紧）<br/><audio controls src="samples/prosody_v3_0_lin.wav"></audio> |

### 同机同进程 A/B 对比：`KBertViTs v3` vs 自回归 `MOSS-TTS-Nano-INT8`

| 测试句 | `KBertViTs v3`（非自回归） | `MOSS-TTS-Nano-INT8`（`375.93 MiB`，自回归） |
|---|---|---|
| **Case 1 · 中文助手播报** | CPU 4T **`3.27 s`** / 5080 DML **`204 ms`** · 时长 `5.74s`<br/><audio controls src="samples/ab_01_zh_kbertvits.wav"></audio> | CPU 4T `5.59 s` · 时长 `9.04s`（自回归拖尾）<br/><audio controls src="samples/ab_01_zh_moss_nano.wav"></audio> |
| **Case 2 · 中英技术混读** | CPU 4T **`4.35 s`** / 5080 DML **`759 ms`**（`512` 帧桶）· 时长 `7.26s`<br/><audio controls src="samples/ab_02_mix_kbertvits.wav"></audio> | CPU 4T `5.82 s` · 时长 `8.96s`<br/><audio controls src="samples/ab_02_mix_moss_nano.wav"></audio> |

---

## 跨平台实测性能对比（`v0.1.1`）

<img alt="KBertViTs v3 对比 MOSS-TTS-Nano-INT8 实测性能" src="assets/benchmarks-zh-light.svg" width="100%" />

### 5 平台真机连续 5 句实测（`1.50 s – 6.14 s`，`provider: "auto"` + `warmup()`）

| 平台与实测硬件 | 加载耗时 | 后台预热 | 优化后稳定耗时（每句） | 最佳 RTF（`6.14 s` 句） |
|---|---:|---:|---|---|
| **Windows · NVIDIA RTX 5080**（`DirectML dev 0`） | `1.81 s` | `1.42 s` | **`169–176 ms`** *（320 帧主桶零抖动）* | **`0.029`**（**最高 `35×` 实时**） |
| **Windows · Intel 核显**（`DirectML dev 1`） | `2.50 s` | `7.60 s` | **`1,477–1,535 ms`** *（320 帧主桶零抖动）* | **`0.250`**（**最高 `4.0×` 实时**） |
| **Linux aarch64**（Colima Docker 6 vCPU，`CPU 6T`） | `721 ms` | `~110 ms` | **`2,227 ms`** *（6.14 s 句）* | **`0.363`**（**`2.8×` 实时**） |
| **macOS · Apple M2 Max**（`CPU 6T`） | `662 ms` | `114 ms` | **`636–2,431 ms`** *（1.50–6.14 s 句）* | **`0.386`**（**`2.6×` 实时**） |
| **Windows · Core Ultra 7 270K**（`CPU 6T`） | `1.38 s` | `109 ms` | **`2,881 ms`** *（6.14 s 句）* | **`0.469`**（**`2.1×` 实时**） |

- **体积极致轻量化**：`144.77 MiB`（`110.85M` 参数），比 `MOSS-TTS-Nano-INT8`（`375.93 MiB`）小 **`2.6×`**、比 `Qwen3-TTS-0.6B Q8 + audio.cpp`（`1.65 GiB`）小 **`11.7×`**、比 `Fun-CosyVoice3-0.5B`（`~3.4+ GB`）小 **`~24×`**，且无需 Python / CUDA / 外部侧车进程。
- **v3.1 原生停顿实测分布（20 句零人工拼接）**：`！` 均 `508.6 ms`、`。` 均 `465.9 ms`、`？` 均 `446.7 ms`、`，` 均 `364.7 ms`、`、`（`SP`）均 `335.0 ms`、`：；`（`;`）均 `220.0 ms`，彻底消除“两句话没停顿”的赶字感；跨行/空行分段额外自动平滑衔接（`340 ms` / `480 ms`）。
- **DirectML 分桶透明口径**：在 DirectML 下将 `≤ 6.40 s` 分句统一补齐至预编译 `320` 帧主桶，RTX 5080 恒定 **`169–176 ms`**（`6.14 s` 句最高 **`35×`**；`7.0 s` 句 `298 ms` 达 **`23.5×`**），Intel 核显恒定 **`1.48–1.54 s`**（最高 **`4.0×`**），零换句长重编译抖动。
- **纯 CPU 全平台流畅**：自适应 6 线程下 Windows `2.2×`、Apple M2 Max `2.6×`、Linux aarch64 `2.8×`。

---

## 国内极速下载与 60 秒零 Python 上手

```bash
# 1. 魔搭国内高速拉取完整 7 文件模型包（144.77 MiB）
pip install modelscope
modelscope download --model {repo_id} --local_dir ./kbertvits-v3-4spk

# 2. 纯 Node 命令行合成 24 kHz WAV（Node >= 22.13，无需 Python / PyTorch / FFmpeg）
git clone https://github.com/icetomoyo/KBertViTs.git
cd KBertViTs/runtime && npm install
node cli.mjs synth --model-dir ../../kbertvits-v3-4spk --provider auto --voice kbot_lin \\
  --text "你好，本地离线语音引擎已经就绪，API v3.0 准备完毕。" --out demo.wav --json
```

| 平台 | `--provider auto` 自动降级链 | 说明 |
|---|---|---|
| **Windows** | `dml(deviceId)` → `dml` → `cpu` | 免装 CUDA（N 卡 / A 卡 / Intel 核显）；双显卡本可传 `--device-id` 优先独显 |
| **Linux** | `cuda(deviceId)` / `cuda` → `cpu` | 需本机 CUDA/cuDNN 运行库，无环境自动回落 CPU |
| **macOS** | `cpu`（可显式传 `coreml` 实验性启用） | 默认保守走 CPU 避免 CoreML 动态 shape 编译抖动 |

---

## 模型包文件清单（`{total_mib:.2f} MiB`，`int8-hybrid`）

| 文件 | 大小 (`MiB`) | 权重存储 / 计算精度 | SHA-256 (前 16 位) | 作用 |
|---|---:|---|---|---|
{table_md}

---

## 企业商用合规声明（可直接写入产品 `THIRD_PARTY_NOTICES.txt`）

| 资产类别 | 具体来源 | 开源协议 | 闭源商业嵌入要求 |
|---|---|---|---|
| **引擎代码与 Node 运行时** | `KBertViTs` / `@kbertvits/runtime` | `MPL-2.0` | 文件级弱传染，不传染闭源业务代码，附源码链接与 `NOTICE` 即可 |
| **文本语义编码器** | `KdaiP/ModernBERT-CJE-tiny` | `MIT` | 保留 MIT 版权声明 |
| **24 kHz 声码器权重** | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | `Apache-2.0` | 保留 Alibaba Inc Apache-2.0 版权声明 |
| **基础语料与四音色蒸馏** | `AISHELL-3` / `LibriTTS-R` / `Qwen3-TTS-1.7B-Base` | `Apache-2.0` / `CC-BY-4.0` | 100% 零 NC/SA 传染，4 个纯虚构音色无真人声音权纠纷 |

> 搭配兄弟项目 **[KVoice（`icetomoyo/kvoice-turn-hybrid`，`17.26 MB` 端侧轮次检测）](https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid)**，即可构建 100% 零 Python 的本地全双工语音助手栈。
"""


def render_base_readme(base_mib: float, sha16: str) -> str:
    return f"""---
license: mpl-2.0
language:
  - zh
  - en
library_name: pytorch
pipeline_tag: text-to-speech
tags:
  - tts
  - ot-cfm
  - fine-tuning
  - voice-customization
  - bilingual
---

# KBertViTs v3.1 Base · 135 MB Bilingual TTS Fine-Tuning Checkpoint

Compact **FP16 EMA** PyTorch base checkpoint (`{base_mib:.2f} MiB`, `mel_mean`/`mel_std` kept in FP32, SHA-256 `{sha16}...`) stripped from **KBertViTs v3.1 Natural Prosody OT-CFM** (`step 60000`, 192 bilingual ZH/EN speakers, 2L RoPE Transformer Prosody DP + contextual punctuation ModernBERT) for single-GPU custom voice fine-tuning and 15-second voice cloning.

- **Inference ONNX Bundle (`144.77 MiB`, `2.2×–2.8×` CPU / `4.0×` Intel iGPU / up to `35×` RTX 5080 DirectML)**: [HuggingFace: icetomoyo/kbertvits-v3-4spk](https://huggingface.co/icetomoyo/kbertvits-v3-4spk) · [ModelScope 国内镜像](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk)
- **Source Code, 15s Clone CLI &amp; Skill**: [GitHub: icetomoyo/KBertViTs](https://github.com/icetomoyo/KBertViTs)

## 4-Step Single-GPU Voice Fine-Tuning

```bash
# 1. Authorized wav+txt folder -> DATA_POLICY.md-validated manifest.jsonl
python -m kbertvits.train prepare-voice --audio-dir ./my_voice --out ./work/manifest.jsonl \\
  --speaker my_voice --source-id studio_v1 --license Commercial-Licensed --provenance licensed_actor --json

# 2. Preprocess 50 Hz 80-Mel + single-source JS G2P + contextual punctuation ModernBERT cache
python -m kbertvits.train preprocess-cfm --manifest ./work/manifest.jsonl \\
  --cache-dir ./work/cfm_cache --bert KdaiP/ModernBERT-CJE-tiny --json

# 3. Single-GPU AMP fine-tune from kbertvits-v3.1-base.pt
python -m kbertvits.train train-cfm --cache-dir ./work/cfm_cache --output-dir ./work/cfm_ckpt \\
  --finetune-from ./kbertvits-v3.1-base.pt --max-steps 2000 --batch-size 16 --learning-rate 1e-4 --cache-in-memory --json

# 4. Export int8-hybrid ONNX bundle (requires Apache-2.0 Fun-CosyVoice3 hift.pt)
python -m kbertvits.export --checkpoint ./work/cfm_ckpt/checkpoint_latest.pt \\
  --hift ./pretrained/cosyvoice3-hift/hift.pt --bert KdaiP/ModernBERT-CJE-tiny \\
  --speakers my_voice --default-voice my_voice --quant int8-hybrid --out ./exports/my_voice_onnx --verify --json
```
"""


def build_target_dir(
    onnx_dir: Path,
    out_dir: Path,
    *,
    platform: str,
    repo_id: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dst = out_dir / "assets"
    samples_dst = out_dir / "samples"
    assets_dst.mkdir(parents=True, exist_ok=True)
    samples_dst.mkdir(parents=True, exist_ok=True)

    ledger: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for name in ONNX_BUNDLE_FILES:
        src = onnx_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing ONNX bundle file: {src}")
        dst = out_dir / name
        shutil.copy2(src, dst)
        size_b = dst.stat().st_size
        total_bytes += size_b
        ledger[name] = {
            "bytes": size_b,
            "size_mib": round(size_b / (1024.0 * 1024.0), 3),
            "sha256": sha256_file(dst),
        }

    # Copy compliance & legal notices
    for doc_name in ("LICENSE", "NOTICE", "DATA_POLICY.md"):
        shutil.copy2(ROOT / doc_name, out_dir / doc_name)

    # Copy visual SVGs needed by the model card
    svg_names = (
        ("hero-light.svg", "benchmarks-light.svg")
        if platform == "hf"
        else ("hero-zh-light.svg", "benchmarks-zh-light.svg")
    )
    for svg in svg_names:
        shutil.copy2(ROOT / "docs" / "assets" / svg, assets_dst / svg)

    # Copy real 24 kHz Node-synthesized audition & A/B WAV samples
    copied_samples: list[str] = []
    for dst_name, src_wav in SAMPLE_SOURCES:
        if src_wav.is_file():
            shutil.copy2(src_wav, samples_dst / dst_name)
            copied_samples.append(dst_name)

    total_mib = round(total_bytes / (1024.0 * 1024.0), 2)
    readme_text = (
        render_hf_readme(ledger, total_mib, repo_id)
        if platform == "hf"
        else render_modelscope_readme(ledger, total_mib, repo_id)
    )
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8", newline="\n")

    sums_payload = {
        "repo_id": repo_id,
        "platform": platform,
        "architecture": "cfm_hift_v3",
        "quant": "int8-hybrid",
        "total_bytes": total_bytes,
        "total_mib": total_mib,
        "files": ledger,
        "samples": copied_samples,
    }
    (out_dir / "SHA256SUMS.json").write_text(
        json.dumps(sums_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return sums_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package HuggingFace, ModelScope, and fine-tune base releases for KBertViTs v3."
    )
    parser.add_argument("--onnx-dir", default=str(DEFAULT_ONNX_DIR))
    parser.add_argument("--base-ckpt", default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--out-root", default=str(DEFAULT_RELEASE_ROOT))
    parser.add_argument("--repo-id", default="icetomoyo/kbertvits-v3-4spk")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir)
    out_root = Path(args.out_root)

    hf_info = build_target_dir(
        onnx_dir,
        out_root / "kbertvits-v3-4spk-hf",
        platform="hf",
        repo_id=args.repo_id,
    )
    ms_info = build_target_dir(
        onnx_dir,
        out_root / "kbertvits-v3-4spk-modelscope",
        platform="modelscope",
        repo_id=args.repo_id,
    )

    base_summary: dict[str, Any] | None = None
    base_dir = out_root / "kbertvits-v3.1-base"
    base_pt = base_dir / "kbertvits-v3.1-base.pt"
    if not args.skip_base:
        if (
            not base_pt.is_file()
            and Path(args.base_ckpt).is_file()
            and Path(args.base_ckpt).resolve() != base_pt.resolve()
        ):
            base_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.base_ckpt, base_pt)
        if base_pt.is_file():
            for doc_name in ("LICENSE", "NOTICE", "DATA_POLICY.md"):
                shutil.copy2(ROOT / doc_name, base_dir / doc_name)
            base_mib = round(base_pt.stat().st_size / (1024.0 * 1024.0), 2)
            base_sha = sha256_file(base_pt)
            (base_dir / "README.md").write_text(
                render_base_readme(base_mib, base_sha[:16]),
                encoding="utf-8",
                newline="\n",
            )
            (base_dir / "SHA256SUMS.txt").write_text(
                f"{base_sha}  {base_pt.name}\n",
                encoding="utf-8",
                newline="\n",
            )
            base_summary = {
                "dir": str(base_dir),
                "file": base_pt.name,
                "size_mib": base_mib,
                "sha256": base_sha,
            }

    print(
        json.dumps(
            {
                "ok": True,
                "huggingface": {
                    "dir": str(out_root / "kbertvits-v3-4spk-hf"),
                    "total_mib": hf_info["total_mib"],
                    "samples": len(hf_info["samples"]),
                },
                "modelscope": {
                    "dir": str(out_root / "kbertvits-v3-4spk-modelscope"),
                    "total_mib": ms_info["total_mib"],
                    "samples": len(ms_info["samples"]),
                },
                "base_checkpoint": base_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
