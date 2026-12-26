<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="KBertViTs v3 — Zero-Python Desktop Bilingual TTS" src="docs/assets/hero-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://huggingface.co/icetomoyo/kbertvits-v3-4spk"><img alt="HuggingFace Weights" src="https://img.shields.io/badge/HuggingFace-Weights%20(144.77%20MiB)-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <a href="https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk"><img alt="ModelScope Mirror" src="https://img.shields.io/badge/ModelScope-China%20Mirror-624AFF?style=flat-square" /></a>
  <a href="LICENSE"><img alt="License MPL-2.0" src="https://img.shields.io/badge/License-MPL--2.0-166534?style=flat-square" /></a>
  <img alt="Runtime Zero Python" src="https://img.shields.io/badge/Runtime-Zero%20Python%20(Node%20ESM)-171717?style=flat-square" />
  <img alt="Speed 2.1x CPU to 35x GPU" src="https://img.shields.io/badge/Speed-2.1%C3%97%20CPU%20%C2%B7%204%C3%97%20iGPU%20%C2%B7%20up%20to%2035%C3%97%20GPU-0062CC?style=flat-square" />
  <img alt="AI-Native CLI + Skill" src="https://img.shields.io/badge/Interface-AI--Native%20CLI%20%2B%20Skill-9A5B13?style=flat-square" />
</p>

<p>
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks">vs MOSS-TTS-Nano</a> ·
  <a href="#audio-samples">Audio Samples</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">60s Quick Start</a> ·
  <a href="#voice-customization">AI-Native Voice Fine-Tuning</a> ·
  <a href="#licensing">Licensing &amp; Scope</a>
</p>

</div>

---

**KBertViTs** (`v3.1 / cfm_hift_v3`) is a clean-room, commercial-safe, desktop-embeddable **Mandarin / English / Code-Switching (`zh-en`)** non-autoregressive TTS engine built by **KodaX-AI** (first shipped inside **KBot**). Powered by **ModernBERT-CJE-tiny (w/ contextual punctuation) + 2L RoPE Transformer Prosody DP + 10-Step OT-CFM + Apache-2.0 Fun-CosyVoice3 HiFTNet**, the complete 4-voice 24 kHz offline bundle fits in **`144.77 MiB`** (`110.85M` params, `int8-hybrid` with FP16 `cfm_encoder` for `0.0`-frame duration drift and natural multi-sentence pauses) and runs directly inside Electron / Node apps via `@kbertvits/runtime` — **zero Python, zero PyTorch, zero FFmpeg, zero WebUI bloat, zero external sidecar processes**.

| DirectML GPU Speed | Pure CPU Speed (Adaptive 6T) | Offline Bundle Size | Natural Cadence (`v3.1`) |
|:---:|:---:|:---:|:---:|
| **`4.0× – 35×` RT** | **`2.2× – 2.8×` RT** | **`144.77 MiB`** | **Native Pauses + Breaks** |
| RTX 5080 `~170–298 ms` · Intel iGPU `~1.5 s` (`4.0×`) | Win `2.2×` · M2 Max `2.6×` · Linux `2.8×` (zero GPU) | **`2.6×` smaller** than `MOSS-TTS-Nano-INT8` | `.?!` `447–509 ms` · `\n` `340 ms` · `\n\n` `480 ms` |

---

<h2 id="benchmarks">Head-to-Head Benchmarks &amp; Open-Source TTS Landscape</h2>

Compared across open-source commercial-safe TTS engines — combining **same-machine Node.js A/B benchmarks** against KBot's previous local autoregressive model (`MOSS-TTS-Nano-100M-INT8`) with **verified weight/runtime specs** for `Qwen3-TTS-12Hz-0.6B-CustomVoice (Q8_0)` and `Fun-CosyVoice3-0.5B-2512`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg" />
  <img alt="KBertViTs v3 vs MOSS-TTS-Nano, Qwen3-TTS, and CosyVoice3 Benchmarks" src="docs/assets/benchmarks-light.svg" width="100%" />
</picture>

<br />

### Open-Source Desktop TTS Landscape (`24 kHz`, Commercial-Safe Licenses)

| Engine | Architecture | Total Params | Offline Footprint | Runtime &amp; Dependencies | Desktop Speed / Target Hardware | License |
|---|---|---:|---:|---|---|---|
| **`KBertViTs v3.1`** *(Ours)* | **Non-AR** (ModernBERT + 2L Trans-DP + 10-Step OT-CFM + HiFTNet) | **`110.9M`** | **`144.77 MiB`** (`1×`) | **In-process Node ESM** (`onnxruntime-node`, **0 Python / 0 Sidecar / 0 FFmpeg**) | **CPU 6T `2.2×–2.8×`** (Win / M2 Max / Linux) · **Intel iGPU `4.0×`** · **RTX 5080 DML up to `35×`** | **`MPL-2.0`** *(+ MIT/Apache)* |
| **`MOSS-TTS-Nano-INT8`** | **Autoregressive** (12L Global + Local VQ) | `~100M` *(+ codec)* | `375.93 MiB` (**`2.6×`**) | Node ONNX (`onnxruntime-node`, CPU-only AR KV-cache) | Same-machine CPU 4T **`5.42 s` avg** (`1.55×` slower vs ours) · `+45%` AR duration drag | `Apache-2.0` |
| **`Qwen3-TTS-0.6B-CustomVoice` (`Q8_0`)** | **Autoregressive** (0.6B LM + 12 Hz Speech Codec) | `~0.9B` *(0.6B LM + codec)* | `1.59 GiB` GGUF + `~56 MiB` `audio.cpp` (**`11.7×`**) | External C++ sidecar (`audio.cpp` HTTP server, Vulkan / CPU) | Requires Vulkan GPU or heavy multi-core CPU + external daemon | `Apache-2.0` |
| **`Fun-CosyVoice3-0.5B-2512`** | **Autoregressive** LLM + 22L DiT Flow + HiFTNet | `~1.0B+` *(0.5B LLM + DiT + S3Tok + HiFT)* | `~3.4+ GB` (`llm 2.02G + flow 1.33G + hift 83M`) (**`~24×`**) | Python + PyTorch + CUDA (+ `torchaudio` / FFmpeg) | Server / discrete CUDA GPU oriented (not zero-Python desktop) | `Apache-2.0` |

> **Architectural Synergy**: `KBertViTs v3.1` keeps `Fun-CosyVoice3`'s Apache-2.0 **Causal HiFTNet** vocoder (`46.34 MiB` FP16 + FP32 F0) for studio 24 kHz audio fidelity, while replacing the `~3.3 GB` PyTorch/CUDA LLM+DiT stack with a **`98 MiB` `int8-hybrid` non-autoregressive ModernBERT + 2L Transformer Prosody DP (`FP16`) + 10-Step OT-CFM** backbone (`Mel-L1 Δ = 0.0155`, duration diff `0.0` frames).

### Cross-Platform Real-Hardware Benchmarks (`v0.1.1`, 5 Continuous Sentences `1.50 s – 6.14 s`)

Measured end-to-end in `@kbertvits/runtime@0.1.1` across 5 different-length ZH/EN sentences (`1.50 s` to `6.14 s`) with `provider: "auto"`, adaptive threads, and background `synth.warmup()`:

| Platform &amp; Hardware | Session Load | Background `warmup()` | Before `v0.1.1` (Cold / New Length) | After `v0.1.1` (Steady per Sentence) | Best RTF (`6.14 s` Clause) |
|---|---:|---:|---|---|---|
| **Windows · NVIDIA RTX 5080** (`DirectML dev 0`) | `1.81 s` *(was 2.47–4.62 s)* | `1.42 s` | `2,588 ms` cold / `~690 ms` jitter | **`169 – 176 ms`** *(zero jitter, 320f bucket)* | **`0.029`** (**`35×` RT**) |
| **Windows · Intel iGPU** (`DirectML dev 1`) | `2.50 s` *(was 3.05 s)* | `7.60 s` | `15,633 ms` cold / `3.8–8.3 s` jitter | **`1,477 – 1,535 ms`** *(zero jitter, 320f bucket)* | **`0.250`** (**`4.0×` RT**) |
| **Linux aarch64** (Colima Docker 6 vCPU, `auto → CPU 6T`) | `721 ms` | `~110 ms` | `2,966 ms` *(4T)* | **`2,227 ms`** *(6.14 s clause)* | **`0.363`** (**`2.8×` RT**) |
| **macOS · Apple M2 Max** (`auto → CPU 6T`) | `662 ms` | `114 ms` | `3,080 ms` *(4T)* / `4,456 ms` *(8T)* | **`636 – 2,431 ms`** *(1.50–6.14 s)* | **`0.386`** (**`2.6×` RT**) |
| **Windows · Core Ultra 7 270K** (`CPU 6T`) | `1.38 s` | `109 ms` | `3,404 ms` *(4T)* | **`2,881 ms`** *(6.14 s clause)* | **`0.469`** (**`2.1×` RT**) |

> **Bucketing Note (Why RTF Scales With Clause Length on DirectML)**: On DirectML, `v0.1.1` pads all `≤ 6.40 s` clauses to a single pre-compiled **`320`-frame** GPU graph and slices exact PCM output. Latency stays virtually flat regardless of clause length (`~170 ms` on RTX 5080, `~1.5 s` on Intel iGPU), so RTF ranges from **`~8.9×`** (`1.50 s` short clause) up to **`35×`** (`6.14 s` clause) on RTX 5080, and **`~1.0×`–`4.0×`** on Intel iGPU.

<details>
<summary><strong>View Same-Machine 4-Prompt A/B Table (`KBertViTs v3` vs `MOSS-TTS-Nano-INT8`) &amp; Peak RSS</strong></summary>

<br />

### Same-Machine 4-Prompt A/B Comparison (`24 kHz` Offline WAV, Core Ultra 7 270K + RTX 5080, Node.js `onnxruntime-node`)

| Test Prompt | `KBertViTs v3` (RTX 5080 DML, `v0.1.1`) | `KBertViTs v3` (Pure CPU 4T) | `MOSS-TTS-Nano-INT8` (CPU 4T, AR) | Speedup (5080 / CPU 4T) |
|---|---:|---:|---:|---:|
| **Case 1 · ZH Assistant** (33 chars) | **`204 ms`** (`5.74s`, RTF `0.036`) | **`3.27 s`** (`5.74s`, RTF `0.570`) | `5.59 s` (`9.04s`, RTF `0.619`) | **`27.4×`** / **`1.71×`** |
| **Case 2 · ZH-EN Tech Mix** (`7.26s` → `512f` bucket) | **`759 ms`** (`7.26s`, RTF `0.105`) | **`4.35 s`** (`7.26s`, RTF `0.600`) | `5.82 s` (`8.96s`, RTF `0.649`) | **`7.7×`** / **`1.34×`** |
| **Case 3 · ZH Warm Chat** (36 chars) | **`187 ms`** (`5.66s`, RTF `0.033`) | **`3.29 s`** (`5.66s`, RTF `0.581`) | `5.57 s` (`8.88s`, RTF `0.627`) | **`29.8×`** / **`1.69×`** |
| **Case 4 · EN Tech Report** (14 words) | **`189 ms`** (`5.22s`, RTF `0.036`) | **`3.03 s`** (`5.22s`, RTF `0.581`) | `4.70 s` (`7.84s`, RTF `0.600`) | **`24.9×`** / **`1.55×`** |
| **4-Prompt Mean Latency / Output Duration** | **`335 ms`** / **`5.97 s`** | **`3.49 s`** / **`5.97 s`** | `5.42 s` / `8.68 s` (`+45%` drag) | **`16.2×`** / **`1.55×`** |
| **Offline Bundle Footprint** | **`133.81 MiB`** (4 voices) | **`133.81 MiB`** (4 voices) | `375.93 MiB` | **`2.8×` smaller** |

*Peak RSS memory measured on Windows x64 (`node runtime/cli.mjs bench`): **`757–760 MiB`** on Pure CPU (`4T`/`8T`) and **`808 MiB`** on DirectML. Case 2 (`7.26 s` unsplit sentence) exceeds the `6.40 s` (`320`-frame) primary bucket and compiles the `512`-frame bucket on first hit; in streaming mode (`synthesizeStream`), clauses split at punctuation stay within `320` frames.*

</details>

> **Why `int8-hybrid` instead of naive full-INT8?** Acoustic modules (`modernbert`, `cfm_encoder`, `cfm_estimator`) use Per-Channel INT8 weights with FP32 compute (`4×` smaller, PyTorch vs ORT Mel-L1 diff only **`0.0235`**, duration diff **`0.0` frames**), while the frozen Apache-2.0 **Fun-CosyVoice3 HiFTNet** vocoder deliberately stays **FP16 + FP32 F0 predictor** to eliminate high-frequency buzz and tremolo completely.

---

<h2 id="audio-samples">Audio Samples &amp; A/B Audition (24 kHz, Pure Node Runtime)</h2>

> **Instant Inline Playback**: GitHub strips raw `<audio>` tags in Markdown; visit our **[HuggingFace Model Card](https://huggingface.co/icetomoyo/kbertvits-v3-4spk#audio-samples)** or **[ModelScope Model Card](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk)** for one-click inline audio players covering all 4 built-in voices and side-by-side `KBertViTs v3` vs `MOSS-TTS-Nano-INT8` clips (generated strictly by `node runtime/cli.mjs`, zero post-processing):

| Voice / Comparison | Languages &amp; Role | Direct Sample (HF) | Direct Sample (ModelScope) |
|---|---|---|---|
| **`kbot_lin`** *(default)* | Clear natural female · ZH / EN / ZH-EN | [kbot_lin_mix_pr.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_lin_mix_pr.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_mio`** | Warm conversational female · ZH / ZH-EN | [kbot_mio_warm.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_mio_warm.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_chen`** | Steady broadcast male · ZH / EN | [kbot_chen_en.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_chen_en.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_su`** | Lively expressive female · ZH / ZH-EN | [kbot_su_lively.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_su_lively.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`v3.1` Multi-line &amp; Paragraphs** | Heading + `\n` list + `\n\n` paragraph + 2 sentences | [kbot_lin_multiline.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_lin_multiline.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`v3.1` vs `v3.0` Cadence** | Same 3-sentence prompt (`6.04s` native pauses vs `5.36s`) | [v3.1](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/prosody_v3_1_lin.wav) · [v3.0](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/prosody_v3_0_lin.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **A/B · Case 1 (ZH)** | `KBertViTs v3` (`3.27s` CPU 4T / `204ms` RTX 5080 DML) vs `MOSS-Nano` (`5.59s`) | [Ours](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_moss_nano.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **A/B · Case 2 (ZH-EN)** | `KBertViTs v3` (`4.35s` CPU 4T / `759ms` RTX 5080 DML) vs `MOSS-Nano` (`5.82s`) | [Ours](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_moss_nano.wav) | [ModelScope Mirror](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |

---

<h2 id="architecture">v3 Decoupled Architecture: Zero Python &amp; Single-Source JS G2P</h2>

Most open-source TTS engines require gigabytes of Python/PyTorch/FFmpeg dependencies or suffer from Python-vs-JS phoneme drift. **KBertViTs v3** writes ZH/EN G2P **once** in pure JS (`runtime/src/g2p.mjs`), calls it in batch during offline Python preprocessing (`g2p-batch.mjs`), and strips training-only Clean-Room MAS completely from inference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="KBertViTs v3 Zero-Python Streaming Inference Architecture" src="docs/assets/architecture-light.svg" width="100%" />
</picture>

- **Single-Source Pure-JS ZH/EN G2P**: `pinyin-pro` + BSD-2-Clause `CMUdict` with Mandarin tone sandhi, technical term normalization (`API v3.0`, numbers, URLs), and clause splitting (`splitClauses`) — 100% train/inference phoneme parity.
- **Zero-GAN Decoupled OT-CFM + HiFTNet**: Predicts clean 50 Hz 80-bin Log-Mel (`hop=480`) via 10-step cosine Euler ODE (`CFG=0.7`), then renders 24 kHz waveforms through a frozen Apache-2.0 **Fun-CosyVoice3 `CausalHiFTGenerator`** — zero GAN collapse, zero tremolo.
- **Step-Level Barge-In (`AbortSignal`)**: Checks `signal.aborted` between clauses **and before every single ODE step**, aborting speech instantaneously when a user interrupts — pairs natively with sibling project **[KVoice (`kvoice-turn-hybrid`, `17.26 MB`)](https://github.com/icetomoyo/KVoice)** for a complete zero-Python offline duplex voice stack.

---

<h2 id="quick-start">60-Second Quick Start (Zero Python)</h2>

### 1. Download the Pretrained 4-Voice Bundle (`144.77 MiB`)

```bash
# Option A: HuggingFace (Global)
hf download icetomoyo/kbertvits-v3-4spk --local-dir ./kbertvits-v3-4spk

# Option B: ModelScope (China fast mirror)
modelscope download --model icetomoyo/kbertvits-v3-4spk --local_dir ./kbertvits-v3-4spk
```

### 2. Synthesize 24 kHz WAV via Thin CLI (`Node >= 22.13`)

```bash
cd runtime && npm install

# Cross-platform auto acceleration (Win DirectML -> CPU | Linux CUDA -> CPU | macOS CPU)
# On dual-GPU Windows laptops, pass --device-id <idx> for 3-tier Discrete -> iGPU -> CPU fallback
node cli.mjs synth \
  --model-dir ../kbertvits-v3-4spk \
  --provider auto --voice kbot_lin \
  --text "你好，本地离线语音引擎已经就绪，API v3.0 准备完毕。" \
  --out demo.wav --json

# Benchmark real-machine RTF & RSS (providers: auto | cpu | dml | cuda | coreml)
node cli.mjs bench --model-dir ../kbertvits-v3-4spk --provider auto --threads 4 --runs 5 --json
```

### 3. Embed Directly in Electron / Node Apps (`@kbertvits/runtime`)

```js
import { createSynthesizer, encodeWavPcm16 } from '@kbertvits/runtime';

const synth = await createSynthesizer({
  modelDir: './kbertvits-v3-4spk',
  provider: 'auto',  // Win: dml(deviceId)->dml->cpu | Linux: cuda->cpu | macOS: cpu
  // deviceId: 1,    // Optional: discrete GPU index (e.g. via Electron app.getGPUInfo('basic'))
});
await synth.warmup({ voice: 'kbot_lin' }); // Optional: pre-compile 320-frame DirectML bucket once on startup

const controller = new AbortController(); // call controller.abort() on user barge-in
try {
  for await (const chunk of synth.synthesizeStream('你好，API v3.0 准备完毕。', {
    voice: 'kbot_lin',
    signal: controller.signal,
  })) {
    playAudio(encodeWavPcm16(chunk.pcm, chunk.sampleRate));
  }
} finally {
  await synth.close(); // release all ORT sessions cleanly
}
```

### 4. Cross-Platform Hardware Acceleration &amp; Graceful Fallback

| Platform | `provider: "auto"` Chain | Explicit Options | Integration Guidance |
|---|---|---|---|
| **Windows (`win32`)** | `dml(deviceId)` → `dml` → `cpu` | `dml`, `cpu` | **Zero CUDA install** (NVIDIA / AMD / Intel GPUs). On dual-GPU laptops, read discrete GPU index via Electron `app.getGPUInfo('basic')` and pass `deviceId` for 3-tier `Discrete → iGPU → CPU` fallback. |
| **Linux (`linux`)** | `cuda(deviceId)` / `cuda` → `cpu` | `cuda`, `cpu` | Accelerates automatically when local CUDA / cuDNN libraries are present; falls back cleanly to CPU otherwise. |
| **macOS (`darwin`)** | `cpu` | `coreml` *(experimental → `cpu`)*, `cpu` | Defaults to `cpu` to avoid dynamic-shape CoreML compilation jitter; opt in via `provider: "coreml"`. |

> **Production Safety Tip**: Partial sessions from any failed provider are always released before fallback (`synth.provider` &amp; `synth.deviceId` report the active backend). For very old integrated GPU drivers that fail only on the first `run()`, catch the first synthesis error in your worker, call `close()`, rebuild with `provider: "cpu"`, and retry. Full Electron / KBot integration guide: [`docs/KBOT_INTEGRATION.md`](docs/KBOT_INTEGRATION.md).

---

<h2 id="voice-customization">15-Second Popup Recording &amp; AI-Native Voice Cloning (CLI + Skill, Zero Persistent WebUI)</h2>

**KBertViTs is intentionally AI-Native**: no bulky persistent Gradio/WebUI server — just an **ephemeral 24 kHz localhost popup recorder (`node runtime/cli.mjs record`)**, structured `--json` CLI commands, and [`skills/kbertvits/SKILL.md`](skills/kbertvits/SKILL.md).

### Option A: 15-Second Voice Cloning (Recommended — No 15-Minute Silent Studio Needed)

Record 1–3 clean clips (~15 seconds total, or drag-and-drop an existing WAV) in the popup window, expand them into 120–150 bilingual utterances via an **isolated `.venv-teacher`** Apache-2.0 open teacher (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`), filter with zero-FFmpeg MIT `openai/whisper-small` CER gating, fine-tune `kbertvits-v3.1-base.pt`, and export a **`145 MiB`** zero-Python ONNX bundle:

```bash
# One-time setup: isolate heavy teacher dependencies in .venv-teacher (keeps main .venv clean)
uv venv .venv-teacher --python 3.12
uv pip install --python .venv-teacher/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match torch==2.14.1+cu130 qwen-tts soundfile

# 1. Pop up the minimal 24 kHz browser recorder (1-3 clips, closes automatically on Finish)
node runtime/cli.mjs record --out ./work/my_voice_rec --speaker my_voice --mode clone --json

# 2. One-stop clone: augment -> Whisper CER filter -> preprocess -> train-cfm -> export ONNX
python -m kbertvits.distill clone \
  --speaker my_voice --consent self \
  --record-dir ./work/my_voice_rec \
  --work-dir ./work/my_voice_clone \
  --out-onnx ./exports/my_voice_onnx \
  --base-ckpt ./kbertvits-v3.1-base.pt \
  --hift ./pretrained/cosyvoice3-hift/hift.pt \
  --count 120 --max-steps 1500 --quant int8-hybrid --json
```

### Option B: Direct Studio Voice Fine-Tuning (No Teacher Model)

Drop authorized `.wav`/`.flac`/`.ogg` clips paired with `<stem>.txt` transcripts (or record multiple prompts via `node runtime/cli.mjs record --mode studio --preset quick`) into a folder, pull the compact **`134.91 MiB`** fine-tuning base checkpoint (`kbertvits-v3.1-base.pt`), and run 4 structured commands on a single GPU:

```bash
# 1. Folder -> DATA_POLICY.md-validated manifest.jsonl (auto-detects zh/en/mix)
python -m kbertvits.train prepare-voice \
  --audio-dir ./my_voice_wavs --out ./work/manifest.jsonl \
  --speaker my_voice --source-id my_studio_v1 \
  --license Commercial-Licensed --provenance licensed_actor --json

# 2. Zero-FFmpeg 50 Hz 80-Mel + single-source JS G2P + ModernBERT cache
python -m kbertvits.train preprocess-cfm \
  --manifest ./work/manifest.jsonl --cache-dir ./work/cfm_cache \
  --bert KdaiP/ModernBERT-CJE-tiny --json

# 3. Single-GPU AMP fine-tuning from kbertvits-v3.1-base.pt (zero GAN instability)
python -m kbertvits.train train-cfm \
  --cache-dir ./work/cfm_cache --output-dir ./work/cfm_ckpt \
  --finetune-from ./kbertvits-v3.1-base.pt \
  --max-steps 2000 --batch-size 16 --learning-rate 1e-4 --cache-in-memory --json

# 4. Export compact int8-hybrid ONNX bundle + PyTorch vs ORT Mel-L1 parity gate
python -m kbertvits.export \
  --checkpoint ./work/cfm_ckpt/checkpoint_latest.pt \
  --hift ./pretrained/cosyvoice3-hift/hift.pt \
  --bert KdaiP/ModernBERT-CJE-tiny \
  --speakers my_voice --default-voice my_voice \
  --quant int8-hybrid --out ./exports/my_voice_onnx --verify --json
```

---

<h2 id="licensing">Built-in Voices, Licensing (`MPL-2.0`) &amp; Honest Limitations</h2>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/voices-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/voices-light.svg" />
  <img alt="KBertViTs 4 Commercial Voices and Zero-GPL/NC/SA License Provenance" src="docs/assets/voices-light.svg" width="100%" />
</picture>

### Open-Source License (`MPL-2.0`) &amp; Clean-Room Provenance

- **Source Code License**: **[Mozilla Public License 2.0 (`LICENSE`)](LICENSE)** — file-level weak copyleft: modifications to existing `KBertViTs` source files must be shared under `MPL-2.0`, while embedding `KBertViTs` and its ONNX weights inside closed-source commercial desktop products is permitted with standard attribution ([`NOTICE`](NOTICE)). Commercial dual-licensing is also available from **KodaX-AI**.
- **100% Zero-GPL / Zero-SA / Zero-NC Provenance**: Clean-room training MAS (`kbertvits/align/`), zero FFmpeg/PyAV/torchcodec/torchaudio, and strictly audited upstream assets ([`DATA_POLICY.md`](DATA_POLICY.md), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):
  - `KdaiP/ModernBERT-CJE-tiny` (`MIT`), `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` HiFTNet (`Apache-2.0`), `AISHELL-3` (`Apache-2.0`), `LibriTTS-R` (`CC-BY-4.0`), `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`Apache-2.0`, `anti_distill_free` synthetic voices), plus MIT architecture/G2P references (`BertVITS2pp`, `Matcha-TTS`, `GPT-SoVITS`, `Stable Audio Tools`).

### Honest Limitations

- **Voice customization is single-GPU fine-tuning, not inference-time zero-shot cloning**: `v3.1` intentionally uses a static 512-d speaker embedding table (`speakers.json`) to stay `144.77 MiB`, fast on CPU/DirectML, and resilient against unauthorized voice-cloning misuse. To add a new voice, run the 4-step `prepare-voice` → `train-cfm` workflow above.
- **Languages**: Currently focused on **Mandarin (`zh`), English (`en`), and ZH-EN code-switching**. Japanese/Korean G2P dependencies are deliberately excluded from the lightweight desktop runtime.
- **Windows DirectML cold start &amp; GPU tier variance**: Since `v0.1.1`, `@kbertvits/runtime` runs the lightweight frontend on CPU and buckets DirectML acoustic/vocoder shapes to `320` frames (`6.40s`, covering ~99% of clauses). Calling `await synth.warmup()` once in the background at app startup (`~1.4 s` on RTX 5080, `~7.6 s` on Intel iGPU) eliminates per-length shader recompilation so every `≤6.4s` clause runs at flat steady-state latency — **`169–176 ms`** on RTX 5080 (up to `35×` RT on a `6.14s` clause) and **`1,477–1,535 ms`** on Intel iGPU (up to `4.0×` RT). Note that shorter clauses under `6.4s` also execute at the fixed `320`-frame bucket latency rather than scaling linearly down.

---

## Repository Navigation

| Path | Description |
|---|---|
| [`runtime/`](runtime/README.md) | Zero-Python Node ESM runtime (`@kbertvits/runtime`), single-source JS ZH/EN G2P, and `cli.mjs` |
| [`skills/kbertvits/SKILL.md`](skills/kbertvits/SKILL.md) | Agent-first Skill file for autonomous synthesis, benchmarking, voice fine-tuning, and export |
| [`docs/KBOT_INTEGRATION.md`](docs/KBOT_INTEGRATION.md) | Production Electron / KBot embedding contract, 7-file SHA-256 ledger, and notice checklist |
| [`kbertvits/`](kbertvits/) | Python R&amp;D stack (`model/cfm.py`, `model/hift.py`, clean-room `align/`, `train/`, `distill/`, `export/`) |
| [`scripts/package_v3_release.py`](scripts/package_v3_release.py) | Deterministic bundler for HuggingFace &amp; ModelScope model releases + audio samples |
| [`DATA_POLICY.md`](DATA_POLICY.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Mandatory corpus provenance allowlist/blocklist and permissive dependency license ledger |
