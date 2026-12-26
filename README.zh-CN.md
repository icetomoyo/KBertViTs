<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-zh-light.svg" />
  <img alt="KBertViTs v3 — 零 Python 端侧中英语音合成引擎" src="docs/assets/hero-zh-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://huggingface.co/icetomoyo/kbertvits-v3-4spk"><img alt="HuggingFace 权重" src="https://img.shields.io/badge/HuggingFace-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%20(144.77%20MiB)-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <a href="https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk"><img alt="ModelScope 国内高速镜像" src="https://img.shields.io/badge/ModelScope-%E5%9B%BD%E5%86%85%E9%AB%98%E9%80%9F%E9%95%9C%E5%83%8F-624AFF?style=flat-square" /></a>
  <a href="LICENSE"><img alt="协议 MPL-2.0" src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MPL--2.0-166534?style=flat-square" /></a>
  <img alt="运行时 零 Python" src="https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E6%97%B6-%E9%9B%B6%20Python%20(Node%20ESM)-171717?style=flat-square" />
  <img alt="跨平台实测速度" src="https://img.shields.io/badge/%E9%80%9F%E5%BA%A6-CPU%202.1%C3%97%20%C2%B7%20%E6%A0%B8%E6%98%BE%204%C3%97%20%C2%B7%20%E7%8B%AC%E6%98%BE%E6%9C%80%E9%AB%98%2035%C3%97-0062CC?style=flat-square" />
  <img alt="AI 原生 CLI + Skill" src="https://img.shields.io/badge/%E4%BA%A4%E4%BA%92-AI%20%E5%8E%9F%E7%94%9F%20CLI%20%2B%20Skill-9A5B13?style=flat-square" />
</p>

<p>
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks">同机实测对比</a> ·
  <a href="#audio-samples">在线试听样本</a> ·
  <a href="#architecture">零 Python 架构</a> ·
  <a href="#quick-start">60 秒上手</a> ·
  <a href="#voice-customization">AI 原生音色微调</a> ·
  <a href="#licensing">开源协议与边界</a>
</p>

</div>

---

**KBertViTs**（`v3.1 / cfm_hift_v3`）是 **KodaX-AI** 推出的洁净室、可商用、桌面嵌入式**普通话 / 英语 / 中英混读（`zh-en`）**非自回归语音合成引擎（首发落地于 **KBot** 桌面助手）。引擎采用解耦的 **ModernBERT-CJE-tiny（含标点上下文）+ 2 层 RoPE Transformer 韵律时长预测器 + 10-Step OT-CFM + Apache-2.0 Fun-CosyVoice3 HiFTNet** 架构，完整四音色 24 kHz 离线包仅 **`144.77 MiB`**（`110.85M` 参数，`int8-hybrid` 混合精度，`cfm_encoder` 保留 FP16 实现 `0.0` 帧时长漂移与原生多句自然停顿），通过纯 Node ESM 运行时 `@kbertvits/runtime` 直接嵌入 Electron / Node 应用——**零 Python、零 PyTorch、零 FFmpeg、零冗余 WebUI、零外部侧车进程**。

| Windows DirectML 实测 | 纯 CPU 实测（自适应 6 线程） | 离线包总大小 | `v3.1` 自然停顿与节奏 |
|:---:|:---:|:---:|:---:|
| **`4.0× – 35×` 实时** | **`2.2× – 2.8×` 实时** | **`144.77 MiB`** | **原生停顿 + 换行分段** |
| RTX 5080 `~170–298 ms` · Intel 核显 `~1.5 s`（`4.0×`） | Win `2.2×` · M2 Max `2.6×` · Linux `2.8×`（无独显） | 比 `MOSS-TTS-Nano-INT8` **小 `2.6×`** | `。！？` `447–509 ms` · `\n` `340 ms` · `\n\n` `480 ms` |

---

<h2 id="benchmarks">端侧对比全景：KBertViTs v3 vs MOSS-TTS-Nano / Qwen3-TTS / CosyVoice3</h2>

结合**同机同进程 Node 实测 A/B**（对比 KBot 原先内置的自回归模型 `MOSS-TTS-Nano-100M-INT8`）与主流商用开源语音大模型（`Qwen3-TTS-12Hz-0.6B-CustomVoice Q8_0`、`Fun-CosyVoice3-0.5B-2512`）的官方参数/权重规格，全面展示端侧落地差距：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-zh-light.svg" />
  <img alt="KBertViTs v3 对比 MOSS-TTS-Nano、Qwen3-TTS 与 CosyVoice3 基准" src="docs/assets/benchmarks-zh-light.svg" width="100%" />
</picture>

<br />

### 主流可商用开源 TTS 端侧落地参数对比（`24 kHz`）

| 引擎 / 模型 | 架构范式 | 参数规模 | 离线权重体积 | 运行时与依赖 | 桌面端速度 / 硬件门槛 | 开源协议 |
|---|---|---:|---:|---|---|---|
| **`KBertViTs v3.1`** *（本方案）* | **非自回归**（ModernBERT + 2L Trans-DP + 10-Step OT-CFM + HiFTNet） | **`110.9M`** | **`144.77 MiB`**（`1×`） | **进程内纯 Node ESM**（`onnxruntime-node`，**零 Python / 零侧车 / 零 FFmpeg**） | **纯 CPU 6T `2.2×–2.8×`**（Win / M2 Max / Linux）· **Intel 核显 `4.0×`** · **RTX 5080 DML 最高 `35×`** | **`MPL-2.0`** *（+ MIT/Apache）* |
| **`MOSS-TTS-Nano-INT8`** | **自回归**（12L Global + Local VQ） | `~100M` *（不含 Codec）* | `375.93 MiB`（**`2.6×`**） | Node ONNX（`onnxruntime-node`，自回归 KV-Cache 仅 CPU） | 同机 CPU 4T **`5.42 s` 均值**（慢 `1.55×`）· 自回归拖尾时长 `+45%` | `Apache-2.0` |
| **`Qwen3-TTS-0.6B-CustomVoice`（`Q8_0`）** | **自回归**（0.6B LM + 12 Hz 语音编解码） | `~0.9B` *（0.6B LM + Codec）* | `1.59 GiB` GGUF + `~56 MiB` `audio.cpp`（**`11.7×`**） | 外部 C++ 侧车进程（`audio.cpp` HTTP 服务，Vulkan / CPU） | 需 Vulkan 独显或高核 CPU + 独立进程托管 | `Apache-2.0` |
| **`Fun-CosyVoice3-0.5B-2512`** | **自回归** LLM + 22L DiT Flow + HiFTNet | `~1.0B+` *（0.5B LLM + DiT + S3Tok + HiFT）* | `~3.4+ GB`（`llm 2.02G + flow 1.33G + hift 83M`）（**`~24×`**） | Python + PyTorch + CUDA（+ `torchaudio` / FFmpeg） | 面向服务端 / 独立 CUDA 显卡，不适合轻量化桌面内嵌 | `Apache-2.0` |

> **为什么体积小 `24×` 还能保持 24 kHz 无颤音音质与自然停顿？** `KBertViTs v3.1` 直接复用 `Fun-CosyVoice3` 开源 Apache-2.0 的 **Causal HiFTNet** 声码器（`46.34 MiB` FP16 + F0 FP32），前方替换为仅 **`98 MiB`** 的 `int8-hybrid` 非自回归 `ModernBERT + 2L Transformer 韵律时长预测器 (FP16) + 10-Step OT-CFM` 主干（PyTorch vs ORT Mel-L1 误差仅 `0.0155`，时长误差 `0.0` 帧）。

### 跨平台真机实测对比（`v0.1.1`，5 句不同长度 `1.50 s – 6.14 s` 连续合成）

以下全部为 `@kbertvits/runtime@0.1.1` 在真实硬件上启用 `provider: "auto"`、自适应线程与后台 `synth.warmup()` 后，连续合成 5 句不同长度中英文本（`1.50 s`～`6.14 s`）的端到端实测结果：

| 平台与实测硬件 | 会话加载 | 后台预热 `warmup()` | 优化前（冷启动 / 换句长抖动） | 优化后（每句稳定耗时） | 最佳 RTF（`6.14 s` 长句） |
|---|---:|---:|---|---|---|
| **Windows · NVIDIA RTX 5080**（`DirectML dev 0`） | `1.81 s` *（原 2.47–4.62 s）* | `1.42 s` | `2,588 ms` 冷启动 / `~690 ms` 抖动 | **`169 – 176 ms`** *（零抖动，320 帧主桶）* | **`0.029`**（**`35×` 实时**） |
| **Windows · Intel 核显**（`DirectML dev 1`） | `2.50 s` *（原 3.05 s）* | `7.60 s` | `15,633 ms` 冷启动 / `3.8–8.3 s` 抖动 | **`1,477 – 1,535 ms`** *（零抖动，320 帧主桶）* | **`0.250`**（**`4.0×` 实时**） |
| **Linux aarch64**（Colima Docker 6 vCPU，`auto → CPU 6T`） | `721 ms` | `~110 ms` | `2,966 ms` *（4 线程）* | **`2,227 ms`** *（6.14 s 句）* | **`0.363`**（**`2.8×` 实时**） |
| **macOS · Apple M2 Max**（`auto → CPU 6T`） | `662 ms` | `114 ms` | `3,080 ms` *（4T）* / `4,456 ms` *（8T）* | **`636 – 2,431 ms`** *（1.50–6.14 s 句）* | **`0.386`**（**`2.6×` 实时**） |
| **Windows · Core Ultra 7 270K**（`CPU 6T`） | `1.38 s` | `109 ms` | `3,404 ms` *（4 线程）* | **`2,881 ms`** *（6.14 s 句）* | **`0.469`**（**`2.1×` 实时**） |

> **口径透明说明（DirectML 320 帧分桶与 RTF 的关系）**：`v0.1.1` 在 DirectML 下将所有 `≤ 6.40 s` 分句统一补齐到预编译的 **`320` 帧主桶**再精确裁切 PCM，因此任意 `6.4 s` 内句子耗时几乎恒定（RTX 5080 `~170 ms`、Intel 核显 `~1.5 s`，彻底消除换句长重编译抖动）。对应 RTF 随句长线性变化：RTX 5080 上 `1.50 s` 短句约 **`8.9×`**、`6.14 s` 句最高 **`35×`**；Intel 核显上 `1.50 s` 短句约 **`1.0×`**、`6.14 s` 句最高 **`4.0×`**。

<details>
<summary><strong>展开同机 4 句 A/B 实测数据（`KBertViTs v3` vs `MOSS-TTS-Nano-INT8`）与内存占用</strong></summary>

<br />

### 同机 4 句 A/B 对决（`24 kHz` 离线 WAV，Core Ultra 7 270K + RTX 5080，`onnxruntime-node`）

| 测试句 | `KBertViTs v3`（RTX 5080 DML，`v0.1.1`） | `KBertViTs v3`（纯 CPU 4T） | `MOSS-TTS-Nano-INT8`（CPU 4T，自回归） | 耗时领先（5080 / CPU 4T） |
|---|---:|---:|---:|---:|
| **Case 1 · 中文自然助手播报**（33 字） | **`204 ms`**（时长 `5.74s`，RTF `0.036`） | **`3.27 s`**（时长 `5.74s`，RTF `0.570`） | `5.59 s`（时长 `9.04s`，RTF `0.619`） | **`27.4×`** / **`1.71×`** |
| **Case 2 · 中英技术混读**（`7.26s` → 落入 `512` 帧桶） | **`759 ms`**（时长 `7.26s`，RTF `0.105`） | **`4.35 s`**（时长 `7.26s`，RTF `0.600`） | `5.82 s`（时长 `8.96s`，RTF `0.649`） | **`7.7×`** / **`1.34×`** |
| **Case 3 · 中文温暖口语**（36 字） | **`187 ms`**（时长 `5.66s`，RTF `0.033`） | **`3.29 s`**（时长 `5.66s`，RTF `0.581`） | `5.57 s`（时长 `8.88s`，RTF `0.627`） | **`29.8×`** / **`1.69×`** |
| **Case 4 · 英文技术播报**（14 词） | **`189 ms`**（时长 `5.22s`，RTF `0.036`） | **`3.03 s`**（时长 `5.22s`，RTF `0.581`） | `4.70 s`（时长 `7.84s`，RTF `0.600`） | **`24.9×`** / **`1.55×`** |
| **4 句平均耗时 / 平均产出时长** | **`335 ms`** / **`5.97 s`** | **`3.49 s`** / **`5.97 s`** | `5.42 s` / `8.68 s`（拖长 `+45%`） | **`16.2×`** / **`1.55×`** |
| **离线模型包体积** | **`133.81 MiB`**（内置 4 音色） | **`133.81 MiB`**（内置 4 音色） | `375.93 MiB` | **体积小 `2.8×`** |

*Windows x64 峰值内存 RSS 实测（`node runtime/cli.mjs bench`）：纯 CPU（4T / 8T）约 **`757–760 MiB`**，DirectML 约 **`808 MiB`**。Case 2 为未分句的 `7.26 s` 整句，超过 `6.40 s`（`320` 帧）主桶并首次编译 `512` 帧桶；实际流式对话（`synthesizeStream`）按标点切分后几乎全部命中 `320` 帧主桶。*

</details>

> **为什么坚持 `int8-hybrid` 混合精度而非粗暴全 INT8？** 声学主干（`modernbert` + `cfm_encoder` + `cfm_estimator`）采用 Per-Channel INT8 存储 + FP32 计算，将体积压到原版 1/4 且 PyTorch vs ORT Mel-L1 误差仅 **`0.0235`**（时长误差 **`0.0` 帧**）；而冻结的 Apache-2.0 **Fun-CosyVoice3 HiFTNet** 声码器刻意保留 **FP16 + F0 预测器 FP32**，彻底杜绝高频谐波毛刺与电音颤音。

---

<h2 id="audio-samples">四音色与 A/B 实机试听样本（24 kHz 纯 Node 合成）</h2>

> **一键在线试听**：由于 GitHub Markdown 会过滤 `<audio>` 标签，前往 **[ModelScope 国内高速模型卡](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk)** 或 **[HuggingFace 模型卡](https://huggingface.co/icetomoyo/kbertvits-v3-4spk#audio-samples)** 即可直接在网页内点播全部 4 个内置音色以及与 `MOSS-TTS-Nano-INT8` 的同句 A/B 对比（均为 `node runtime/cli.mjs` 零后期直出）：

| 音色 / 对比组 | 语种与角色定位 | HuggingFace 直链 | ModelScope 国内镜像 |
|---|---|---|---|
| **`kbot_lin`** *（默认）* | 林清 · 知性自然女声 · 中 / 英 / 混读 | [kbot_lin_mix_pr.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_lin_mix_pr.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_mio`** | 暖暖 · 温暖亲和女声 · 中 / 中英口语 | [kbot_mio_warm.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_mio_warm.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_chen`** | 陈默 · 沉稳清晰男声 · 中 / 英播报 | [kbot_chen_en.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_chen_en.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`kbot_su`** | 苏悦 · 活泼轻快女声 · 中 / 中英交互 | [kbot_su_lively.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_su_lively.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`v3.1` 换行与分段** | 无标点标题 + 列表单换行 `\n` + 空行分段 `\n\n` + 双句连读 | [kbot_lin_multiline.wav](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/kbot_lin_multiline.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **`v3.1` vs `v3.0` 节奏对比** | 同句三连句对比（`6.04s` 原生停顿 vs `5.36s` 旧版） | [v3.1](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/prosody_v3_1_lin.wav) · [v3.0](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/prosody_v3_0_lin.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **A/B · 中文助手播报** | `KBertViTs v3`（CPU 4T `3.27s` / 5080 DML `204ms`）vs `MOSS-Nano`（`5.59s`） | [我方](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_moss_nano.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **A/B · 中英技术混读** | `KBertViTs v3`（CPU 4T `4.35s` / 5080 DML `759ms`）vs `MOSS-Nano`（`5.82s`） | [我方](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_moss_nano.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |

---

<h2 id="architecture">v3 解耦架构：单源纯 JS G2P + OT-CFM + HiFTNet（零 Python）</h2>

开源 TTS 落地桌面端长期面临两大痛点：依赖数 GB Python/CUDA/FFmpeg 环境无法随客户端分发，或 Python 训练与 JS 推理两套前端导致读音分叉。**KBertViTs v3** 用唯一一份纯 JS 中英 G2P 贯通训推，并将洁净室 MAS 完全隔离在训练期：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-zh-light.svg" />
  <img alt="KBertViTs v3 零 Python 端侧流式架构" src="docs/assets/architecture-zh-light.svg" width="100%" />
</picture>

- **单源纯 JS 中英 G2P**：基于 `pinyin-pro` + BSD-2-Clause `CMUdict`，内置普通话变调、中英技术词规范化与分句切分；Python 离线预处理时批调 `runtime/g2p-batch.mjs`，确保训推 100% 同音素。
- **零 GAN 解耦声学合成**：10-Step Cosine Euler OT-CFM（`CFG=0.7`）直接预测干净的 50 Hz 80-bin Log-Mel（`hop=480`），交由冻结的 Apache-2.0 **Fun-CosyVoice3 HiFTNet** 渲染 24 kHz 波形——告别 GAN 崩溃与高频颤音。
- **毫秒级步级打断（`AbortSignal`）**：流式分句间与每一步 ODE 迭代前均检查中断信号，用户一开口瞬间收声——可与 KodaX-AI 兄弟项目 **[KVoice（`kvoice-turn-hybrid`，`17.26 MB` 端侧轮次检测）](https://github.com/icetomoyo/KVoice)** 组成 100% 零 Python 全离线双工语音交互闭环。

---

<h2 id="quick-start">60 秒零 Python 快速上手</h2>

### 1. 拉取四音色离线权重包（`144.77 MiB`）

```bash
# 方式 A：ModelScope（国内高速镜像推荐）
modelscope download --model icetomoyo/kbertvits-v3-4spk --local_dir ./kbertvits-v3-4spk

# 方式 B：HuggingFace（海外节点）
hf download icetomoyo/kbertvits-v3-4spk --local-dir ./kbertvits-v3-4spk
```

### 2. 纯 Node 命令行合成与测速（`Node >= 22.13`）

```bash
cd runtime && npm install

# 推荐 --provider auto：跨平台自动硬件加速并无感回落 CPU（双显卡本可加 --device-id <索引>）
node cli.mjs synth \
  --model-dir ../kbertvits-v3-4spk \
  --provider auto --voice kbot_lin \
  --text "你好，本地离线语音引擎已经就绪，API v3.0 准备完毕。" \
  --out demo.wav --json

# 端到端基准测速（支持 auto | cpu | dml | cuda | coreml）
node cli.mjs bench --model-dir ../kbertvits-v3-4spk --provider auto --threads 4 --runs 5 --json
```

### 3. Electron / Node 进程内直接嵌入（`@kbertvits/runtime`）

```js
import { createSynthesizer, encodeWavPcm16 } from '@kbertvits/runtime';

const synth = await createSynthesizer({
  modelDir: './kbertvits-v3-4spk',
  provider: 'auto',  // Win: 独显->核显->CPU | Linux: CUDA->CPU | macOS: CPU
  // deviceId: 1,    // 可选：双显卡本独显索引（Electron 可通过 app.getGPUInfo('basic') 获取）
});
await synth.warmup({ voice: 'kbot_lin' }); // 可选：启动时预编译 DirectML 320 帧主桶，首句零冷启动编译

const controller = new AbortController(); // 用户打断时调用 controller.abort()
try {
  for await (const chunk of synth.synthesizeStream('你好，API v3.0 准备完毕。', {
    voice: 'kbot_lin',
    signal: controller.signal,
  })) {
    playAudio(encodeWavPcm16(chunk.pcm, chunk.sampleRate));
  }
} finally {
  await synth.close(); // 退出前释放 ORT Session
}
```

### 4. 跨平台硬件加速与自动降级指南

| 操作系统 | `provider: "auto"` 自动降级链 | 可显式指定 | 简要集成建议 |
|---|---|---|---|
| **Windows (`win32`)** | `dml(deviceId)` → `dml` → `cpu` | `dml`、`cpu` | **免装 CUDA**（兼容 NVIDIA / AMD / Intel 独显与核显）。双显卡本推荐用 Electron 内置 `app.getGPUInfo('basic')` 优先取独显索引传 `deviceId`，自动走「独显 → 核显 → 纯 CPU」三级回落。 |
| **Linux (`linux`)** | `cuda(deviceId)` / `cuda` → `cpu` | `cuda`、`cpu` | 需本机具备 CUDA / cuDNN 运行库；无 CUDA 环境时自动无感回落 CPU。 |
| **macOS (`darwin`)** | `cpu` | `coreml` *（实验性 → `cpu`）*、`cpu` | 默认保守走 CPU 避免动态 shape 在 CoreML 上的编译抖动；如需测试可显式传 `provider: "coreml"`。 |

> **桌面防哑火提示**：半途失败的加速后端 Session 会自动释放（可通过 `synth.provider` 与 `synth.deviceId` 查看最终生效后端）；若遇极老核显驱动在首次推理 `run()` 时抛错，建议在 Worker 首次 `synthesize` 外层捕获并自动重建为 `provider: "cpu"` 重试。完整 Electron / KBot 接入代码与 SHA-256 清单见 [`docs/KBOT_INTEGRATION.md`](docs/KBOT_INTEGRATION.md)。

---

<h2 id="voice-customization">15 秒弹窗录音 &amp; AI 原生单卡音色克隆（CLI + Skill，零常驻 WebUI）</h2>

**KBertViTs 坚持 AI 原生与轻量化设计**：不做臃肿常驻的 WebUI 服务端，而是提供 **按需弹出、录完即关的本地 24 kHz 录音小窗（`node runtime/cli.mjs record`）+ 结构化 `--json` CLI + [`skills/kbertvits/SKILL.md`](skills/kbertvits/SKILL.md)**。

### 方式 A：15 秒快速克隆（推荐，无需 15 分钟安静录音棚）

你只需要找一个安静的 **15 秒** 在弹出小窗里念 1～3 句（或直接拖入已有干声 WAV），剩下的中英双语语料由**隔离环境 `.venv-teacher`** 中的 Apache-2.0 开源教师（`Qwen/Qwen3-TTS-12Hz-1.7B-Base`）自动代录扩增，经零 FFmpeg `openai/whisper-small`（MIT）CER 质检过滤后微调并导出 **`145 MiB`** 零 Python 离线 ONNX 包：

```bash
# 一次性准备隔离教师环境（不污染主 .venv 与桌面运行时）
uv venv .venv-teacher --python 3.12
uv pip install --python .venv-teacher/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match torch==2.14.1+cu130 qwen-tts soundfile

# 1. 弹出极简无地址栏 24 kHz 录音小窗（录 1～3 句约 15 秒，点完成后自动关闭）
node runtime/cli.mjs record --out ./work/my_voice_rec --speaker my_voice --mode clone --json

# 2. 一键完成扩增 -> Whisper CER 过滤 -> 预处理 -> 单卡微调 -> 导出 int8-hybrid ONNX
python -m kbertvits.distill clone \
  --speaker my_voice --consent self \
  --record-dir ./work/my_voice_rec \
  --work-dir ./work/my_voice_clone \
  --out-onnx ./exports/my_voice_onnx \
  --base-ckpt ./kbertvits-v3.1-base.pt \
  --hift ./pretrained/cosyvoice3-hift/hift.pt \
  --count 120 --max-steps 1500 --quant int8-hybrid --json
```

### 方式 B：多句真人直录 / 已有音频目录微调（零教师模型依赖）

若已有合法授权的 `.wav`/`.flac`/`.ogg` 干声及同名 `.txt` 字幕（或通过 `node runtime/cli.mjs record --mode studio --preset quick` 录制多句），拉取 **`134.91 MiB`** 精简微调底模（`kbertvits-v3.1-base.pt`），单张消费级 GPU 4 条命令跑通专属音色：

```bash
# 1. 音频目录一键生成 DATA_POLICY.md 合规 manifest.jsonl（自动识别中/英/混读）
python -m kbertvits.train prepare-voice \
  --audio-dir ./my_voice_wavs --out ./work/manifest.jsonl \
  --speaker my_voice --source-id my_studio_v1 \
  --license Commercial-Licensed --provenance licensed_actor --json

# 2. 零 FFmpeg 50 Hz 80-Mel + 单源 JS G2P + ModernBERT 特征缓存
python -m kbertvits.train preprocess-cfm \
  --manifest ./work/manifest.jsonl --cache-dir ./work/cfm_cache \
  --bert KdaiP/ModernBERT-CJE-tiny --json

# 3. 基于 kbertvits-v3.1-base.pt 单卡 AMP 微调（零 GAN 崩溃）
python -m kbertvits.train train-cfm \
  --cache-dir ./work/cfm_cache --output-dir ./work/cfm_ckpt \
  --finetune-from ./kbertvits-v3.1-base.pt \
  --max-steps 2000 --batch-size 16 --learning-rate 1e-4 --cache-in-memory --json

# 4. 导出 int8-hybrid 离线 ONNX 包 + PyTorch vs ORT Mel-L1 数值门禁校验
python -m kbertvits.export \
  --checkpoint ./work/cfm_ckpt/checkpoint_latest.pt \
  --hift ./pretrained/cosyvoice3-hift/hift.pt \
  --bert KdaiP/ModernBERT-CJE-tiny \
  --speakers my_voice --default-voice my_voice \
  --quant int8-hybrid --out ./exports/my_voice_onnx --verify --json
```

---

<h2 id="licensing">内置四音色、开源协议（`MPL-2.0`）与诚实的能力边界</h2>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/voices-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/voices-zh-light.svg" />
  <img alt="KBertViTs 四音色与零 GPL/NC/SA 商用合规溯源" src="docs/assets/voices-zh-light.svg" width="100%" />
</picture>

### 开源协议（`MPL-2.0`）与全链路洁净室溯源

- **源码开源协议**：采用 **[Mozilla Public License 2.0（`LICENSE`）](LICENSE)** —— 文件级弱传染协议：修改 `KBertViTs` 现有源码文件需按 `MPL-2.0` 开源回馈；在闭源商业客户端中集成/分发引擎代码与 ONNX 权重完全合法，仅需保留 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE) 署名（同时支持 KodaX-AI 商业双授权）。
- **100% 零 GPL / 零 SA / 零 NC 溯源**：从零洁净室重写训练用 MAS（`kbertvits/align/`），零 FFmpeg/PyAV/torchcodec/torchaudio，全部上游组件与训练语料均经 [`DATA_POLICY.md`](DATA_POLICY.md) 审计（详情见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）：
  - `KdaiP/ModernBERT-CJE-tiny`（`MIT`）、`FunAudioLLM/Fun-CosyVoice3-0.5B-2512` HiFTNet（`Apache-2.0`）、`AISHELL-3`（`Apache-2.0`）、`LibriTTS-R`（`CC-BY-4.0`）、`Qwen/Qwen3-TTS-12Hz-1.7B-Base`（`Apache-2.0` 无反蒸馏条款合成四音色），以及 MIT 架构/前端参考（`BertVITS2pp`、`Matcha-TTS`、`GPT-SoVITS`、`Stable Audio Tools`）。

### 诚实的能力边界

- **音色定制采用「单卡微调」，而非推理期 Zero-Shot 克隆**：`v3.1` 刻意使用静态 512 维音色向量表（`speakers.json`），以换取 `144.77 MiB` 极小体积、CPU/DirectML 高速推理，并天然规避端侧未授权声音克隆滥用风险。需要定制新音色时，直接走上方 4 步微调管线即可。
- **语种范围**：当前聚焦**中文普通话（`zh`）、英语（`en`）与中英混读（`zh-en`）**，刻意未在桌面运行时引入重型日韩 G2P 外部依赖。
- **Windows DirectML 首次编译预热与显卡分层**：自 `v0.1.1` 起，`@kbertvits/runtime` 已采用 DirectML 混合 CPU 前端 + `320` 帧（`6.40s`）主桶 Mel Bucketing，启动时后台调用一次 `synth.warmup()`（RTX 5080 约 `1.4 s`，Intel 核显约 `7.6 s`）即可预编译主桶 GPU shader，消除换句长重编译抖动，使每句 `≤6.4s` 合成稳定在 **RTX 5080 `169–176 ms`**（`6.14s` 句最高 `35×` 实时）或 **Intel 核显 `1,477–1,535 ms`**（最高 `4.0×` 实时）。需注意短句同样运行在固定 `320` 帧主桶耗时上，不会随字数减少而线性缩短。

---

## 仓库目录导览

| 路径 | 说明 |
|---|---|
| [`runtime/`](runtime/README.md) | 零 Python Node ESM 运行时（`@kbertvits/runtime`）、单源纯 JS 中英 G2P 与 `cli.mjs` |
| [`skills/kbertvits/SKILL.md`](skills/kbertvits/SKILL.md) | AI 原生 Agent Skill：自主合成、测速、单卡音色微调与 ONNX 导出 |
| [`docs/KBOT_INTEGRATION.md`](docs/KBOT_INTEGRATION.md) | Electron / KBot 桌面集成契约、7 文件 SHA-256 与商业发行清单 |
| [`kbertvits/`](kbertvits/) | Python 研发训练栈（`model/cfm.py`、`model/hift.py`、洁净室 `align/`、`train/`、`distill/`、`export/`） |
| [`scripts/package_v3_release.py`](scripts/package_v3_release.py) | 一键生成 HuggingFace / ModelScope 自包含发布包、双平台模型卡与试听样本 |
| [`DATA_POLICY.md`](DATA_POLICY.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | 语料白名单/黑名单合规门禁与全量第三方宽松协议台账 |
