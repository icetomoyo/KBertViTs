<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-zh-light.svg" />
  <img alt="KBertViTs v3 — 零 Python 端侧中英语音合成引擎" src="docs/assets/hero-zh-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://huggingface.co/icetomoyo/kbertvits-v3-4spk"><img alt="HuggingFace 权重" src="https://img.shields.io/badge/HuggingFace-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%20(133.81%20MiB)-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <a href="https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk"><img alt="ModelScope 国内高速镜像" src="https://img.shields.io/badge/ModelScope-%E5%9B%BD%E5%86%85%E9%AB%98%E9%80%9F%E9%95%9C%E5%83%8F-624AFF?style=flat-square" /></a>
  <a href="LICENSE"><img alt="协议 MPL-2.0" src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MPL--2.0-166534?style=flat-square" /></a>
  <img alt="运行时 零 Python" src="https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E6%97%B6-%E9%9B%B6%20Python%20(Node%20ESM)-171717?style=flat-square" />
  <img alt="DirectML 31倍实时" src="https://img.shields.io/badge/DirectML-31%C3%97%20%E5%AE%9E%E6%97%B6-0062CC?style=flat-square" />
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

**KBertViTs**（`v3 / cfm_hift_v3`）是 **KodaX-AI** 推出的洁净室、可商用、桌面嵌入式**普通话 / 英语 / 中英混读（`zh-en`）**非自回归语音合成引擎（首发落地于 **KBot** 桌面助手）。引擎采用解耦的 **ModernBERT-CJE-tiny + 10-Step OT-CFM + Apache-2.0 Fun-CosyVoice3 HiFTNet** 架构，完整四音色 24 kHz 离线包仅 **`133.81 MiB`**（`int8-hybrid` 混合精度），通过纯 Node ESM 运行时 `@kbertvits/runtime` 直接嵌入 Electron / Node 应用——**零 Python、零 PyTorch、零 FFmpeg、零冗余 WebUI、零外部侧车进程**。

| Windows DirectML 实测 | 纯 CPU 实测速度 | 离线包总大小 | 开源与商用合规 |
|:---:|:---:|:---:|:---:|
| **`0.032 RTF`（`31×`）** | **`0.471 RTF`（`2.1×`）** | **`133.81 MiB`** | **`MPL-2.0` · 100% 洁净** |
| 6.02s 句稳态仅 `195 ms`（首包 `~60–120 ms`） | 8 线程 CPU（4 线程 `2.0×`，无独显流畅） | 比 `MOSS-TTS-Nano-INT8` **小 `2.8×`** | 零 GPL/AGPL · 零 NC/SA · 零 FFmpeg |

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
| **`KBertViTs v3`** *（本方案）* | **非自回归**（ModernBERT + 10-Step OT-CFM + HiFTNet） | **`109.9M`** | **`133.81 MiB`**（`1×`） | **进程内纯 Node ESM**（`onnxruntime-node`，**零 Python / 零侧车 / 零 FFmpeg**） | **DirectML `0.032 RTF`（`31×`，`195 ms`）** · **纯 CPU 8T `0.471 RTF`（`2.1×`）** · 自动三级降级 | **`MPL-2.0`** *（+ MIT/Apache）* |
| **`MOSS-TTS-Nano-INT8`** | **自回归**（12L Global + Local VQ） | `~100M` *（不含 Codec）* | `375.93 MiB`（**`2.8×`**） | Node ONNX（`onnxruntime-node`，自回归 KV-Cache 仅 CPU） | 同机 CPU 4T **`5.42 s` 均值**（慢 `1.55×`）· 自回归拖尾时长 `+45%` | `Apache-2.0` |
| **`Qwen3-TTS-0.6B-CustomVoice`（`Q8_0`）** | **自回归**（0.6B LM + 12 Hz 语音编解码） | `~0.9B` *（0.6B LM + Codec）* | `1.59 GiB` GGUF + `~56 MiB` `audio.cpp`（**`12.6×`**） | 外部 C++ 侧车进程（`audio.cpp` HTTP 服务，Vulkan / CPU） | 需 Vulkan 独显或高核 CPU + 独立进程托管 | `Apache-2.0` |
| **`Fun-CosyVoice3-0.5B-2512`** | **自回归** LLM + 22L DiT Flow + HiFTNet | `~1.0B+` *（0.5B LLM + DiT + S3Tok + HiFT）* | `~3.4+ GB`（`llm 2.02G + flow 1.33G + hift 83M`）（**`~26×`**） | Python + PyTorch + CUDA（+ `torchaudio` / FFmpeg） | 面向服务端 / 独立 CUDA 显卡，不适合轻量化桌面内嵌 | `Apache-2.0` |

> **为什么体积小 `26×` 还能保持 24 kHz 无颤音音质？** `KBertViTs v3` 直接复用 `Fun-CosyVoice3` 开源 Apache-2.0 的 **Causal HiFTNet** 声码器（`46.34 MiB` FP16 + F0 FP32），但把前方 `~3.3 GB` 的 PyTorch/CUDA LLM+DiT 替换成了仅 **`87 MiB`** 的 Per-Channel INT8 非自回归 `ModernBERT + 10-Step OT-CFM` 主干（PyTorch vs ORT Mel-L1 误差仅 `0.0235`，时长误差 `0.0` 帧）。

<details>
<summary><strong>展开完整同机 4 句 A/B 实测数据（`KBertViTs v3` vs `MOSS-TTS-Nano-INT8`）与稳态基准表</strong></summary>

<br />

### 同机 4 句 A/B 对决（`24 kHz` 离线 WAV，`onnxruntime-node`）

| 测试句 | `KBertViTs v3`（DirectML GPU） | `KBertViTs v3`（纯 CPU 4T） | `MOSS-TTS-Nano-INT8`（CPU 4T，自回归） | 耗时领先（DML / CPU） |
|---|---:|---:|---:|---:|
| **Case 1 · 中文自然助手播报**（33 字） | **`983 ms`**（时长 `5.74s`，RTF `0.171`） | **`3.27 s`**（时长 `5.74s`，RTF `0.570`） | `5.59 s`（时长 `9.04s`，RTF `0.619`） | **`5.7×`** / **`1.71×`** |
| **Case 2 · 中英技术混读**（含 `PR review / API v3.0`） | **`798 ms`**（时长 `7.26s`，RTF `0.110`） | **`4.35 s`**（时长 `7.26s`，RTF `0.600`） | `5.82 s`（时长 `8.96s`，RTF `0.649`） | **`7.3×`** / **`1.34×`** |
| **Case 3 · 中文温暖口语**（36 字） | **`689 ms`**（时长 `5.66s`，RTF `0.122`） | **`3.29 s`**（时长 `5.66s`，RTF `0.581`） | `5.57 s`（时长 `8.88s`，RTF `0.627`） | **`8.1×`** / **`1.69×`** |
| **Case 4 · 英文技术播报**（14 词） | **`680 ms`**（时长 `5.22s`，RTF `0.130`） | **`3.03 s`**（时长 `5.22s`，RTF `0.581`） | `4.70 s`（时长 `7.84s`，RTF `0.600`） | **`6.9×`** / **`1.55×`** |
| **4 句平均耗时 / 平均产出时长** | **`0.79 s`** / **`5.97 s`** | **`3.49 s`** / **`5.97 s`** | `5.42 s` / `8.68 s`（拖长 `+45%`） | **`6.9×`** / **`1.55×`** |
| **离线模型包体积** | **`133.81 MiB`**（内置 4 音色） | **`133.81 MiB`**（内置 4 音色） | `375.93 MiB` | **体积小 `2.8×`** |

### 稳态端侧性能实测（`node runtime/cli.mjs bench`，`6.02s` 中英混读句，`24 kHz`）

| 推理后端 | 平均耗时 | P95 耗时 | RTF（实时倍率） | 峰值内存 RSS |
|---|---:|---:|---:|---:|
| **Windows DirectML（`dml`）** | **`195 ms`** | `225 ms` | **`0.032`**（**快于实时 `31.0×`**） | `808 MiB` |
| **纯 CPU 8 线程（`cpu`）** | **`2.84 s`** | `3.39 s` | **`0.471`**（**快于实时 `2.1×`**） | `760 MiB` |
| **纯 CPU 4 线程（`cpu`）** | **`3.05 s`** | `3.45 s` | **`0.507`**（**快于实时 `2.0×`**） | `757 MiB` |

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
| **A/B · 中文助手播报** | `KBertViTs v3`（CPU `3.27s` / DML `983ms`）vs `MOSS-Nano`（`5.59s`） | [我方](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_01_zh_moss_nano.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |
| **A/B · 中英技术混读** | `KBertViTs v3`（CPU `4.35s` / DML `798ms`）vs `MOSS-Nano`（`5.82s`） | [我方](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_kbertvits.wav) · [MOSS](https://huggingface.co/icetomoyo/kbertvits-v3-4spk/resolve/main/samples/ab_02_mix_moss_nano.wav) | [前往魔搭试听](https://modelscope.cn/models/icetomoyo/kbertvits-v3-4spk) |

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

### 1. 拉取四音色离线权重包（`133.81 MiB`）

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

<h2 id="voice-customization">AI 原生单卡音色微调 / 克隆（CLI + Skill，零 WebUI）</h2>

**KBertViTs 坚持彻底的 AI 原生设计**：不做臃肿脆弱的 WebUI 页面，而是提供**核心库 + 结构化 `--json` CLI + [`skills/kbertvits/SKILL.md`](skills/kbertvits/SKILL.md)**。任何主流 Coding Agent（Claude Code / Codex / Cursor / Antigravity / KBot）加载 Skill 后即可全自动帮你完成语料合规校验、微调定制与 ONNX 导出。

准备好合法授权的 `.wav`/`.flac`/`.ogg` 音频及同名 `.txt` 字幕（或 TSV/CSV/JSONL 转写表），拉取 **`132.58 MiB`** 精简微调底模（`kbertvits-v3-base.pt`），单张消费级 GPU 4 条命令跑通专属音色：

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

# 3. 基于 kbertvits-v3-base.pt 单卡 AMP 微调（零 GAN 崩溃）
python -m kbertvits.train train-cfm \
  --cache-dir ./work/cfm_cache --output-dir ./work/cfm_ckpt \
  --finetune-from ./kbertvits-v3-base.pt \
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

- **音色定制采用「单卡微调」，而非推理期 Zero-Shot 克隆**：`v3` 刻意使用静态 512 维音色向量表（`speakers.json`），以换取 `133.81 MiB` 极小体积、CPU/DirectML 高速推理，并天然规避端侧未授权声音克隆滥用风险。需要定制新音色时，直接走上方 4 步微调管线即可。
- **语种范围**：当前聚焦**中文普通话（`zh`）、英语（`en`）与中英混读（`zh-en`）**，刻意未在桌面运行时引入重型日韩 G2P 外部依赖。
- **Windows DirectML 首次编译预热**：自 `v0.1.1` 起，`@kbertvits/runtime` 已采用 DirectML 混合 CPU 前端 + `320` 帧（`6.40s`）主桶 Mel Bucketing，启动时后台调用一次 `synth.warmup()` 即可预编译主桶 GPU shader，消除换句长重编译抖动，首句即可直达稳态 **`~195 ms`**（`31×` 实时）。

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
