# KBertViTs v3.1 → KBot 接入交接指南

本文档面向 KBot（`C:\Works\GitProj\KodaX-AI\KBot`）集成线程，说明如何将 **KBertViTs v3.1（自然韵律 Transformer DP + OT-CFM + Apache-2.0 CosyVoice3 HiFTNet）** 零 Python 本地离线 TTS 引擎与四音色模型包直接嵌入 Electron / Node 桌面端。

> **升级兼容提示（`v0.1.4`）**：`v3.1` 模型包（`prosody_version: 2`，8 输入 `cfm_encoder.onnx` + `bert_punct_features: true`）要求宿主同步升级到 **`@kbertvits/runtime >= 0.1.3`**（推荐 **`0.1.4`**，修复中英混读单字母 `A`、缩略词与 `1080P`/`Wi-Fi` 规范化并新增 `lexicon` 词典覆盖钩子，**无需重新下载 `v0.1.3` 模型权重**）；同时 `@kbertvits/runtime@0.1.4` 100% 向后兼容旧版 `v3.0` 模型包。

---

## 1. 交付物清单与本地路径

| 交付物 | 本地绝对路径 | 说明 |
| :--- | :--- | :--- |
| **零 Python Node 运行时** (`@kbertvits/runtime@0.1.4`) | `C:\Works\GitProj\KodaX-Voice\KBertViTs\runtime` | 纯 ESM（Node `>=22.13`），依赖 `pinyin-pro` + `cmu-pronouncing-dictionary` + 复用宿主 `onnxruntime-node`；**零 Python / PyTorch / FFmpeg / 外部侧车 exe** |
| **v3.1 四音色 ONNX 模型包** (`144.77 MiB`) | `C:\Works\GitProj\KodaX-Voice\KBertViTs\exports\kbot_4spk_v3_1_onnx` | 扁平 7 文件目录（已剔除训练正则说话人，仅含 4 个 KBot 锁定音色；内置自然句间停顿与换行/分段节奏） |
| **纯 CPU / DML 试听验收样本** | `C:\Works\GitProj\KodaX-Voice\KBertViTs\outputs\kbot_v3_1_node_verify` | 由 `node runtime/cli.mjs` 实机合成的 24 kHz WAV |

### 1.1 精度架构说明（`int8-hybrid` 混合精度，全链路 FP32 计算）

模型包采用兼顾体积、零颤音音质与零时长漂移的 **`int8-hybrid` 混合精度**（总参数量 **`110.85M`**）：

| 文件 | 字节数 (`MiB`) | 权重存储精度 | 运行计算精度 | SHA-256 |
| :--- | ---: | :--- | :--- | :--- |
| `modernbert.onnx` | `19,944,084` (`19.02`) | Per-channel INT8 | FP32 | `05f664fcb60a560e8a2f3825919ad9711ce9977b0ce76449a5bc245a65c7d9b7` |
| `tokenizer.json` | `1,259,347` (`1.20`) | JSON | — | `4b383d5c1ba8340fd6e655c05bd6999008596656ead6cfcbd674d498f4d01336` |
| `cfm_encoder.onnx` | `21,155,084` (`20.18`) | **FP16（保护 Transformer DP 零漂移）** | FP32 | `2371a7cd763dd20706e8873925bfe399018cc026b77c482cbb88008db91aeae6` |
| `cfm_estimator.onnx` | `60,803,247` (`57.99`) | Per-channel INT8 | FP32 | `63aa86126b92ea663996a9e0b2ec9384a4805961be67566fa44494482b49478b` |
| `hift_vocoder.onnx` | `48,586,022` (`46.34`) | **FP16（F0 预测器保 FP32）** | FP32 | `aa702ee55a58c75c180b457133c85c648548de125ba17eede8ea2f72e2a947e7` |
| `speakers.json` | `52,663` (`0.05`) | FP32 512-d embedding × 4 | — | `8ab25780b6729682e4687f54feed029b436bbdc1c346ee72135abcefb39075ca` |
| `config.json` | `4,808` (`0.00`) | `architecture: "cfm_hift_v3"`, `prosody_version: 2` | — | `3d5c000a1e754c11d7ff3b5c623017e66d2f8111a27557485b433b1121cac139` |

> **精度策略说明**：`v3.1` 刻意将 `cfm_encoder.onnx`（含 2 层 RoPE Transformer 时长预测器）与声码器 `hift_vocoder.onnx`（F0 保 FP32）保持 **FP16**，避免 INT8 量化引入 1 帧边界取整漂移或高频毛刺；大权重主干（`modernbert` + `cfm_estimator`）保持 Per-channel INT8，PyTorch vs ORT Mel-L1 误差低至 **`0.0155`**（时长误差 **`0.0` 帧**，总包 **`144.77 MiB`**）。

### 1.1.1 自然停顿与多行分段行为（`v3.1` 默认开启）

- **句内/多句原生韵律**：Transformer DP 结合标点位 ModernBERT 上下文特征，模型自身即可按语境产出自然停顿（实测 `!` `509 ms`、`.` `466 ms`、`?` `447 ms`、`,` `365 ms`、`、` `335 ms`、`;` `220 ms`），并在 `synthesizeStream()` 中通过 `naturalGrouping`（默认 `true`）自动合并短开场白与邻近短分句（上限 44 字）。
- **分句 / 换行 / 分段停顿**：`v3.1` 下 `synthesize()` 与 `synthesizeStream()` 默认启用分块边界停顿（`appendPause` 默认 `true`），自动区分单换行 `\n`（`340 ms`）、空行分段 `\n\n`（`480 ms`）、句末标点 `。！？`（`320 ms`）与逗号/分号（`160–240 ms`），并支持传 `pauseScale`（默认 `1.0`，`0` 为关闭额外边界静音）全局微调。

### 1.2 内置四音色定义（`speakers.json`）

| `voice` ID | 角色定位 | 语种表现 | 建议 UI 展示名 |
| :--- | :--- | :--- | :--- |
| `kbot_lin` *(default)* | 默认女声（知性自然） | 纯中 / 中英混读 / 英文 | 林清（默认女声） |
| `kbot_mio` | 温暖亲和女声（陪伴口语） | 纯中 / 中英混读 | 暖暖（温暖女声） |
| `kbot_chen` | 沉稳清晰男声（汇报播报） | 纯中 / 中英混读 / 纯英 | 陈默（沉稳男声） |
| `kbot_su` | 活泼轻快音色（候选） | 纯中 / 中英混读 | 苏悦（轻快女声） |

---

## 2. KBot 侧推荐接入架构

### 2.1 运行位置：放进常驻 Worker，复用预加载的 `onnxruntime-node`

KBot 已有 `product/workbench/desktop/voice-tts-worker.mjs` / `voice-inference-worker.mjs`（与 `local-tts-models.mjs` / `local-tts-adapter.mjs`）：
- **推荐默认 `provider: 'auto'`**：`@kbertvits/runtime` 已内置跨平台硬件加速与无感回落链（全部自动释放半途失败的 ORT Session，零句柄泄漏）：
  - **Windows (`win32`)**：若传入非 0 `deviceId`（双显卡本独显索引），按 **`dml(deviceId)`（独显）→ `dml`（核显/默认适配器）→ `cpu`** 三级自动降级；未传 `deviceId` 时按 **`dml` → `cpu`** 自动降级（免装 CUDA，支持 NVIDIA / AMD / Intel 核显与独显）。
  - **Linux (`linux`)**：按 **`cuda`（需本机安装 CUDA / cuDNN 运行库）→ `cpu`** 自动降级。
  - **macOS (`darwin`)**：`auto` 默认保守走 **`cpu`**（动态 shape 模型在 CoreML 上尚未经 Mac 实机测速，避免编译抖动拖慢首包）；需要实验性测试可显式传 `provider: 'coreml'`（失败自动回落 `cpu`）。
- **Windows 双显卡本优先识别独显（零额外原生依赖）**：Electron 主进程可通过内置 `await app.getGPUInfo('basic')` 读取 `gpuDevice` 列表，优先挑出 NVIDIA (`0x10de`) / AMD 独显 (`0x1002`) 或高配 Intel Arc 对应的适配器索引作为 `deviceId` 透传给 `voice-tts-worker.mjs`，其余三级降级全权交给 `@kbertvits/runtime`。
- **Windows 关键注意点**：KBot 同时使用 `onnxruntime-node` 与 `sherpa-onnx-node`。务必按既有约定，在创建合成器前先调用 `await ensureOnnxRuntimePreloaded()`，并将加载好的 `ort` 模块通过 `createSynthesizer({ ..., ort })` 注入，避免 Windows DLL 冲突。
- **单实例复用**：保持 1 个常驻 `synthesizer` 实例跨句复用（会话初始化 ~1–2s，后续每句直接推理），切模型或进程退出前务必 `await synth.close()` 释放全部 4 个 ORT Session 句柄（防止 Windows 退出挂起或文件锁 `EBUSY`）。
- **模型目录寻址**：对齐 `kvoice-hybrid-runtime.mjs` 约定：
  - 打包态：`join(process.resourcesPath, 'models', 'kbertvits-v3-4spk')`（或用户下载目录）
  - 开发态：`join(workbenchDir, 'models', 'kbertvits-v3-4spk')` / 环境变量 `KBOT_KBERTVITS_MODEL_DIR`

### 2.2 最小接入代码示例（含双显卡识别与首次推理老驱动兜底）

```js
// [主进程 Electron] 零额外依赖探测 Windows 双显卡独显索引（可选）
export async function pickPreferredWindowsDeviceId(app) {
  if (process.platform !== 'win32') return undefined;
  try {
    const info = await app.getGPUInfo('basic');
    const devices = Array.isArray(info?.gpuDevice) ? info.gpuDevice : [];
    // 优先匹配 NVIDIA (0x10de) / AMD (0x1002) 独立显卡，忽略微软基础渲染器 (0x1414)
    const idx = devices.findIndex((d) => d?.vendorId === 0x10de || d?.vendorId === 0x1002);
    return idx >= 0 ? idx : undefined;
  } catch {
    return undefined;
  }
}
```

```js
// [voice-tts-worker.mjs] 跨平台 auto 加速 + 极端老核显驱动运行时兜底
import { createSynthesizer, encodeWavPcm16 } from '@kbertvits/runtime';
import { ensureOnnxRuntimePreloaded } from './smart-turn-runtime.mjs';

const ort = await ensureOnnxRuntimePreloaded(); // 或直接 import('onnxruntime-node')
let synth = await createSynthesizer({
  modelDir,
  provider: 'auto',     // 推荐默认：Win(独显→核显→CPU) / Linux(CUDA→CPU) / macOS(CPU)
  deviceId,             // 可选：主进程传入的独显索引，未传走系统默认适配器
  // intraOpNumThreads 省略时自适应：DML/CUDA 自动 2 线程，CPU 自动 clamp(2, 6, floor(cores/2))
  ort,
});

// 后台预热（推荐）：在 DirectML 下会提前编译 320 帧（6.40s）主桶 GPU shader，
// 使首句真语音零冷编译直出；支持传 AbortSignal 随时取消
void synth.warmup({ voice: 'kbot_lin' }).catch(() => {});

// synth.listVoices() -> ['kbot_lin', 'kbot_mio', 'kbot_chen', 'kbot_su']
// synth.provider     -> 'dml' | 'cuda' | 'coreml' | 'cpu'
// synth.deviceId     -> 生效的 GPU 索引（CPU / CoreML 为 null）
// synth.melBuckets   -> DirectML 默认 [320, 512]，CPU/其他后端为 null

let firstInferVerified = false;

// 流式按句合成 + 支持用户随时打断（Barge-in）+ 首次推理老驱动自动降级 CPU 重试
export async function speakStream(text, { voice = 'kbot_lin', signal, onAudioChunk }) {
  const runOnce = async () => {
    for await (const chunk of synth.synthesizeStream(text, {
      voice,
      lengthScale: 1.0, // 语速：>1 变慢，<1 变快
      // 以下 3 项省略时自动读取 config.json 默认值（nSteps=10, cfgScale=0.7, temperature=0.667）
      // nSteps: 10,     // 纯 CPU 极端低配机可降到 8（提速 ~10%，音质几乎无损）
      // cfgScale: 0.7,
      // temperature: 0.667,
      signal, // AbortSignal：在句间与每一步 ODE 迭代前都会检查，瞬时中止
    })) {
      firstInferVerified = true;
      const wavBuffer = encodeWavPcm16(chunk.pcm, chunk.sampleRate);
      await onAudioChunk({
        wavBuffer,
        pcm: chunk.pcm,
        sampleRate: chunk.sampleRate,
        clause: chunk.clause,
        index: chunk.index,
        total: chunk.total,
        durationSec: chunk.durationSec,
        inferSec: chunk.inferSec,
      });
    }
  };

  try {
    await runOnce();
  } catch (err) {
    // 极端老核显驱动可能 Session 创建成功但首次 run 报错：立即重建为纯 CPU 重试，保证 100% 不哑火
    if (!firstInferVerified && synth.provider !== 'cpu' && !signal?.aborted) {
      await synth.close();
      synth = await createSynthesizer({ modelDir, provider: 'cpu', intraOpNumThreads: 4, ort });
      await runOnce();
      return;
    }
    throw err;
  }
}

// 退出/卸载时释放 ORT Session
export async function disposeTts() {
  await synth?.close();
}
```

### 2.3 KBot 依赖引入方式（任选其一）

- **方式 A（推荐，本地包依赖）**：在 KBot `package.json` 引入 `"@kbertvits/runtime": "file:../../KodaX-Voice/KBertViTs/runtime"`（或将 `KBertViTs/runtime/` 打成内部 `.tgz` vendor 到 KBot）。
- 宿主已具备 `onnxruntime-node` 与 `pinyin-pro`，仅需确保新增 `cmu-pronouncing-dictionary@3.0.0`（BSD-2-Clause，纯 JSON 英文词典）。

### 2.4 跨平台实测端侧性能参考（`v0.1.1`，5 句不同长度 `1.50 s – 6.14 s` 连续合成）

| 平台与硬件 | 加载耗时 | 后台 `warmup()` | 优化前（冷启动 / 换句长） | 优化后（每句稳定耗时） | 最佳 RTF（`6.14 s` 句） |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Windows · NVIDIA RTX 5080 (`DirectML dev 0`) | `1.81 s` | `1.42 s` | `2,588 ms` / `~690 ms` 抖动 | **`169–176 ms`**（320 帧桶零抖动） | **`0.029`**（最高 `35×`） |
| Windows · Intel 核显 (`DirectML dev 1`) | `2.50 s` | `7.60 s` | `15,633 ms` / `3.8–8.3 s` | **`1,477–1,535 ms`**（320 帧桶零抖动） | **`0.250`**（最高 `4.0×`） |
| Linux aarch64 (Colima Docker 6 vCPU, `auto → CPU 6T`) | `721 ms` | `~110 ms` | `2,966 ms`（4T） | **`2,227 ms`**（6.14 s 句） | **`0.363`**（`2.8×`） |
| macOS · Apple M2 Max (`auto → CPU 6T`) | `662 ms` | `114 ms` | `3,080 ms`（4T）/ `4,456 ms`（8T） | **`636–2,431 ms`**（1.50–6.14 s） | **`0.386`**（`2.6×`） |
| Windows · Core Ultra 7 270K (`CPU 6T`) | `1.38 s` | `109 ms` | `3,404 ms`（4T） | **`2,881 ms`**（6.14 s 句） | **`0.469`**（`2.1×`） |

> **首句延迟与内存提示**：Windows x64 峰值内存 RSS 为 CPU `757–760 MiB`、DirectML `808 MiB`。在 DirectML `320` 帧主桶下，无论 `1.5 s` 短句还是 `6.14 s` 长句均恒定耗时（RTX 5080 `~170 ms`、Intel 核显 `~1.5 s`）；在纯 CPU 下短句随字数线性缩短（如 Apple M2 Max `1.5 s` 首句仅 `~636 ms`），播放第一句同时后台合成第二句可实现无卡顿连续对话。

---

## 3. KBot 侧快速冒烟校验命令（不依赖 Python）

集成前可在任意终端直接跑通以下两条命令验证模型包与运行时健康：

```powershell
# 1. 合成 24 kHz WAV（推荐 --provider auto 自动硬件加速并回落 CPU；支持 --pause-scale 调整段/句停顿）
node C:\Works\GitProj\KodaX-Voice\KBertViTs\runtime\cli.mjs synth `
  --model-dir C:\Works\GitProj\KodaX-Voice\KBertViTs\exports\kbot_4spk_v3_1_onnx `
  --provider auto --voice kbot_lin `
  --text "你好，本地离线语音引擎已经就绪。API v3.1 准备完毕！" `
  --out kbot_smoke.wav --json

# 2. 基准测速（可测 --provider auto / dml / cuda / coreml / cpu）
node C:\Works\GitProj\KodaX-Voice\KBertViTs\runtime\cli.mjs bench `
  --model-dir C:\Works\GitProj\KodaX-Voice\KBertViTs\exports\kbot_4spk_v3_1_onnx `
  --provider cpu --threads 4 --runs 3 --warmup 1 --json
```

---

## 4. 闭源商业发行合规清单（KBot `THIRD_PARTY_NOTICES.txt`）

KBertViTs 引擎代码采用 **MPL-2.0**（文件级弱传染，**不传染 KBot 闭源业务代码**），声码器与编码器权重均为宽松商用许可，训练语料 100% 通过 `DATA_POLICY.md` 门禁（AISHELL-3 Apache-2.0 + LibriTTS-R CC-BY-4.0 + 开源无反蒸馏 Apache-2.0 教师合成）。

KBot 正式对外打包分发时，在发行版的 `NOTICE` / `THIRD_PARTY_NOTICES.txt` 中列入以下声明即可闭环：
1. **KBertViTs** — MPL-2.0，Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI（按 MPL-2.0 §3.2 附源码获取链接；KBot 自有版权双授权不受限制）。
2. **Fun-CosyVoice3 HiFTNet (`hift_vocoder.onnx`)** — Apache-2.0，Copyright (c) 2024 Alibaba Inc（[FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)）。
3. **ModernBERT-CJE-tiny (`modernbert.onnx`)** — MIT License（[KdaiP/ModernBERT-CJE-tiny](https://huggingface.co/KdaiP/ModernBERT-CJE-tiny)）。
4. **Matcha-TTS / BertVITS2pp / GPT-SoVITS** — MIT License（完整上游版权全文见 `KBertViTs/THIRD_PARTY_NOTICES.md`）。
5. **运行时 JS 依赖** — `onnxruntime-node`（MIT）、`pinyin-pro`（MIT）、`cmu-pronouncing-dictionary`（BSD-2-Clause）。
6. **切勿提交二进制模型权重进 KBot Git 仓库**（建议通过 KBot 模型分发渠道或安装包 `resources/models/` 随包分发，并校验上述 SHA-256）。
