# KBertViTs 系统架构设计（精简基线）

> 更新时间：2026-12-19  
> 许可边界：源码 [MPL-2.0](../LICENSE)（商业双授权与权重分离见 [NOTICE](../NOTICE)）；依赖与语料受 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) 和 [DATA_POLICY.md](../DATA_POLICY.md) 约束。

---

## 1. 目标与边界

**KBertViTs** 是面向 **KBot 桌面端内嵌** 与 **Agent 自主调用** 的洁净室、可商用、非自回归中英双语 TTS 引擎。

- **交付形态**：**核心库 + 极薄 CLI + `skills/kbertvits/SKILL.md`**。不做 WebUI，暂不做 MCP。
- **双栈分工**：
  - `kbertvits/`（Python）：模型定义、Clean-Room MAS（仅训练）、ONNX 导出、合规训练/微调与合成语料过滤。
  - `runtime/`（Node ESM，`>=22.13`）：**零 Python、零 PyTorch、零 FFmpeg** 推理库，直接复用 KBot 已内置的 `onnxruntime-node` 与 `pinyin-pro`，供 KBot `voice-inference-worker.mjs` 进程内直接 `import`。
- **单源中英 G2P**：中英文本转音素（G2P）只在 `runtime/` 用纯 JS 写**唯一一份**；Python 仅在离线预处理数据集时批调一次 `node` 缓存音素与 `word2ph`，彻底消除 Python/JS 双份 G2P 行为分叉。
- **合规硬红线**：零 GPL/AGPL 代码（严禁拷入 `BertVITS2pp/models/modules/monotonic_align/core.py`）、零 `av`/`torchcodec`/`torchaudio`/GPL FFmpeg、零未经授权音频或权重入仓。

---

## 2. 总体数据流

```mermaid
flowchart LR
    subgraph Dev["Python 研发/导出栈（kbertvits/）"]
        Data["合规语料\n(manifest.jsonl)"] --> Prep["离线预处理\n(批调 runtime G2P + 纯 PyTorch STFT)"]
        Prep --> Train["单卡 AMP 训练/微调\n(含 Clean-Room MAS)"]
        Train --> Export["ONNX 导出\n(weight_norm 融合 + 数值对齐)"]
    end

    subgraph Dir["模型目录（极简文件集）"]
        Files["config.json\nmodernbert.onnx + tokenizer.json\nvits_infer.onnx\nspeakers.json"]
    end

    subgraph RT["Node 零 Python 运行时（runtime/）"]
        G2P["唯一纯 JS 中英 G2P\n(pinyin-pro + 精简 CMUdict)"] --> ORT["onnxruntime-node\n(CPU / DirectML)"] --> WAV["流式分句 PCM / WAV"]
    end

    Export --> Files --> ORT
    RT -->|"直接 ESM import"| KBot["KBot voice-inference-worker.mjs"]
    RT -->|"极薄 CLI + SKILL.md"| Agent["Agent"]
```

---

## 3. 核心技术选型

### 3.1 声学主干（聚焦 `tiny-24k`，配置保持参数化）

参考 MIT 协议的 `BertVITS2pp`（VITS2 + ModernBERT + OobleckDecoder）重构，`VITSConfig` 参数化保留 44.1 kHz / large 扩展能力，但现阶段**只聚焦打穿 `tiny-24k` 一套主配置**：

| 配置项 | `tiny-24k` 主目标 | 说明 |
| :--- | :---: | :--- |
| 文本语义编码器 | `ModernBERT-CJE-tiny` (MIT, 74 MB) | `bert_channels = 256` |
| 采样率 / STFT | `24000 Hz` / `n_fft=1024` / `hop=256` | `posterior.in_channels = 513`，与 24 kHz 开源合成教师天然对齐 |
| 声码器上采样 | `OobleckDecoder` `strides=[2, 4, 4, 8]`（4 级，乘积 `256`） | 相比 44.1k 5 级显著降低纯 CPU 解码开销与体积 |
| 频谱提取 | 纯 PyTorch `torch.stft` + Slaney Mel 矩阵 | 彻底移除 `torchaudio` |
| 训练对齐 | `kbertvits/align/` Clean-Room MAS | 按标准 DP 方程从零重写（纯 NumPy + 可选 Numba），推理模块树零导入 |
| 目标体量与速度 | FP16 总权重 **~180–210 MB**，纯 CPU **RTF < 0.3** | 必须在 `FEATURE_002` 第一时间实测验证 |

### 3.2 ONNX 导出与推理目录

- 导出前深拷贝模型并融合移除所有 `weight_norm` 参数化；目标 Opset 18，动态 batch 与音素长度。
- 确定性验证模式（`noise_scale=0, noise_scale_w=0, sdp_ratio=0`）对比 PyTorch vs ONNX Runtime（`max_abs_diff < 1e-4`）。
- 不造自定义 SHA256 打包协议（KBot 已有 `voice-models.mjs`）；模型目录仅放 `config.json`、`modernbert.onnx`、`tokenizer.json`、`vits_infer.onnx`、`speakers.json`（每音色 512 维 float32 向量）。

### 3.3 零 Python Node 运行时与薄交互层

- `runtime/`（纯 ESM，依赖 `onnxruntime-node`、`pinyin-pro` 及精简 BSD-2-Clause CMUdict JSON）：
  - `createSynthesizer({ modelDir, provider: 'cpu' | 'dml' })`
  - `synthesize(text, opts)` 与 `synthesizeStream(text, opts)`（按子句流式输出 `Float32Array` PCM，支持 `AbortSignal` 打断）
  - `encodeWavPcm16(pcm, sampleRate)`（44 字节纯 JS WAV 头）
- 交互层保持极薄：
  - `runtime/cli.mjs`：`synth` / `bench`
  - `python -m kbertvits.export`：导出与校验
  - `skills/kbertvits/SKILL.md`：记录命令与合规红线，供 Agent 直接调用

### 3.4 合规单卡训练与合成语料过滤（v0.2.0）

- **合规 Manifest**：`manifest.jsonl` 每行强制包含 `audio_path`, `text`, `speaker_id`, `source_id`, `license`, `provenance`，校验脚本直接拦截 NC/SA、游戏解包或商业云 TTS 来源。
- **单卡 AMP 优先**：面向本机 RTX 5080（16 GB）实现简洁的单卡训练与固定音色微调（零 FFmpeg，使用 `wave`/`soundfile`/`scipy`），暂不引入 DDP 多机复杂度。
- **务实蒸馏过滤**：不造抽象插件框架；针对选定的 Apache-2.0/MIT 开源教师模型输出的音频，直接做 ASR CER 过滤 + 简单音质/声纹相似度阈值筛选后写入 `manifest.jsonl`。

---

## 4. 风险前置的 4-Feature 路线

完整追踪见 [FEATURE_LIST.md](FEATURE_LIST.md)：

1. **`FEATURE_001`（`v0.1.0`）**：干净声学主干与 Clean-Room MAS
2. **`FEATURE_002`（`v0.1.0`）**：ONNX 导出、数值校验与桌面 RTF 实测（**先验生死指标**）
3. **`FEATURE_003`（`v0.1.0`）**：单源 JS 中英 G2P、零 Python Node 运行时与薄 CLI/Skill
4. **`FEATURE_004`（`v0.2.0`）**：合规单卡训练、微调与合成语料过滤
