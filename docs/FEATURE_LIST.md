# KBertViTs Feature List

> 全局唯一 Feature 登记表与顺序编号源（全仓递增，不再按版本重置为 `001`）。系统架构基线见 [ARCHITECTURE.md](ARCHITECTURE.md)，分版本设计块位于 `docs/features/`。

Last Updated: 2026-12-28 19:30

## Version Info

- **Current Release**: `v0.1.4`
- **Next Release**: `unplanned`
- **Planned Versions**: _(none)_

## Version Summary

| Version | Status | Features | Progress | Design Doc |
| :--- | :--- | :---: | :---: | :--- |
| `v0.1.0` | Released | 3 | 3 / 3 | [v0.1.0.md](features/v0.1.0.md) |
| `v0.2.0` | Released | 1 | 1 / 1 | [v0.2.0.md](features/v0.2.0.md) |
| `v0.1.2` | Released | 1 | 1 / 1 | [v0.1.2.md](features/v0.1.2.md) |
| `v0.1.3` | Released | 1 | 1 / 1 | [v0.1.3.md](features/v0.1.3.md) |
| `v0.1.4` | Released | 1 | 1 / 1 | [v0.1.4.md](features/v0.1.4.md) |

## Feature Index

| ID | Title | Category | Priority | Version | Status | Design |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `001` | 干净声学主干与 Clean-Room MAS | New | Critical | `v0.1.0` | Completed | [v0.1.0#001](features/v0.1.0.md#feature_001-干净声学主干与-clean-room-mas) |
| `002` | ONNX 导出、数值校验与桌面 RTF 实测 | New | Critical | `v0.1.0` | Completed | [v0.1.0#002](features/v0.1.0.md#feature_002-onnx-导出数值校验与桌面-rtf-实测) |
| `003` | 单源 JS 中英 G2P、零 Python Node 运行时与薄 CLI/Skill | New | Critical | `v0.1.0` | Completed | [v0.1.0#003](features/v0.1.0.md#feature_003-单源-js-中英-g2p零-python-node-运行时与薄-cliskill) |
| `004` | 合规单卡训练、微调与合成语料过滤 | New | High | `v0.2.0` | Completed | [v0.2.0#004](features/v0.2.0.md#feature_004-合规单卡训练微调与合成语料过滤) |
| `005` | 弹出式 15 秒录音小窗与开源教师一键声音克隆闭环 | New | High | `v0.1.2` | Completed | [v0.1.2#005](features/v0.1.2.md#feature_005-弹出式-15-秒录音小窗与开源教师一键声音克隆闭环) |
| `006` | v3.1 自然韵律与句间停顿全量升级（Transformer 韵律 DP + 标点 BERT + 多句训练 + 智能语段流式） | Enhancement | High | `v0.1.3` | Completed | [v0.1.3#006](features/v0.1.3.md#feature_006-v31-自然韵律与句间停顿全量升级) |
| `007` | 中英混读 TN/G2P 系统性升级（语境单字母消歧 + 三层缩略词 + 技术符号/数字规范化 + `lexicon` 钩子） | Enhancement | High | `v0.1.4` | Completed | [v0.1.4#007](features/v0.1.4.md#feature_007-中英混读-tng2p-系统性升级) |

## Feature Details

### FEATURE_001: 干净声学主干与 Clean-Room MAS
- **Status**: Completed (Released: `v0.1.0`, Completed: 2026-12-19)
- **Category**: New | **Priority**: Critical | **Planned**: `v0.1.0`
- **Description**: 构建零 GPL/AGPL、零 `torchaudio`/`av`/`torchcodec` 的 VITS2+ModernBERT 声学主干（聚焦 `tiny-24k` 主配置，参数化保留 44.1k/large 扩展口）、纯 PyTorch Slaney 频谱提取，以及从零洁净重写的训练用 Clean-Room MAS（穷举最优性单测验证）。
- **Design**: [docs/features/v0.1.0.md](features/v0.1.0.md#feature_001-干净声学主干与-clean-room-mas)

### FEATURE_002: ONNX 导出、数值校验与桌面 RTF 实测
- **Status**: Completed (Released: `v0.1.0`, Completed: 2026-12-19)
- **Category**: New | **Priority**: Critical | **Planned**: `v0.1.0`
- **Description**: 实现 `weight_norm` 预融合、`vits_infer.onnx` 与 `modernbert.onnx` 动态轴导出、PyTorch vs ONNX Runtime 确定性数值对齐检查，以及本机纯 CPU / DirectML 真实 RTF 与峰值内存实测，第一时间验证桌面端可行性。
- **Design**: [docs/features/v0.1.0.md](features/v0.1.0.md#feature_002-onnx-导出数值校验与桌面-rtf-实测)

### FEATURE_003: 单源 JS 中英 G2P、零 Python Node 运行时与薄 CLI/Skill
- **Status**: Completed (Released: `v0.1.0`, Completed: 2026-12-19)
- **Category**: New | **Priority**: Critical | **Planned**: `v0.1.0`
- **Description**: 在 `runtime/` 实现唯一纯 JS 中英 G2P（复用 KBot 同款 `pinyin-pro` + 精简 CMUdict）、零 Python `onnxruntime-node` 流式分句 WAV 推理引擎（直接嵌入 KBot），并附带极薄 `synth`/`bench` CLI 与 `skills/kbertvits/SKILL.md`。
- **Design**: [docs/features/v0.1.0.md](features/v0.1.0.md#feature_003-单源-js-中英-g2p零-python-node-运行时与薄-cliskill)

### FEATURE_004: 合规单卡训练、微调与合成语料过滤
- **Status**: Completed (Released: `v0.2.0`, Completed: 2026-12-19)
- **Category**: New | **Priority**: High | **Planned**: `v0.2.0`
- **Description**: 实现遵循 `DATA_POLICY.md` 的 `manifest.jsonl` 校验、零 FFmpeg 音频预处理（批调 `runtime` G2P 保证训练推理 100% 同源）、单卡 AMP 预训练与音色微调脚本，以及针对开源合成音频的 CER/音质/声纹过滤脚本。
- **Design**: [docs/features/v0.2.0.md](features/v0.2.0.md#feature_004-合规单卡训练微调与合成语料过滤)

### FEATURE_005: 弹出式 15 秒录音小窗与开源教师一键声音克隆闭环
- **Status**: Completed (Released: `v0.1.2`, Completed: 2026-12-21)
- **Category**: New | **Priority**: High | **Planned**: `v0.1.2`
- **Description**: 新增按需弹出的纯 Node + Web Audio 本地录音小窗（`node runtime/cli.mjs record`，默认 15 秒快速克隆模式并支持多句直录与导入已有 WAV），打通独立隔离环境（`.venv-teacher`）的开源 `Qwen3-TTS` 代录扩增、零 FFmpeg `Whisper` CER 质检过滤与单卡 v3 微调导出 `int8-hybrid` ONNX 一键克隆闭环。
- **Design**: [docs/features/v0.1.2.md](features/v0.1.2.md#feature_005-弹出式-15-秒录音小窗与开源教师一键声音克隆闭环)

### FEATURE_006: v3.1 自然韵律与句间停顿全量升级
- **Status**: Completed (Released: `v0.1.3`, Completed: 2026-12-27)
- **Category**: Enhancement | **Priority**: High | **Planned**: `v0.1.3`
- **Description**: 升级 `v3.1` 韵律引擎（2 层 RoPE Transformer + 异方差波动时长预测器、标点 ModernBERT 上下文特征、`SP` 顿号与 `;` 冒号停顿分级、5× 标点 Smooth-L1 损失、35% 多句拼接增强 + 4 音色原生多句语料补录），同步升级 Node 运行时自然语段合并与单换行/空行分段停顿，并保持 `cfm_encoder` FP16 实现零帧时长漂移（`Mel-L1 Δ = 0.0155`）。
- **Design**: [docs/features/v0.1.3.md](features/v0.1.3.md#feature_006-v31-自然韵律与句间停顿全量升级)

### FEATURE_007: 中英混读 TN/G2P 系统性升级
- **Status**: Completed (Released: `v0.1.4`, Completed: 2026-12-28)
- **Category**: Enhancement | **Priority**: High | **Planned**: `v0.1.4`
- **Description**: 在零模型重训、零权重变更前提下，对纯 JS 单源前端 `runtime/src/g2p.mjs` 进行系统性中英混读升级：语境感知 `A`/`a` 字母 vs 英文冠词消歧、三层缩略词/品牌词规则（含未命中 CMUdict 全大写通用拼读、复数缩写、中英文语境隔离）、修复 `1080P` 数字回溯 Bug 与 `Wi-Fi`/`C++`/`C#`/`A+`/`B-`/`302室` 规范化，并开放 `lexicon` 自定义词典覆盖钩子。
- **Design**: [docs/features/v0.1.4.md](features/v0.1.4.md#feature_007-中英混读-tng2p-系统性升级)

## Summary

- **Total**: 7 | **In Progress**: 0 | **Planned**: 0 | **Completed**: 7
- **By Priority**: Critical: 3, High: 4, Medium: 0, Low: 0
- **Current Release (`v0.1.4`)**: 7 / 7 planned features completed
