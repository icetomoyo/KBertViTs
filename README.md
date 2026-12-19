# KBertViTs

**Clean, commercial-safe, desktop-embeddable non-autoregressive TTS engine**
built by [KodaX-AI](https://github.com/icetomoyo/KBertViTs) for local desktop AI
assistants (including KBot) and standalone speech synthesis.

- **Code License**: [Mozilla Public License 2.0 (MPL-2.0)](LICENSE) (see [NOTICE](NOTICE) for copyright ownership, commercial dual-licensing, and weight/code license separation)
- **Compliance First**: Zero GPL/AGPL code, zero FFmpeg/PyAV/torchcodec/torchaudio runtime dependencies, strict training/distillation corpus governance ([DATA_POLICY.md](DATA_POLICY.md))
- **Agent-First, Zero WebUI**: Core library + structured CLI (`--json`) + Agent Skill (`skills/kbertvits/SKILL.md`), designed for direct embedding into Electron/Node desktop apps (such as KBot) with **zero Python / PyTorch dependency** at runtime

> Architecture & Feature tracking: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/FEATURE_LIST.md](docs/FEATURE_LIST.md)

---

## Core Design Goals

1. **Compact & Fast Desktop Runtime (`runtime/`)**
   - Target footprint: **~180–210 MB** (`ModernBERT-CJE-tiny` 74 MB + FP16 `tiny-24k` acoustic model), with `VITSConfig` parameterized for optional 44.1 kHz / large models.
   - Pure Node ESM + `onnxruntime-node` inference with a **single-source pure-JS ZH/EN G2P** (reused in batch during offline training preprocessing) and sentence-level streaming PCM/WAV output.
2. **Clean-Room Modular Architecture (`kbertvits/`)**
   - Decouples training/export (`PyTorch`, optional extras) from desktop inference (`runtime/`, Node ESM).
   - Clean-room training-only Monotonic Alignment Search (`kbertvits/align/`) with zero AGPL provenance; inference removes MAS completely.
3. **Agent-First Interface (`CLI + Skill`) & Auditable Data (`kbertvits/train/`, `kbertvits/distill/`)**
   - No standalone WebUI; thin CLI entrypoints + `skills/kbertvits/SKILL.md` for direct Agent use.
   - Manifest compliance checks + practical CER/speaker-similarity filtering for legally cleared real and open-teacher synthetic corpora.

---

## Repository Layout

```text
KBertViTs/
├── LICENSE                    # Official Mozilla Public License 2.0
├── NOTICE                     # Copyright ownership, commercial dual-licensing & weight separation
├── THIRD_PARTY_NOTICES.md     # Permissive upstream MIT attributions & dependency license ledger
├── CONTRIBUTING.md            # Contribution rules, MPL-2.0 file headers & CLA
├── DATA_POLICY.md             # Training & distillation corpus compliance allowlist/blocklist
├── AGENTS.md                  # Engineering guardrails & bootstrap roadmap for coding agents
├── docs/                      # Architecture design, FEATURE_LIST.md & per-version feature specs
├── skills/kbertvits/          # Agent-first SKILL.md for zero-setup operation
├── pyproject.toml             # Python package config (training / export extras separated)
├── kbertvits/                 # Python R&D engine (model, clean-room align, train, distill, export)
│   ├── model/                 # Acoustic model backbone (RoPE Transformer, AdaLN-Zero Flow, OobleckDecoder)
│   ├── align/                 # Clean-room MAS alignment (training-only)
│   ├── train/                 # Compliant manifest validation & single-GPU AMP training/fine-tuning
│   ├── distill/               # Practical open-teacher synthetic audio filtering scripts
│   └── export/                # ONNX export, deterministic parity verification & RTF benchmarks
├── runtime/                   # Zero-Python Node ESM runtime (single-source JS ZH/EN G2P + onnxruntime-node + thin CLI)
└── tests/                     # Unit, MAS optimality, ONNX parity, and inference-boundary tests
```

---

## License & Commercial Use

- Source code is licensed under **MPL-2.0** ([LICENSE](LICENSE)).
- Commercial products (such as closed-source desktop apps) may integrate and distribute `KBertViTs` without opening their own proprietary files, subject to MPL-2.0 file-level obligations, or via separate commercial licensing from KodaX-AI ([NOTICE](NOTICE)).
- Model weights and training datasets are licensed separately from source code. See [DATA_POLICY.md](DATA_POLICY.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
