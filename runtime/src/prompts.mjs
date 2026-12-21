// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Curated recording prompt presets for the ephemeral local voice recorder.
 *
 * - `clone`: 3 crisp ~5s sentences (~15s total) designed for zero-shot teacher augmentation.
 * - `quick`: 30 phonetically balanced ZH/EN/mix sentences for lightweight direct fine-tuning.
 * - `standard`: 60 phonetically balanced ZH/EN/mix sentences for studio fine-tuning.
 */

import { readFile } from "node:fs/promises";
import { extname } from "node:path";

/** @type {readonly string[]} */
export const CLONE_PROMPTS = Object.freeze([
  "你好，今天天气很不错，我打算先把手头的工作整理清楚，再泡一杯热茶慢慢看书。",
  "其实用本地离线语音助手最让人放心的，就是响应足够快，而且所有数据都留在自己电脑里。",
  "如果刚才那段录音听起来清晰自然，没有明显杂音，我们就可以直接开始生成专属音色了。",
]);

/** @type {readonly string[]} */
export const STUDIO_QUICK_PROMPTS = Object.freeze([
  ...CLONE_PROMPTS,
  "早上好，新的一天开始了，希望今天一切进展顺利。",
  "请帮我把下午三点的项目评审会议提前十分钟提醒一下。",
  "没问题，这件事交给我来处理，完成后第一时间告诉你。",
  "最近这段时间节奏有点紧，记得按时吃饭，注意劳逸结合。",
  "刚才的测试结果已经出来了，整体延迟比预期还要低不少。",
  "你觉得这个方案怎么样？如果有需要调整的地方随时跟我说。",
  "窗户外面下起了小雨，空气里带着一点泥土和青草的味道。",
  "今天下午我整理了三个核心模块，把历史遗留的问题一并修掉了。",
  "太棒了，所有单元测试一次性全部通过，没有任何报错和警告。",
  "稍微等我一下，我先查一下配置文件里的参数再回复你。",
  "从北京到上海坐高铁只要四个多小时，一路上非常平稳舒适。",
  "春天公园里的樱花开得很茂盛，周末带家人去散步一定很惬意。",
  "这道题的关键在于理清边界条件，想明白之后代码其实很简洁。",
  "晚上回去别忘了备份一下重要资料，防止硬盘临时出故障。",
  "有时候慢下来认真想一想，反而能避开很多不必要的弯路。",
  "这个接口已经升级到 API v3.0，旧版本的兼容逻辑也一并保留了。",
  "我已经把最新的 PR review 意见整理好了，重点关注内存释放部分。",
  "本地部署 ONNX 模型后，纯 CPU 推理也能稳定跑在实时速度以上。",
  "请你帮我把这份 Markdown 文档导出成 PDF，顺便检查一下排版。",
  "今天的 GPU 显存占用非常健康，完全没有出现抖动或卡顿。",
  "Good morning! Everything is set up and ready for today's session.",
  "Local offline speech synthesis keeps your private recordings strictly on your device.",
  "Please let me know if you want to adjust the pacing or try another take.",
  "The benchmark finished with zero errors and very low latency on desktop hardware.",
  "Let's review the release checklist carefully before publishing the next version.",
  "We just shipped the v0.3.0 voice cloning workflow with a clean zero-Python runtime.",
  "Thank you for recording these samples; your custom voice is almost ready to build.",
]);

/** @type {readonly string[]} */
export const STUDIO_STANDARD_PROMPTS = Object.freeze([
  ...STUDIO_QUICK_PROMPTS,
  "请问附近有没有安静一点的咖啡馆，我想找个地方写会儿代码。",
  "图书馆二楼靠窗的位置光线特别好，非常适合专心读完一本书。",
  "昨晚临睡前突然想到一个优化点，今天一早就赶紧验证了一下。",
  "做技术选型不能只看纸面参数，还是要在真实机器上跑一遍基准测试。",
  "夏天傍晚的微风吹在脸上很凉快，远处的晚霞把天空染成了橘红色。",
  "这条报错信息提示端口已经被占用，我们换一个空闲端口再重启试试。",
  "与其一口气堆叠太多复杂功能，不如先把最核心的体验打磨到极致。",
  "妈妈煮的番茄鸡蛋面虽然做法简单，但每次吃都觉得格外香甜。",
  "会议纪要已经同步到共享目录，大家有空的时候可以补充修改意见。",
  "冬天早晨出门记得多穿一件外套，今天的气温比昨天降了六七度。",
  "听一段清晰自然的语音播报，比盯着密密麻麻的屏幕轻松多了。",
  "我们在设计协议边界时非常谨慎，确保每一行依赖都经得起商用审计。",
  "别着急，慢慢念清楚每一个字，平时怎么说话现在就怎么说。",
  "如果某一句读岔气了或者外面突然有汽车经过，直接点重录就好。",
  "山顶的空气清冽透亮，站在这里几乎可以俯瞰整座城市的灯火。",
  "这一次的重构删掉了将近一半的冗余代码，整体结构清爽了很多。",
  "数字播报测试：二零二六年十二月二十一日，当前温度十二点五度。",
  "进度汇报：第一阶段已经完成百分之八十五，预计今晚十点前收尾。",
  "我们在 GitHub 上发布了开源版本，欢迎大家提交 Issue 和反馈建议。",
  "用 Node.js 直接加载 onnxruntime-node，就能实现零 Python 的桌面端推理。",
  "调试音频问题时，先看采样率是不是 24 kHz，再检查峰值有没有削波。",
  "这段代码使用了 TypeScript 严格模式，编译阶段就能拦住大部分低级错误。",
  "如果用户突然开口打断，AbortSignal 会在毫秒级立刻停止当前播报。",
  "DirectML 可以在 Windows 核显和独显上自动加速，无需用户手动安装 CUDA。",
  "Clear pronunciation and a calm, steady speaking pace produce the best voice clones.",
  "Make sure your microphone is about twenty centimeters away to avoid plosive pops.",
  "Consistent volume across takes helps the acoustic model converge much faster.",
  "A short fifteen-second clean recording is often better than ten minutes of noisy audio.",
  "Every step of the pipeline emits structured JSON so coding agents can automate it safely.",
  "Congratulations, you have completed the full sixty-sentence studio recording script.",
]);

export const SUPPORTED_MODES = Object.freeze(["clone", "studio"]);
export const SUPPORTED_PRESETS = Object.freeze(["clone", "quick", "standard"]);

/**
 * Load recording prompts from a custom file (`.txt` or `.jsonl`) or a built-in preset.
 *
 * @param {{ mode?: string, preset?: string, promptsFile?: string }} [options]
 * @returns {Promise<{ preset: string, prompts: string[] }>}
 */
export async function loadPrompts({ mode = "clone", preset, promptsFile } = {}) {
  if (promptsFile) {
    const raw = await readFile(promptsFile, "utf8");
    const ext = extname(promptsFile).toLowerCase();
    /** @type {string[]} */
    const lines = [];
    if (ext === ".jsonl") {
      for (const rawLine of raw.split(/\r?\n/)) {
        const s = rawLine.trim();
        if (!s) continue;
        const parsed = JSON.parse(s);
        const text = typeof parsed === "string" ? parsed : parsed?.text;
        if (typeof text === "string" && text.trim()) {
          lines.push(text.trim());
        }
      }
    } else {
      for (const rawLine of raw.split(/\r?\n/)) {
        const s = rawLine.trim();
        if (!s || s.startsWith("#")) continue;
        lines.push(s);
      }
    }
    if (lines.length === 0) {
      throw new Error(`Prompts file '${promptsFile}' contains no non-empty prompts`);
    }
    return { preset: "custom", prompts: lines };
  }

  const resolvedPreset = (preset || (mode === "studio" ? "quick" : "clone")).trim().toLowerCase();
  if (resolvedPreset === "clone") {
    return { preset: "clone", prompts: [...CLONE_PROMPTS] };
  }
  if (resolvedPreset === "quick") {
    return { preset: "quick", prompts: [...STUDIO_QUICK_PROMPTS] };
  }
  if (resolvedPreset === "standard") {
    return { preset: "standard", prompts: [...STUDIO_STANDARD_PROMPTS] };
  }
  throw new Error(
    `Unsupported --preset '${preset}'; expected one of ${SUPPORTED_PRESETS.join(", ")}`,
  );
}
