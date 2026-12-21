# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Balanced ZH / EN / ZH-EN prompt corpus for open-teacher voice cloning augmentation."""

from __future__ import annotations

import json
from pathlib import Path

from kbertvits.train.voice_prep import detect_utterance_language

# 150 balanced sentences: ~90 Mandarin (zh), ~30 English (en), ~30 code-switched (mix).
# Designed to cover Mandarin tones, sandhi, natural conversational cadence, numbers,
# desktop assistant phrasing, English phonemes, and ZH-EN technical transitions.
BILINGUAL_CLONE_PROMPTS: tuple[str, ...] = (
    # --- Mandarin daily & assistant (90) ---
    "早上好，今天精神不错吧？我已经把待办事项按优先级排好了。",
    "你好，我是你的本地离线语音助手，所有计算都在本机完成，隐私更安心。",
    "下午好，刚刚休息了一会儿吗？接下来我们继续推进手头的任务。",
    "晚上好，辛苦了一整天，记得早点收尾休息，明天再接着干。",
    "没问题，这件事交给我来处理，完成后第一时间告诉你。",
    "好的，已经帮你记下来了，到时候我会提前十分钟提醒你。",
    "收到，我马上开始排查这个问题，大概需要两三分钟。",
    "太棒了！刚才那一步顺利跑通了，整体效果比预想的还要稳。",
    "稍微等我一下，我先查一下配置文件里的参数再回复你。",
    "你觉得这个方案怎么样？如果有需要调整的地方随时跟我说。",
    "今天天气真不错，阳光暖洋洋的，下午抽空出去走走吧。",
    "窗外下起了毛毛细雨，空气里带着一点泥土和青草的味道。",
    "从北京到上海坐高铁只要四个多小时，一路上非常平稳舒适。",
    "春天公园里的樱花开得很茂盛，周末带家人去散步一定很惬意。",
    "夏天傍晚的微风吹在脸上很凉快，远处的晚霞把天空染成了橘红色。",
    "秋天银杏叶铺满了林荫道，踩上去发出清脆的沙沙声。",
    "冬天早晨出门记得多穿一件外套，今天的气温比昨天降了六七度。",
    "这道题的关键在于理清边界条件，想明白之后代码其实很简洁。",
    "晚上回去别忘了备份一下重要资料，防止硬盘临时出故障。",
    "有时候慢下来认真想一想，反而能避开很多不必要的弯路。",
    "请问附近有没有安静一点的咖啡馆，我想找个地方写会儿代码。",
    "图书馆二楼靠窗的位置光线特别好，非常适合专心读完一本书。",
    "昨晚临睡前突然想到一个优化点，今天一早就赶紧验证了一下。",
    "做技术选型不能只看纸面参数，还是要在真实机器上跑一遍基准测试。",
    "这条报错信息提示端口已经被占用，我们换一个空闲端口再重启试试。",
    "与其一口气堆叠太多复杂功能，不如先把最核心的体验打磨到极致。",
    "番茄鸡蛋面虽然做法简单，但每次热腾腾地端上来都觉得格外香甜。",
    "会议纪要已经同步到共享目录，大家有空的时候可以补充修改意见。",
    "听一段清晰自然的语音播报，比盯着密密麻麻的屏幕轻松多了。",
    "我们在设计协议边界时非常谨慎，确保每一行依赖都经得起商用审计。",
    "别着急，慢慢把想法理顺，我们一步一步拆解就不会乱。",
    "如果某一句读岔气了或者外面突然有汽车经过，直接重来就好。",
    "山顶的空气清冽透亮，站在这里几乎可以俯瞰整座城市的灯火。",
    "这一次的重构删掉了将近一半的冗余代码，整体结构清爽了很多。",
    "数字播报测试：二零二六年十二月二十一日，当前温度十二点五度。",
    "进度汇报：第一阶段已经完成百分之八十五，预计今晚十点前收尾。",
    "刚刚收到两条新消息，一条是项目群的通知，另一条是快递已签收。",
    "放心吧，离线模式下不需要联网，断网也能照常工作。",
    "你能再把刚才那个细节说一遍吗？我想确认自己没有理解偏差。",
    "真的吗？这个结果听起来太令人惊喜了，快给我看看详细数据。",
    "先别急着下结论，我们把日志从头到尾拉出来对比一下。",
    "我已经把重复出现的报错归类整理好了，主要集中在网络超时这一块。",
    "今天下午三点半有一场需求对齐会，记得提前五分钟进会议室。",
    "这杯手冲咖啡的口感很干净，尾韵带有一点点柑橘的清香。",
    "周末打算去海边吹吹风，顺便拍几张日落的照片留作纪念。",
    "老街巷口那家点心铺每天早晨七点开门，刚出炉的烧饼特别酥脆。",
    "阅读长篇技术文档时，先看目录和架构图能省去大量时间。",
    "好的工具应该像空气一样自然存在，用的时候顺手，不用的时候不打扰。",
    "如果你觉得语速偏快或者偏慢，随时告诉我，我可以立刻帮你微调。",
    "刚才那段测试音频我仔细听了两遍，吐字很清晰，停顿也很舒服。",
    "请把这份季度总结的重点提炼成三条结论，方便大家快速浏览。",
    "这个功能上线之后用户反馈很好，尤其是启动速度提升非常明显。",
    "要注意保护好嗓子，连续讲太多话记得多喝温水润一润。",
    "夜深了，城市的喧嚣慢慢退去，正是静下心来思考的好时光。",
    "每一次小小的改进积累起来，过几个月回头看都会是巨大的跨越。",
    "咱们先把最小可行版本跑通，再去打磨边角体验，这样节奏最稳。",
    "火车缓缓驶出站台，窗外的风景一帧一帧向后掠过。",
    "小朋友在草坪上追着风筝跑，笑声清脆得传出老远。",
    "这次旅行没有赶太多景点，每天睡到自然醒，反倒玩得最尽兴。",
    "如果你遇到拿不准的决定，不妨把利弊写在纸上，答案往往一目了然。",
    "已经帮你把临时文件全部清理干净，硬盘腾出了将近十个吉字节的空间。",
    "这个开关默认关闭，只有当你主动开启时才会记录调试日志。",
    "明早九点前需要把最终版本打包发出去，今晚我们争取提前测完。",
    "听起来很有道理，不过我们还得考虑低配电脑上的内存占用情况。",
    "哪怕只有短短十五秒干净的录音，也能作为高质量声音定制的起点。",
    "厨房里飘来阵阵炖汤的香味，让人瞬间忘掉了一整天的疲惫。",
    "这本关于声学信号的书讲得深入浅出，连公式推导都很容易读懂。",
    "请帮我设定一个二十五分钟的专注倒计时，结束后轻声提醒我休息。",
    "别忘了检查一下电池电量，出门开会之前最好把电脑充满电。",
    "刚刚的改动已经全部通过了自动化检查，可以放心合并到主分支。",
    "我觉得界面越克制越耐看，把最重要的按钮放在一眼就能找到的地方。",
    "远处的湖面泛着细碎的波光，几只水鸟贴着水面轻轻滑过。",
    "如果环境噪音实在太大，稍微拉上窗帘、远离风扇效果就会好很多。",
    "沟通中最宝贵的不是说得有多快，而是把真正关键的信息说清楚。",
    "今天一共完成了四项核心任务，剩下的两项留到明天上午处理。",
    "谢谢你的耐心配合，接下来的步骤就全部交给我自动完成吧。",
    "我刚刚核对了一遍清单，所有文件齐全，校验码也完全一致。",
    "遇到棘手的故障别慌，先复现、再缩小范围，真相很快就会浮出水面。",
    "春风拂过柳梢，河岸两边渐渐染上了一层嫩绿的新芽。",
    "为了保证输出音质干净通透，我们刻意保留了高频部分的浮点精度。",
    "这个版本修复了窗口关闭后偶发残留句柄的问题，退出更加干脆利落。",
    "你好呀，好久不见，最近工作和生活都还顺心吗？",
    "哇，这套方案既省时间又能兼顾音质，听起来确实很靠谱。",
    "抱歉让你久等了，刚才数据量稍微大了一点，现在已经全部算完。",
    "请确认一下收件人地址和附件名称，没问题的话我就直接发送了。",
    "清晨的第一缕阳光照进书房，桌上还留着昨晚没看完的笔记本。",
    "学会对不必要的需求说不，往往是做出好产品的第一步。",
    "今天是星期一，祝你新的一周灵感满满，事事顺遂。",
    "如果还有任何疑问，随时叫我一声，我一直都在本地候命。",
    "好了，全部中文测试句到这里告一段落，接下来我们看看英文和混读。",
    # --- English natural & desktop assistant (30) ---
    "Good morning! Everything is ready and your workspace looks clean today.",
    "Local offline speech synthesis keeps your voice recordings strictly on your device.",
    "Please let me know if you would like to slow down or adjust the tone.",
    "The benchmark finished with zero errors and very low latency on desktop hardware.",
    "Let's review the release checklist carefully before publishing the next build.",
    "A short fifteen-second clean clip is often better than ten minutes of noisy audio.",
    "Your custom voice bundle is compact, fast, and runs without Python at inference time.",
    "I have summarized the meeting notes into three clear action items for you.",
    "Wait a second while I verify the configuration parameters and file checksums.",
    "That sounds like a solid plan. Let's ship the clean baseline first and iterate.",
    "Clear pronunciation and a calm, steady speaking pace yield the best results.",
    "All unit tests passed on the first run with zero warnings or leaked handles.",
    "Would you like me to schedule a short break reminder twenty minutes from now?",
    "The rain outside is gentle tonight, making it a peaceful evening to read.",
    "Thank you for recording the reference sample; the automated pipeline will take over now.",
    "Remember to keep the microphone about twenty centimeters away to avoid popping sounds.",
    "Consistent volume across takes helps the acoustic model converge much faster.",
    "We keep heavy teacher dependencies isolated so the main runtime stays lightweight.",
    "If you interrupt mid-sentence, playback stops within milliseconds via AbortSignal.",
    "Hardware acceleration automatically falls back to CPU whenever no GPU is available.",
    "Every command emits structured JSON so coding agents can orchestrate it reliably.",
    "Let's double-check the license boundaries before adding any external dependency.",
    "Coffee smells great this morning, and the sunlight on the desk feels warm.",
    "Once training completes, the quantized ONNX bundle is verified against PyTorch.",
    "Feel free to test a few bilingual sentences and tell me how natural it sounds.",
    "Simple, transparent tools usually outlast overly complicated frameworks.",
    "Step two is complete; moving straight into feature caching and fine-tuning.",
    "Notice how clean the transitions sound without metallic vocoder artifacts.",
    "Have a wonderful evening, and remember to get some rest after wrapping up.",
    "Welcome back! Just say the word whenever you are ready to get started.",
    # --- ZH-EN bilingual code-switching (30) ---
    "这个接口已经升级到 API v3.0，旧版本的兼容逻辑也一并保留了。",
    "我已经把最新的 PR review 意见整理好了，重点关注内存释放部分。",
    "本地部署 ONNX 模型后，纯 CPU 推理也能稳定跑在实时速度以上。",
    "请你帮我把这份 Markdown 文档导出成 PDF，顺便检查一下排版。",
    "今天的 GPU 显存占用非常健康，完全没有出现抖动或卡顿。",
    "我们在 GitHub 上发布了开源版本，欢迎大家提交 Issue 和反馈建议。",
    "用 Node.js 直接加载 onnxruntime-node，就能实现零 Python 的桌面端推理。",
    "调试音频问题时，先看采样率是不是 24 kHz，再检查峰值有没有削波。",
    "这段代码使用了 TypeScript 严格模式，编译阶段就能拦住大部分低级错误。",
    "如果用户突然开口打断，AbortSignal 会在毫秒级立刻停止当前播报。",
    "DirectML 可以在 Windows 核显和独显上自动加速，无需用户手动安装 CUDA。",
    "我们把 qwen-tts 隔离在独立的 venv 环境里，彻底避免污染主仓库依赖。",
    "跑完 preprocess 和 train-cfm 之后，脚本会自动导出 int8-hybrid 离线权重包。",
    "这套方案遵循 MPL-2.0 开源协议，同时完全符合 DATA_POLICY 的商用合规要求。",
    "刚才用 Whisper 做了一轮 ASR 回译质检，所有保留句子的 CER 都低于阈值。",
    "你可以直接把模型目录放进 Electron 客户端的 worker 进程里按需加载。",
    "这次更新新增了 record 子命令，用浏览器原生 Web Audio API 直录 WAV。",
    "我们刻意把 Mel 频谱帧率定在 50 Hz，和开源的 HiFTNet 声码器无缝对接。",
    "通过 Best-of-K 抽卡过滤机制，只留下发音最准、声纹最像的干净样本。",
    "如果你手头已经有现成的 WAV 干声，直接拖进小窗口就能自动重采样导入。",
    "整个 CLI 输出标准的 JSON 格式，Claude Code 和 Cursor 加载 Skill 后就能直接调用。",
    "在双显卡笔记本上，传入 device-id 就能优先把推理路由到独立显卡。",
    "我们移除了 FFmpeg 和 torchaudio 耦合，所有音频读写都用纯 NumPy 和 soundfile 完成。",
    "经过十步 OT-CFM 采样，语音自然度和高频细节都比旧版 GAN 稳了很多。",
    "测试脚本跑完后会在 finally 回调里先释放 Session，避免 Windows 下文件被锁死。",
    "这个 checkpoint 已经剥离了优化器状态，体积压缩到只有 132 MiB 左右。",
    "我们给每个句子都做了首尾静音修剪，同时保留约 60 ms 的自然换气口。",
    "请先执行 git status 检查工作区，确认没有把临时的 wav 或 pt 文件误提交。",
    "打开终端运行 bench 命令，五秒钟就能看到本机真实的 RTF 和峰值内存。",
    "现在一切准备就绪，马上开始合成你的第一句专属 AI 语音吧！",
)


def load_augmentation_prompts(
    prompts_file: str | Path | None = None,
    *,
    count: int = 120,
) -> list[dict[str, str]]:
    """Return balanced ``[{"text": ..., "language": "zh"|"en"|"mix"}]`` items for teacher synthesis."""
    if count <= 0:
        raise ValueError(f"count must be > 0, got {count}")

    raw_texts: list[str] = []
    if prompts_file is not None:
        path = Path(prompts_file)
        if not path.is_file():
            raise FileNotFoundError(f"Prompts file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8-sig") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    row = json.loads(s)
                    text = row if isinstance(row, str) else str(row.get("text") or "")
                    text = text.strip()
                    if text:
                        raw_texts.append(text)
        else:
            with path.open("r", encoding="utf-8-sig") as fh:
                for line in fh:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    raw_texts.append(s)
        if not raw_texts:
            raise ValueError(f"Prompts file '{path}' contains no non-empty prompts")
        selected = raw_texts[:count]
    else:
        # Interleave zh / en / mix proportionally so any count <= 150 stays bilingual-balanced.
        zh_items = [t for t in BILINGUAL_CLONE_PROMPTS if detect_utterance_language(t) == "zh"]
        en_items = [t for t in BILINGUAL_CLONE_PROMPTS if detect_utterance_language(t) == "en"]
        mix_items = [t for t in BILINGUAL_CLONE_PROMPTS if detect_utterance_language(t) == "mix"]

        selected = []
        zi = ei = mi = 0
        while len(selected) < min(count, len(BILINGUAL_CLONE_PROMPTS)):
            for _ in range(3):
                if zi < len(zh_items) and len(selected) < count:
                    selected.append(zh_items[zi])
                    zi += 1
            if ei < len(en_items) and len(selected) < count:
                selected.append(en_items[ei])
                ei += 1
            if mi < len(mix_items) and len(selected) < count:
                selected.append(mix_items[mi])
                mi += 1
            if zi >= len(zh_items) and ei >= len(en_items) and mi >= len(mix_items):
                break

    return [{"text": text, "language": detect_utterance_language(text)} for text in selected]
