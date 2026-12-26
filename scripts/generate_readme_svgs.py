# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generate dual-theme (Light swiss-mono / Dark warm-charcoal) bilingual SVGs for README & Model Cards."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"

FONT_SANS = "'Inter', 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
FONT_DISP = "'Inter', 'Helvetica Neue', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', 'SFMono-Regular', Consolas, monospace"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#FFFFFF",
        "panel": "#FAFAFA",
        "well": "#F4F4F5",
        "grid": "rgba(0, 0, 0, 0.07)",
        "stroke": "rgba(0, 0, 0, 0.24)",
        "stroke_strong": "rgba(0, 0, 0, 0.38)",
        "track": "#E4E4E7",
        "ink1": "#171717",
        "ink2": "#383838",
        "ink3": "#525252",
        "ink4": "#5E5E5E",
        "primary": "#171717",
        "on_primary": "#FFFFFF",
        "accent": "#0062CC",
        "accent_soft": "rgba(0, 98, 204, 0.09)",
        "on_accent": "#FFFFFF",
        "success": "#166534",
        "success_soft": "rgba(22, 101, 52, 0.09)",
        "danger": "#B91C1C",
        "danger_soft": "rgba(185, 28, 28, 0.08)",
        "muted_bar": "#6B7280",
    },
    "dark": {
        # Vismith calibrated warm-charcoal (暖炭母带暗室) with APCA-verified bright parchment inks
        "bg": "#161412",
        "panel": "#1F1C19",
        "well": "#292521",
        "grid": "rgba(245, 243, 239, 0.08)",
        "stroke": "rgba(245, 243, 239, 0.24)",
        "stroke_strong": "rgba(245, 243, 239, 0.38)",
        "track": "#322D28",
        "ink1": "#F5F3EF",
        "ink2": "#E4DFD6",
        "ink3": "#CBC4B8",
        "ink4": "#C0B9AC",
        "primary": "#F5F3EF",
        "on_primary": "#12110F",
        "accent": "#E8AA68",
        "accent_soft": "rgba(232, 170, 104, 0.16)",
        "on_accent": "#12110F",
        "success": "#5CE68E",
        "success_soft": "rgba(92, 230, 142, 0.14)",
        "danger": "#FCA5A5",
        "danger_soft": "rgba(248, 113, 113, 0.15)",
        "muted_bar": "#6E675E",
    },
}


def render_hero(t: dict[str, str], lang: str) -> str:
    zh = lang == "zh"
    title_sub = "零 Python 端侧中英语音合成引擎" if zh else "Zero-Python Desktop Bilingual TTS"
    arch_line = "ModernBERT + 10-Step OT-CFM + Apache-2.0 HiFTNet · 24 kHz"
    desc1 = (
        "直接嵌入 Electron / Node 桌面应用，无需 Python、PyTorch 或 FFmpeg。"
        if zh
        else "Embeds directly in Electron / Node apps — zero Python, PyTorch, or FFmpeg."
    )
    desc2 = (
        "144.77 MiB 混合精度 7 文件离线包 · 体积小 2.6× · 原生自然停顿与换气。"
        if zh
        else "144.77 MiB int8-hybrid ONNX bundle (2.6× smaller than MOSS) · natural cadence."
    )
    kpi1_l = "DirectML GPU 加速" if zh else "DirectML GPU Speed"
    kpi1_s = "核显 4× · 5080 最高 35×" if zh else "iGPU 4× · 5080 ≤35×"
    kpi2_l = "纯 CPU 自适应 6 线程" if zh else "Pure CPU (6T Auto)"
    kpi2_s = "Win 2.2× · M2 Max 2.6×" if zh else "Win 2.2× · M2 2.6×"
    kpi3_l = "MiB 全离线 ONNX 包" if zh else "MiB Offline ONNX"
    kpi3_s = "比 MOSS-Nano 小 2.6×" if zh else "2.6× smaller vs MOSS"

    rail_hdr = (
        "混合精度合成轨 · int8-hybrid (FP32 Compute)"
        if zh
        else "Hybrid-Precision Rail · int8-hybrid (FP32)"
    )
    leg_l = "← 声学主干 Per-Channel INT8 (4×压缩)" if zh else "← Acoustic Per-Channel INT8 (4× smaller)"
    leg_r = "F0 FP32 零颤音 →" if zh else "FP32 F0 · Zero Tremolo →"
    ode_sub = (
        "每步 ODE 前检查 AbortSignal · 毫秒级打断（Barge-In）"
        if zh
        else "AbortSignal checked before every ODE step · instant barge-in"
    )
    hift_hdr = (
        "24 kHz Causal HiFTNet · 实时流式 PCM16 输出"
        if zh
        else "24 kHz Causal HiFTNet · PCM16"
    )
    hift_r = "5080 ~170ms · 零抖动" if zh else "5080 ~170ms · 0 jitter"
    hift_sub = (
        "hop=480 · 24000 Hz · Dur Δ 0.0 帧 · 零 GAN 崩溃"
        if zh
        else "hop=480 · 24000 Hz · Dur Δ 0.0f · zero GAN instability"
    )

    ode_rects = []
    for i in range(10):
        x = i * 41
        w = 39 if i == 9 else 34
        if i == 9:
            fill, stroke, ink = t["accent"], t["accent"], t["on_accent"]
        elif i >= 5:
            fill, stroke, ink = t["accent_soft"], t["accent"], t["accent"]
        else:
            fill, stroke, ink = t["well"], t["stroke"], t["ink3"]
        ode_rects.append(
            f'<rect x="{x}" y="0" width="{w}" height="22" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
            f'<text x="{x + w/2:.1f}" y="15" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="{ink}">t{i+1}</text>'
        )

    return f'''<svg viewBox="0 0 1056 384" width="1056" height="384" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KBertViTs v3 Hero">
  <rect x="0.5" y="0.5" width="1055" height="383" rx="12" fill="{t['bg']}" stroke="{t['stroke']}" stroke-width="1"/>
  <g stroke="{t['grid']}" stroke-width="1">
    <line x1="556" y1="1" x2="556" y2="383"/>
    <line x1="656" y1="1" x2="656" y2="383"/>
    <line x1="756" y1="1" x2="756" y2="383"/>
    <line x1="856" y1="1" x2="856" y2="383"/>
    <line x1="956" y1="1" x2="956" y2="383"/>
    <line x1="556" y1="96" x2="1055" y2="96"/>
    <line x1="556" y1="192" x2="1055" y2="192"/>
    <line x1="556" y1="288" x2="1055" y2="288"/>
  </g>
  <line x1="556" y1="24" x2="556" y2="360" stroke="{t['stroke']}" stroke-width="1.25"/>

  <g transform="translate(40, 40)">
    <rect x="0" y="0" width="286" height="28" rx="6" fill="{t['well']}" stroke="{t['stroke']}" stroke-width="1"/>
    <circle cx="16" cy="14" r="4.2" fill="{t['success']}"/>
    <text x="28" y="18.5" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink2']}">KodaX-AI · KBertViTs v3.1 · MPL-2.0</text>

    <text x="0" y="80" font-family="{FONT_DISP}" font-size="38" font-weight="600" letter-spacing="-0.03em" fill="{t['ink1']}">KBertViTs</text>
    <text x="0" y="120" font-family="{FONT_DISP}" font-size="22" font-weight="500" letter-spacing="-0.015em" fill="{t['ink1']}">{title_sub}</text>
    <text x="0" y="148" font-family="{FONT_MONO}" font-size="12.5" font-weight="500" fill="{t['ink3']}">{arch_line}</text>

    <text x="0" y="186" font-family="{FONT_SANS}" font-size="13.5" font-weight="500" fill="{t['ink2']}">{desc1}</text>
    <text x="0" y="208" font-family="{FONT_SANS}" font-size="13.5" font-weight="500" fill="{t['ink2']}">{desc2}</text>

    <line x1="0" y1="238" x2="484" y2="238" stroke="{t['stroke']}" stroke-width="1"/>
    <g transform="translate(0, 266)">
      <text x="0" y="0" font-family="{FONT_MONO}" font-size="22" font-weight="600" fill="{t['accent']}">4–35×</text>
      <text x="0" y="22" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t['ink2']}">{kpi1_l}</text>
      <text x="0" y="40" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{kpi1_s}</text>
    </g>
    <line x1="166" y1="248" x2="166" y2="310" stroke="{t['stroke']}" stroke-width="1"/>
    <g transform="translate(180, 266)">
      <text x="0" y="0" font-family="{FONT_MONO}" font-size="22" font-weight="600" fill="{t['ink1']}">2.1–2.8×</text>
      <text x="0" y="22" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t['ink2']}">{kpi2_l}</text>
      <text x="0" y="40" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{kpi2_s}</text>
    </g>
    <line x1="342" y1="248" x2="342" y2="310" stroke="{t['stroke']}" stroke-width="1"/>
    <g transform="translate(356, 266)">
      <text x="0" y="0" font-family="{FONT_MONO}" font-size="22" font-weight="600" fill="{t['success']}">144.8</text>
      <text x="0" y="22" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t['ink2']}">{kpi3_l}</text>
      <text x="0" y="40" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{kpi3_s}</text>
    </g>
  </g>

  <g transform="translate(586, 36)">
    <text x="0" y="16" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink2']}">{rail_hdr}</text>
    <text x="436" y="16" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['accent']}">Mel-L1 Δ 0.0155</text>

    <rect x="0" y="32" width="436" height="36" rx="6" fill="{t['well']}" stroke="{t['stroke']}" stroke-width="1"/>
    <rect x="3" y="35" width="58" height="30" rx="4" fill="{t['panel']}" stroke="{t['stroke_strong']}" stroke-width="1"/>
    <text x="32" y="54" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="{t['ink1']}">19.0M</text>
    <rect x="65" y="35" width="60" height="30" rx="4" fill="{t['panel']}" stroke="{t['stroke_strong']}" stroke-width="1"/>
    <text x="95" y="54" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="{t['ink1']}">20.2M</text>
    <rect x="129" y="35" width="166" height="30" rx="4" fill="{t['accent_soft']}" stroke="{t['accent']}" stroke-width="1.25"/>
    <text x="212" y="54" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['accent']}">OT-CFM · 58.0M INT8</text>
    <rect x="299" y="35" width="134" height="30" rx="4" fill="{t['success_soft']}" stroke="{t['success']}" stroke-width="1.25"/>
    <text x="366" y="54" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['success']}">HiFT · 46.3M FP16</text>

    <text x="0" y="85" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{leg_l}</text>
    <text x="436" y="85" text-anchor="end" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['success']}">{leg_r}</text>

    <rect x="0" y="102" width="436" height="88" rx="8" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1.25"/>
    <text x="14" y="123" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink2']}">50 Hz 80-Mel · 10-Step Cosine Euler ODE (CFG 0.7)</text>
    <g transform="translate(14, 136)">{''.join(ode_rects)}</g>
    <text x="14" y="179" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{ode_sub}</text>

    <rect x="0" y="204" width="436" height="108" rx="8" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1.25"/>
    <text x="14" y="225" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink2']}">{hift_hdr}</text>
    <text x="422" y="225" text-anchor="end" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['success']}">{hift_r}</text>
    <line x1="14" y1="264" x2="422" y2="264" stroke="{t['stroke']}" stroke-width="1" stroke-dasharray="3 3"/>
    <path d="M 14 264 L 32 264 L 40 252 L 48 276 L 56 244 L 64 284 L 72 240 L 80 288 L 88 250 L 96 278 L 104 258 L 116 264 L 130 264 L 138 246 L 146 282 L 154 236 L 162 292 L 170 238 L 178 290 L 186 248 L 194 280 L 202 254 L 210 272 L 218 264 L 234 264 L 242 248 L 250 280 L 258 240 L 266 286 L 274 242 L 282 284 L 290 252 L 298 276 L 306 260 L 318 264 L 332 264 L 340 244 L 348 284 L 356 238 L 364 290 L 372 250 L 380 278 L 388 258 L 396 270 L 406 264 L 422 264" fill="none" stroke="{t['accent']}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>
    <text x="14" y="301" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{hift_sub}</text>
  </g>
</svg>
'''


def render_benchmarks(t: dict[str, str], lang: str) -> str:
    zh = lang == "zh"
    l_title = (
        "端侧体积与同机速度对比：KBertViTs v3.1 vs 主流开源 TTS"
        if zh
        else "Desktop Footprint &amp; Speed: KBertViTs v3.1 vs Open-Source TTS"
    )
    l_sub = (
        "体积为官方/实测离线权重 · 耗时为同机同 Node 进程实测（越短越好）"
        if zh
        else "Official/measured weights · Same-machine Node latency (lower is better)"
    )

    sec1 = "1. 离线权重体积全景对比（比例尺 0 – 3.6 GB）" if zh else "1. Offline Footprint Landscape (0 – 3.6 GB Scale)"
    sec1_badge = "比 CosyVoice3 小 24×" if zh else "24× Smaller vs Cosy3"
    f_kbert = "KBertViTs v3.1 (110.9M · 零 Python) — 144.8 MiB (1×)" if zh else "KBertViTs v3.1 (110.9M · 0 Python) — 144.8 MiB (1×)"
    f_moss = "MOSS-TTS-Nano-INT8 (AR) — 375.9 MiB (2.6×)"
    f_qwen_in = "Qwen3-TTS 0.6B Q8 + audio.cpp"
    f_qwen_out = "1.65 GiB (11.7×)"
    f_cosy = "Fun-CosyVoice3-0.5B (PyTorch) — ~3.4+ GB (~24×)"

    sec2 = "2. 同机 4 句平均耗时对比（Core Ultra 7 / RTX 5080）" if zh else "2. Same-Machine 4-Prompt Latency (Ultra 7 / RTX 5080)"
    sec2_badge = "5080 快 16× · CPU 快 1.55×" if zh else "16× 5080 · 1.55× CPU"
    s2_dml = "KBertViTs v3.1 · DirectML (RTX 5080)"
    s2_dml_v = "0.30 s (7s句) · ≤6.4s 桶 ~170 ms (最高 35×)" if zh else "0.30 s (7s clip) · ≤6.4s ~170 ms (≤35×)"
    s2_cpu = "KBertViTs v3.1 · 纯 CPU 6T / 4T" if zh else "KBertViTs v3.1 · Pure CPU 6T / 4T"
    s2_cpu_v = "6T RTF 0.46 (2.2×) · M2 Max 2.6×" if zh else "6T RTF 0.46 (2.2×) · M2 2.6×"
    s2_moss = "MOSS-TTS-Nano-INT8 · CPU 4 线程 (AR)" if zh else "MOSS-TTS-Nano-INT8 · CPU 4T (AR)"
    s2_moss_v = "5.42 s 均值 (RTF 0.62 · 仅 CPU)" if zh else "5.42 s avg (RTF 0.62 · CPU only)"

    sec3 = "3. v3.1 原生停顿与韵律节奏（20 句实测，零人工拼接）" if zh else "3. v3.1 Native Multi-Sentence Cadence (20-Clip Bench)"
    s3_k = "v3.1 原生停顿：。！？ 447–509 ms · ，、 335–365 ms · 换行 340–480 ms" if zh else "v3.1 native pauses: .?! 447–509 ms · , 335–365 ms · breaks 340–480 ms"
    s3_m = "MOSS-Nano AR：均值 8.68 s（拖长 +45%，不可控韵律漂移）" if zh else "MOSS-Nano AR: 8.68 s mean (+45% drag, uncontrolled AR pacing)"

    r_title = "144.77 MiB 混合精度权重拆解（总计 110.9M 参数）" if zh else "144.77 MiB int8-hybrid Anatomy (110.9M Params)"
    r_sub = (
        "声学主干 INT8 + Encoder/HiFTNet FP16 (零时长漂移)"
        if zh
        else "INT8 CFM/BERT + FP16 Encoder &amp; HiFTNet (0 duration drift)"
    )
    parity_txt = (
        "PyTorch vs ORT 对齐门禁：Mel-L1 0.0155 · 时长 Δ 0.0 帧"
        if zh
        else "PyTorch vs ORT Parity: Mel-L1 0.0155 · Dur Δ 0.0f"
    )
    rss_txt = (
        "跨平台 6T CPU：Win 2.1× · M2 Max 2.6× · Linux 2.8×"
        if zh
        else "Cross-Platform 6T CPU: Win 2.1× · M2 2.6× · Linux 2.8×"
    )
    first_txt = (
        "DirectML 320f 桶：5080 ~170ms(35×) · 核显 ~1.5s(4×)"
        if zh
        else "DML 320f Bucket: 5080 ~170ms(35×) · iGPU ~1.5s(4×)"
    )
    stack_txt = (
        "运行形态：进程内纯 Node ESM · 零 Python · 零侧车 exe"
        if zh
        else "Runtime: In-process Node ESM · 0 Python · 0 Sidecar"
    )

    return f'''<svg viewBox="0 0 1056 488" width="1056" height="488" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KBertViTs v3 vs MOSS-TTS-Nano, Qwen3-TTS, and CosyVoice3 Benchmarks">
  <rect x="0.5" y="0.5" width="1055" height="487" rx="12" fill="{t['bg']}" stroke="{t['stroke']}" stroke-width="1"/>

  <!-- LEFT PANEL: 4-Way Footprint & Same-Machine Latency -->
  <g transform="translate(32, 28)">
    <text x="0" y="16" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t['ink1']}">{l_title}</text>
    <text x="0" y="36" font-family="{FONT_MONO}" font-size="11.2" font-weight="500" fill="{t['ink3']}">{l_sub}</text>

    <!-- Block 1: 4-Way Footprint Landscape (Scale 0..3600 MiB = 528px) -->
    <g transform="translate(0, 56)">
      <text x="0" y="14" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{t['ink2']}">{sec1}</text>
      <rect x="378" y="0" width="150" height="20" rx="4" fill="{t['success_soft']}"/>
      <text x="453" y="14" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" font-weight="600" fill="{t['success']}">{sec1_badge}</text>

      <!-- KBertViTs: 133.8 / 3600 * 528 = 20px (min crisp bar 24px) -->
      <rect x="0" y="26" width="528" height="22" rx="4" fill="{t['track']}"/>
      <rect x="0" y="26" width="24" height="22" rx="4" fill="{t['accent']}"/>
      <text x="34" y="41" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['ink1']}">{f_kbert}</text>

      <!-- MOSS-Nano: 375.9 / 3600 * 528 = 55px -->
      <rect x="0" y="54" width="528" height="22" rx="4" fill="{t['track']}"/>
      <rect x="0" y="54" width="55" height="22" rx="4" fill="{t['muted_bar']}"/>
      <text x="65" y="69" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{f_moss}</text>

      <!-- Qwen3-TTS 0.6B Q8 + audio.cpp: 1687 / 3600 * 528 = 247px -->
      <rect x="0" y="82" width="528" height="22" rx="4" fill="{t['track']}"/>
      <rect x="0" y="82" width="247" height="22" rx="4" fill="{t['muted_bar']}"/>
      <text x="8" y="97" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="#FFFFFF">{f_qwen_in}</text>
      <text x="257" y="97" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['ink2']}">{f_qwen_out}</text>

      <!-- CosyVoice3-0.5B: 3480 / 3600 * 528 = 510px -->
      <rect x="0" y="110" width="528" height="22" rx="4" fill="{t['track']}"/>
      <rect x="0" y="110" width="510" height="22" rx="4" fill="{t['muted_bar']}"/>
      <text x="8" y="125" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="#FFFFFF">{f_cosy}</text>
    </g>

    <!-- Block 2: Same-Machine Latency -->
    <g transform="translate(0, 210)">
      <text x="0" y="14" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{t['ink2']}">{sec2}</text>
      <rect x="342" y="0" width="186" height="20" rx="4" fill="{t['accent_soft']}"/>
      <text x="435" y="14" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['accent']}">{sec2_badge}</text>

      <!-- DirectML RTX 5080 v0.1.1: 0.335 / 6.0 * 528 = 30 -->
      <text x="0" y="38" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t['ink1']}">{s2_dml}</text>
      <text x="528" y="38" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['accent']}">{s2_dml_v}</text>
      <rect x="0" y="44" width="528" height="14" rx="3" fill="{t['track']}"/>
      <rect x="0" y="44" width="30" height="14" rx="3" fill="{t['accent']}"/>

      <!-- CPU 4T: 3.49 / 6.0 * 528 = 307 -->
      <text x="0" y="76" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t['ink1']}">{s2_cpu}</text>
      <text x="528" y="76" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink2']}">{s2_cpu_v}</text>
      <rect x="0" y="82" width="528" height="14" rx="3" fill="{t['track']}"/>
      <rect x="0" y="82" width="307" height="14" rx="3" fill="{t['primary']}" opacity="0.88"/>

      <!-- MOSS CPU 4T: 5.42 / 6.0 * 528 = 477 -->
      <text x="0" y="114" font-family="{FONT_SANS}" font-size="12" font-weight="500" fill="{t['ink3']}">{s2_moss}</text>
      <text x="528" y="114" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{s2_moss_v}</text>
      <rect x="0" y="120" width="528" height="14" rx="3" fill="{t['track']}"/>
      <rect x="0" y="120" width="477" height="14" rx="3" fill="{t['muted_bar']}"/>
    </g>

    <!-- Block 3: Pacing Stability -->
    <g transform="translate(0, 362)">
      <text x="0" y="14" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{t['ink2']}">{sec3}</text>
      <rect x="0" y="24" width="528" height="58" rx="6" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1"/>
      <circle cx="16" cy="43" r="4" fill="{t['success']}"/>
      <text x="28" y="47" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink1']}">{s3_k}</text>
      <circle cx="16" cy="67" r="4" fill="{t['muted_bar']}"/>
      <text x="28" y="71" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{s3_m}</text>
    </g>
  </g>

  <!-- Vertical Divider -->
  <line x1="588" y1="28" x2="588" y2="460" stroke="{t['stroke']}" stroke-width="1.25"/>

  <!-- RIGHT PANEL: 133.81 MiB Anatomy -->
  <g transform="translate(616, 28)">
    <text x="0" y="16" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t['ink1']}">{r_title}</text>
    <text x="0" y="36" font-family="{FONT_MONO}" font-size="11.2" font-weight="500" fill="{t['ink3']}">{r_sub}</text>

    <g transform="translate(0, 64)">
      <text x="0" y="13" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink1']}">cfm_estimator.onnx (60.2M)</text>
      <text x="408" y="13" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['accent']}">57.99 MiB · INT8</text>
      <rect x="0" y="21" width="408" height="12" rx="3" fill="{t['track']}"/>
      <rect x="0" y="21" width="177" height="12" rx="3" fill="{t['accent']}"/>
    </g>
    <g transform="translate(0, 114)">
      <text x="0" y="13" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink1']}">hift_vocoder.onnx (20.8M)</text>
      <text x="408" y="13" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['success']}">46.34 MiB · FP16+F0</text>
      <rect x="0" y="21" width="408" height="12" rx="3" fill="{t['track']}"/>
      <rect x="0" y="21" width="141" height="12" rx="3" fill="{t['success']}"/>
    </g>
    <g transform="translate(0, 164)">
      <text x="0" y="13" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink1']}">cfm_encoder + meta (10.4M)</text>
      <text x="408" y="13" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink2']}">21.43 MiB · FP16/JSON</text>
      <rect x="0" y="21" width="408" height="12" rx="3" fill="{t['track']}"/>
      <rect x="0" y="21" width="60" height="12" rx="3" fill="{t['ink2']}"/>
    </g>
    <g transform="translate(0, 214)">
      <text x="0" y="13" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink1']}">modernbert.onnx (19.5M)</text>
      <text x="408" y="13" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t['ink3']}">19.02 MiB · INT8</text>
      <rect x="0" y="21" width="408" height="12" rx="3" fill="{t['track']}"/>
      <rect x="0" y="21" width="54" height="12" rx="3" fill="{t['ink3']}"/>
    </g>

    <!-- Verified Engineering Receipts -->
    <g transform="translate(0, 272)">
      <rect x="0" y="0" width="408" height="36" rx="6" fill="{t['well']}" stroke="{t['stroke']}" stroke-width="1"/>
      <text x="12" y="22" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink1']}">{parity_txt}</text>

      <rect x="0" y="46" width="408" height="36" rx="6" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1"/>
      <text x="12" y="68" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink2']}">{first_txt}</text>

      <rect x="0" y="92" width="408" height="36" rx="6" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1"/>
      <text x="12" y="114" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink2']}">{rss_txt}</text>

      <rect x="0" y="138" width="408" height="36" rx="6" fill="{t['success_soft']}" stroke="{t['success']}" stroke-width="1"/>
      <text x="12" y="160" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['success']}">{stack_txt}</text>
    </g>
  </g>
</svg>
'''


def render_architecture(t: dict[str, str], lang: str) -> str:
    zh = lang == "zh"
    hdr = (
        "@kbertvits/runtime 进程内流式推理管线（Node ESM &gt;= 22.13 · onnxruntime-node）"
        if zh
        else "@kbertvits/runtime In-Process Streaming Pipeline (Node ESM &gt;= 22.13 · onnxruntime-node)"
    )
    n1 = ("1. 单源纯 JS G2P", "中英文本前端", "pinyin-pro + CMUdict", "变调 · 技术词规范化", "分句流式切分") if zh else ("1. Single-Source JS G2P", "ZH/EN Text Frontend", "pinyin-pro + CMUdict", "Tone sandhi &amp; norm", "Clause splitter")
    n2 = ("2. 语义编码器", "ModernBERT-tiny", "19.02 MiB · INT8", "256-d 含标点语义", "MIT License") if zh else ("2. Semantic Encoder", "ModernBERT-tiny", "19.02 MiB · INT8", "256-d w/ punct BERT", "MIT License")
    n3 = ("3. 音素与韵律", "CFM Encoder", "20.18 MiB · FP16", "8L + 2L Trans-DP", "自然停顿与换气") if zh else ("3. Phoneme &amp; Prosody", "CFM Encoder", "20.18 MiB · FP16", "8L + 2L Trans-DP", "Natural pauses")
    n4 = ("4. 50Hz Mel 生成", "OT-CFM Estimator", "57.99 MiB · INT8", "10-Step ODE · CFG 0.7", "AbortSignal 步级打断") if zh else ("4. 50Hz Mel Flow", "OT-CFM Estimator", "57.99 MiB · INT8", "10-Step ODE · CFG 0.7", "AbortSignal per step")
    n5 = ("5. 24kHz 声码器", "HiFTNet Vocoder", "46.34 MiB · FP16", "F0 FP32 · 零颤音", "Apache-2.0") if zh else ("5. 24kHz Vocoder", "HiFTNet Vocoder", "46.34 MiB · FP16", "FP32 F0 · 0 tremolo", "Apache-2.0")

    foot_l_t = "AI 原生音色微调（CLI + SKILL.md，零 WebUI）" if zh else "AI-Native Voice Fine-Tuning (CLI + SKILL.md, Zero WebUI)"
    foot_l_s = "prepare-voice → preprocess-cfm → train-cfm (134.9 MiB 底模) → export" if zh else "prepare-voice → preprocess-cfm → train-cfm (134.9 MiB base) → export"
    foot_r_t = "KodaX-AI 全离线双工语音栈（100% 零 Python）" if zh else "KodaX-AI Offline Duplex Stack (100% Zero Python)"
    foot_r_s = "听：KVoice (17.26 MB 轮次检测)  +  说：KBertViTs v3.1 (144.77 MiB TTS)" if zh else "Listen: KVoice (17.26 MB EOT)  +  Speak: KBertViTs v3.1 (144.77 MiB TTS)"

    return f'''<svg viewBox="0 0 1056 308" width="1056" height="308" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KBertViTs v3 Zero-Python Architecture">
  <rect x="0.5" y="0.5" width="1055" height="307" rx="12" fill="{t['bg']}" stroke="{t['stroke']}" stroke-width="1"/>
  <text x="32" y="34" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t['ink1']}">{hdr}</text>
  <text x="1024" y="34" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['success']}">Zero Python · Zero PyTorch · Zero FFmpeg</text>

  <!-- Node 1 -->
  <g transform="translate(32, 58)">
    <rect width="176" height="130" rx="8" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1.25"/>
    <text x="14" y="26" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['accent']}">{n1[0]}</text>
    <text x="14" y="50" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t['ink1']}">{n1[1]}</text>
    <text x="14" y="74" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n1[2]}</text>
    <text x="14" y="94" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n1[3]}</text>
    <text x="14" y="114" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n1[4]}</text>
  </g>
  <line x1="210" y1="123" x2="232" y2="123" stroke="{t['stroke_strong']}" stroke-width="1.5"/>
  <polygon points="232,119 240,123 232,127" fill="{t['stroke_strong']}"/>

  <!-- Node 2 -->
  <g transform="translate(242, 58)">
    <rect width="172" height="130" rx="8" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1.25"/>
    <text x="14" y="26" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink2']}">{n2[0]}</text>
    <text x="14" y="50" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t['ink1']}">{n2[1]}</text>
    <text x="14" y="74" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n2[2]}</text>
    <text x="14" y="94" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n2[3]}</text>
    <text x="14" y="114" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n2[4]}</text>
  </g>
  <line x1="416" y1="123" x2="438" y2="123" stroke="{t['stroke_strong']}" stroke-width="1.5"/>
  <polygon points="438,119 446,123 438,127" fill="{t['stroke_strong']}"/>

  <!-- Node 3 -->
  <g transform="translate(448, 58)">
    <rect width="176" height="130" rx="8" fill="{t['panel']}" stroke="{t['stroke']}" stroke-width="1.25"/>
    <text x="14" y="26" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['ink2']}">{n3[0]}</text>
    <text x="14" y="50" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t['ink1']}">{n3[1]}</text>
    <text x="14" y="74" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n3[2]}</text>
    <text x="14" y="94" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n3[3]}</text>
    <text x="14" y="114" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink3']}">{n3[4]}</text>
  </g>
  <line x1="626" y1="123" x2="648" y2="123" stroke="{t['stroke_strong']}" stroke-width="1.5"/>
  <polygon points="648,119 656,123 648,127" fill="{t['stroke_strong']}"/>

  <!-- Node 4 -->
  <g transform="translate(658, 58)">
    <rect width="178" height="130" rx="8" fill="{t['accent_soft']}" stroke="{t['accent']}" stroke-width="1.5"/>
    <text x="14" y="26" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['accent']}">{n4[0]}</text>
    <text x="14" y="50" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t['ink1']}">{n4[1]}</text>
    <text x="14" y="74" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{n4[2]}</text>
    <text x="14" y="94" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{n4[3]}</text>
    <text x="14" y="114" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['accent']}">{n4[4]}</text>
  </g>
  <line x1="838" y1="123" x2="860" y2="123" stroke="{t['stroke_strong']}" stroke-width="1.5"/>
  <polygon points="860,119 868,123 860,127" fill="{t['stroke_strong']}"/>

  <!-- Node 5 -->
  <g transform="translate(870, 58)">
    <rect width="154" height="130" rx="8" fill="{t['success_soft']}" stroke="{t['success']}" stroke-width="1.5"/>
    <text x="14" y="26" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['success']}">{n5[0]}</text>
    <text x="14" y="50" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t['ink1']}">{n5[1]}</text>
    <text x="14" y="74" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{n5[2]}</text>
    <text x="14" y="94" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{n5[3]}</text>
    <text x="14" y="114" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="{t['success']}">{n5[4]}</text>
  </g>

  <!-- Bottom Dual Ecosystem Strip -->
  <g transform="translate(32, 210)">
    <rect x="0" y="0" width="510" height="72" rx="8" fill="{t['well']}" stroke="{t['stroke']}" stroke-width="1"/>
    <text x="16" y="27" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{t['ink1']}">{foot_l_t}</text>
    <text x="16" y="51" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{foot_l_s}</text>

    <rect x="526" y="0" width="466" height="72" rx="8" fill="{t['well']}" stroke="{t['stroke']}" stroke-width="1"/>
    <text x="542" y="27" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{t['ink1']}">{foot_r_t}</text>
    <text x="542" y="51" font-family="{FONT_MONO}" font-size="11" font-weight="500" fill="{t['ink2']}">{foot_r_s}</text>
  </g>
</svg>
'''


def render_voices_compliance(t: dict[str, str], lang: str) -> str:
    zh = lang == "zh"
    l_t = "4 个开箱商用合规音色（speakers.json）" if zh else "4 Built-in Commercial-Clean Voices (speakers.json)"
    l_s = "512-d FP32 嵌入 · 纯虚构合成声纹，无真人肖像/声音权风险" if zh else "512-d FP32 · purely fictional voices, zero voice-rights risk"
    voices = (
        [
            ("kbot_lin", "林清 · 默认知性女声", "ZH · EN · ZH-EN", True),
            ("kbot_mio", "暖暖 · 温暖亲和女声", "ZH · ZH-EN 口语", False),
            ("kbot_chen", "陈默 · 沉稳清晰男声", "ZH · EN · 播报", False),
            ("kbot_su", "苏悦 · 活泼轻快女声", "ZH · ZH-EN 交互", False),
        ]
        if zh
        else [
            ("kbot_lin", "Lin · Default Clear Female", "ZH · EN · ZH-EN", True),
            ("kbot_mio", "Mio · Warm Conversational Female", "ZH · ZH-EN Chat", False),
            ("kbot_chen", "Chen · Steady Broadcast Male", "ZH · EN · Report", False),
            ("kbot_su", "Su · Lively Expressive Female", "ZH · ZH-EN UI", False),
        ]
    )

    r_t = "全链路商业合规审计（零 GPL / 零 NC / 零 SA）" if zh else "End-to-End Commercial Audit (Zero GPL / NC / SA)"
    r_s = "遵循 DATA_POLICY.md 硬门禁 · 闭源商业软件可合法集成" if zh else "Enforced by DATA_POLICY.md · safe to embed in closed-source apps"
    ledger = (
        [
            ("引擎源码", "KBertViTs + @kbertvits/runtime", "MPL-2.0"),
            ("语义编码器", "KdaiP/ModernBERT-CJE-tiny", "MIT"),
            ("24kHz 声码器", "Fun-CosyVoice3 HiFTNet", "Apache-2.0"),
            ("基础真实语料", "AISHELL-3 + LibriTTS-R", "Apache / CC-BY"),
            ("四音色教师", "Qwen3-TTS-12Hz-1.7B-Base", "Apache-2.0"),
        ]
        if zh
        else [
            ("Source Code", "KBertViTs + @kbertvits/runtime", "MPL-2.0"),
            ("Text Encoder", "KdaiP/ModernBERT-CJE-tiny", "MIT"),
            ("24kHz Vocoder", "Fun-CosyVoice3 HiFTNet", "Apache-2.0"),
            ("Base Corpora", "AISHELL-3 + LibriTTS-R", "Apache / CC-BY"),
            ("Voice Teacher", "Qwen3-TTS-12Hz-1.7B-Base", "Apache-2.0"),
        ]
    )
    blocked = (
        "严禁项：0 GPL/AGPL · 0 FFmpeg/PyAV · 0 CC-BY-NC/SA 权重"
        if zh
        else "Blocked Gate: 0 GPL/AGPL · 0 FFmpeg/PyAV · 0 CC-BY-NC/SA"
    )

    v_svg = []
    for i, (vid, desc, tags, is_def) in enumerate(voices):
        y = 52 + i * 52
        st = t["accent"] if is_def else t["stroke"]
        sw = "1.5" if is_def else "1"
        id_c = t["accent"] if is_def else t["ink1"]
        v_svg.append(
            f'<g transform="translate(0, {y})">'
            f'<rect width="468" height="44" rx="6" fill="{t["panel"]}" stroke="{st}" stroke-width="{sw}"/>'
            f'<text x="14" y="27" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="{id_c}">{vid}</text>'
            f'<text x="108" y="27" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t["ink1"]}">{desc}</text>'
            f'<text x="454" y="27" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t["ink2"] if is_def else t["ink3"]}">{tags}</text>'
            f"</g>"
        )

    l_svg = []
    for i, (role, src_name, lic) in enumerate(ledger):
        y = i * 33
        l_svg.append(
            f'<circle cx="8" cy="{y + 10}" r="4.5" fill="{t["success"]}"/>'
            f'<text x="22" y="{y + 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{t["ink1"]}">{role}</text>'
            f'<text x="132" y="{y + 14}" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t["ink2"]}">{src_name}</text>'
            f'<text x="464" y="{y + 14}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{t["success"]}">{lic}</text>'
            + (
                f'<line x1="0" y1="{y + 25}" x2="464" y2="{y + 25}" stroke="{t["grid"]}" stroke-width="1"/>'
                if i < len(ledger) - 1
                else ""
            )
        )

    return f'''<svg viewBox="0 0 1056 284" width="1056" height="284" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KBertViTs Voices and License Compliance">
  <rect x="0.5" y="0.5" width="1055" height="283" rx="12" fill="{t['bg']}" stroke="{t['stroke']}" stroke-width="1"/>
  <g transform="translate(32, 26)">
    <text x="0" y="16" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t['ink1']}">{l_t}</text>
    <text x="0" y="35" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{l_s}</text>
    {''.join(v_svg)}
  </g>

  <line x1="532" y1="26" x2="532" y2="258" stroke="{t['stroke']}" stroke-width="1.25"/>

  <g transform="translate(560, 26)">
    <text x="0" y="16" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t['ink1']}">{r_t}</text>
    <text x="0" y="35" font-family="{FONT_MONO}" font-size="11.5" font-weight="500" fill="{t['ink3']}">{r_s}</text>
    <g transform="translate(0, 56)">{''.join(l_svg)}</g>
    <rect x="0" y="220" width="464" height="34" rx="6" fill="{t['danger_soft']}" stroke="{t['danger']}" stroke-width="1"/>
    <text x="14" y="241" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{t['danger']}">{blocked}</text>
  </g>
</svg>
'''


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, Any]] = [
        ("hero", render_hero),
        ("benchmarks", render_benchmarks),
        ("architecture", render_architecture),
        ("voices", render_voices_compliance),
    ]
    written = 0
    for base_name, fn in specs:
        for lang in ("en", "zh"):
            lang_suffix = "-zh" if lang == "zh" else ""
            for theme_name, tokens in THEMES.items():
                out_file = ASSETS_DIR / f"{base_name}{lang_suffix}-{theme_name}.svg"
                svg_text = fn(tokens, lang)
                ET.fromstring(svg_text)  # Guarantee 100% valid XML before writing
                out_file.write_text(svg_text, encoding="utf-8", newline="\n")
                written += 1
    print(f"Generated {written} SVGs in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
