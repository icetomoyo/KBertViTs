// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Self-contained single-page HTML UI for the ephemeral KBertViTs voice recorder.
 * Zero external CDN dependencies — runs 100% offline in any modern browser.
 */

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/**
 * Render the standalone recorder web page.
 *
 * @param {{ token: string, speaker: string, mode: string, sampleRate: number }} config
 * @returns {string}
 */
export function renderRecorderHtml({ token, speaker, mode, sampleRate }) {
  const modeLabel = mode === "clone" ? "15 秒快速克隆（1～3 句）" : "多句直录模式";
  const modeHint =
    mode === "clone"
      ? "找一个安静的 15 秒，自然清晰地念完 1～3 句（或直接导入已有干声 WAV），后续由本机开源教师自动扩增 150+ 句中英双语语料。"
      : "按顺序自然清晰地念完每句台词，支持随时暂停、回放、重录或导入已有 WAV；下次启动自动断点续录。";

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>KBertViTs 声音采集小窗 — ${escapeHtml(speaker)}</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1115;
      --panel: #171a21;
      --panel-2: #1f242e;
      --border: #2a3140;
      --text: #eef1f6;
      --muted: #93a0b4;
      --accent: #ef4444;
      --accent-hover: #dc2626;
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --ok: #22c55e;
      --warn: #f59e0b;
      --bad: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 20px 16px 28px;
    }
    .app {
      width: 100%;
      max-width: 680px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--ok);
      box-shadow: 0 0 10px rgba(34, 197, 94, 0.55);
    }
    .dot.rec {
      background: var(--accent);
      box-shadow: 0 0 14px rgba(239, 68, 68, 0.85);
      animation: pulse 1s infinite;
    }
    @keyframes pulse {
      0%, 100% { transform: scale(1); opacity: 1; }
      50% { transform: scale(1.25); opacity: 0.65; }
    }
    h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 600;
      letter-spacing: 0.2px;
    }
    .badges {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .badge {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .badge strong { color: var(--text); font-weight: 600; }
    .hint {
      margin: 0;
      font-size: 13px;
      line-height: 1.55;
      color: var(--muted);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
    }
    .progress-wrap {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .progress-meta {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
    }
    .progress-bar {
      height: 6px;
      border-radius: 999px;
      background: var(--panel-2);
      overflow: hidden;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3b82f6, #22c55e);
      transition: width 0.2s ease;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .prompt-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      color: var(--muted);
    }
    .prompt-text {
      font-size: 22px;
      line-height: 1.6;
      font-weight: 500;
      color: #ffffff;
      min-height: 82px;
      letter-spacing: 0.3px;
    }
    .prompt-edit {
      width: 100%;
      min-height: 84px;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--primary);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 16px;
      line-height: 1.5;
      resize: vertical;
      font-family: inherit;
    }
    .meter-box {
      background: #0b0d11;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    canvas#wave {
      width: 100%;
      height: 54px;
      display: block;
    }
    .meter-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-size: 12px;
      color: var(--muted);
    }
    .vu-track {
      flex: 1;
      height: 8px;
      background: var(--panel-2);
      border-radius: 999px;
      overflow: hidden;
    }
    .vu-fill {
      height: 100%;
      width: 0%;
      background: var(--ok);
      transition: width 0.05s linear;
    }
    .controls {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    button {
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s, opacity 0.15s;
    }
    button:hover:not(:disabled) { background: #29303d; }
    button:disabled { opacity: 0.42; cursor: not-allowed; }
    .btn-rec {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      min-width: 170px;
      padding: 12px 22px;
      font-size: 15px;
      font-weight: 600;
    }
    .btn-rec:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-rec.recording {
      background: #991b1b;
      border-color: #f87171;
    }
    .btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
      font-weight: 600;
    }
    .btn-primary:hover:not(:disabled) { background: var(--primary-hover); }
    .btn-sm {
      padding: 6px 11px;
      font-size: 12px;
    }
    .quality-box {
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 13px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      display: none;
      flex-direction: column;
      gap: 8px;
    }
    .quality-box.visible { display: flex; }
    .quality-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pill-ok { color: var(--ok); font-weight: 600; }
    .pill-warn { color: var(--warn); font-weight: 600; }
    .pill-bad { color: var(--bad); font-weight: 600; }
    .metrics {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      font-size: 12px;
      color: var(--muted);
    }
    audio {
      width: 100%;
      height: 36px;
    }
    .dropzone {
      border: 1px dashed var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      font-size: 12px;
      color: var(--muted);
      transition: border-color 0.15s, background 0.15s;
    }
    .dropzone.dragover {
      border-color: var(--primary);
      background: rgba(59, 130, 246, 0.08);
    }
    .options-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 12px;
      color: var(--muted);
    }
    label.check {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      cursor: pointer;
      user-select: none;
    }
    .nav-dots {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      max-height: 70px;
      overflow-y: auto;
    }
    .nav-dot {
      width: 28px;
      height: 24px;
      padding: 0;
      font-size: 11px;
      border-radius: 6px;
      background: var(--panel-2);
      color: var(--muted);
    }
    .nav-dot.active {
      border-color: var(--primary);
      color: #fff;
      background: rgba(59, 130, 246, 0.25);
    }
    .nav-dot.done {
      border-color: rgba(34, 197, 94, 0.55);
      color: #bbf7d0;
      background: rgba(34, 197, 94, 0.16);
    }
    .footer {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .consent-row {
      font-size: 12.5px;
      line-height: 1.5;
      color: var(--text);
    }
    .footer-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .status-line {
      font-size: 12px;
      color: var(--muted);
    }
    .done-banner {
      display: none;
      text-align: center;
      padding: 36px 20px;
      background: var(--panel);
      border: 1px solid rgba(34, 197, 94, 0.4);
      border-radius: 14px;
    }
    .done-banner.visible { display: block; }
  </style>
</head>
<body>
  <div class="app" id="mainApp">
    <div class="header">
      <div class="brand">
        <span class="dot" id="statusDot"></span>
        <h1>KBertViTs 声音采集小窗</h1>
      </div>
      <div class="badges">
        <span class="badge">音色 <strong>${escapeHtml(speaker)}</strong></span>
        <span class="badge">${escapeHtml(modeLabel)}</span>
        <span class="badge">${sampleRate} Hz WAV</span>
      </div>
    </div>

    <p class="hint">${escapeHtml(modeHint)}</p>

    <div class="progress-wrap">
      <div class="progress-meta">
        <span id="progressText">已录 0 / 0 句</span>
        <span id="totalDurText">总有效时长 0.0 秒</span>
      </div>
      <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
      <div class="nav-dots" id="navDots"></div>
    </div>

    <div class="card">
      <div class="prompt-top">
        <span id="promptIndexLabel">第 1 句</span>
        <div style="display:flex;gap:6px;align-items:center;">
          <button type="button" class="btn-sm" id="btnToggleEdit">编辑字幕</button>
          <button type="button" class="btn-sm" id="btnPrev">上一句</button>
          <button type="button" class="btn-sm" id="btnNext">下一句</button>
        </div>
      </div>

      <div class="prompt-text" id="promptText">正在加载台词...</div>
      <textarea class="prompt-edit" id="promptEdit" style="display:none;"></textarea>

      <div class="meter-box">
        <canvas id="wave" width="620" height="54"></canvas>
        <div class="meter-row">
          <span id="recTimer">待机（按空格键可快速开始/停止录音）</span>
          <div class="vu-track"><div class="vu-fill" id="vuFill"></div></div>
          <span id="dbReadout">-∞ dB</span>
        </div>
      </div>

      <div class="controls">
        <button type="button" class="btn-rec" id="btnRecord">开始录音（空格）</button>
        <button type="button" id="btnDelete" disabled>删除本句</button>
      </div>

      <div class="dropzone" id="dropzone">
        <span>已有干净干声？可直接拖入 .wav / .flac / .ogg / .mp3（浏览器端自动重采样为 24k WAV）</span>
        <button type="button" class="btn-sm" id="btnImport">导入音频</button>
        <input type="file" id="fileInput" accept="audio/*" style="display:none;" />
      </div>

      <div class="options-row">
        <label class="check">
          <input type="checkbox" id="chkDenoise" />
          <span>开启浏览器轻度降噪（仅当室内有持续风扇/空调声时勾选；安静环境建议关闭）</span>
        </label>
      </div>

      <div class="quality-box" id="qualityBox">
        <div class="quality-head">
          <span id="qualityBadge" class="pill-ok">✓ 录音清晰</span>
          <span id="qualityWarnings" style="font-size:12px;color:var(--warn);"></span>
        </div>
        <div class="metrics" id="qualityMetrics"></div>
        <audio id="player" controls></audio>
        <div id="nextPromptBar" style="display:none;justify-content:flex-end;margin-top:4px;">
          <button type="button" class="btn-primary btn-sm" id="btnNextUnrecorded">继续录下一句 →</button>
        </div>
      </div>
    </div>

    <div class="footer">
      <label class="check consent-row">
        <input type="checkbox" id="chkConsent" />
        <span>我确认以上录音为<strong>本人声音</strong>或已获权利人书面商用授权，允许用于训练/克隆声音模型（遵循 DATA_POLICY.md）。</span>
      </label>
      <div class="footer-actions">
        <span class="status-line" id="statusLine">准备就绪</span>
        <div style="display:flex;gap:10px;">
          <button type="button" id="btnCancel">取消退出</button>
          <button type="button" class="btn-primary" id="btnFinish" disabled>完成并保存</button>
        </div>
      </div>
    </div>
  </div>

  <div class="done-banner" id="doneBanner">
    <h2 style="margin-top:0;color:#4ade80;">✓ 录音已保存，本地采集服务已关闭</h2>
    <p id="doneDetail" style="color:var(--muted);line-height:1.6;"></p>
    <p style="font-size:12px;color:var(--muted);">你可以直接关闭此窗口并返回终端或 Agent 继续后续克隆步骤。</p>
  </div>

  <script>
    const SESSION_TOKEN = ${JSON.stringify(token)};
    const TARGET_SR = ${Number(sampleRate)};
    const MODE = ${JSON.stringify(mode)};

    let state = { prompts: [], clips: {} };
    let currentIdx = 0;
    let isRecording = false;
    let isEditing = false;
    let audioCtx = null;
    let mediaStream = null;
    let sourceNode = null;
    let processorNode = null;
    let analyserNode = null;
    let recordedChunks = [];
    let recStartMs = 0;
    let rafId = null;

    const el = (id) => document.getElementById(id);

    const WARNING_LABELS = {
      too_short: "时长偏短（建议 ≥ 2 秒）",
      too_long: "时长过长（建议 ≤ 20 秒）",
      too_quiet: "音量偏小（建议靠近麦克风一些）",
      clipping: "出现削波爆音（建议离麦稍远或调低增益）",
      high_noise_floor: "环境底噪偏高（建议找更安静时段或勾选轻度降噪）",
    };

    function setStatus(msg) {
      el("statusLine").textContent = msg;
    }

    function currentPromptText() {
      const clip = state.clips[String(currentIdx)];
      if (clip && clip.text) return clip.text;
      return state.prompts[currentIdx] || "";
    }

    function encodeWavPcm16(pcm, sampleRate) {
      const dataSize = pcm.length * 2;
      const buf = new ArrayBuffer(44 + dataSize);
      const view = new DataView(buf);
      const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
      writeStr(0, "RIFF");
      view.setUint32(4, 36 + dataSize, true);
      writeStr(8, "WAVE");
      writeStr(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, 1, true);
      view.setUint32(24, sampleRate, true);
      view.setUint32(28, sampleRate * 2, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeStr(36, "data");
      view.setUint32(40, dataSize, true);
      for (let i = 0; i < pcm.length; i++) {
        const clamped = Math.max(-1, Math.min(1, pcm[i] || 0));
        const val = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
        view.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, val)), true);
      }
      return new Uint8Array(buf);
    }

    async function resampleToTarget(monoFloat32, srcSampleRate) {
      if (srcSampleRate === TARGET_SR) return monoFloat32;
      const targetLen = Math.max(1, Math.round((monoFloat32.length * TARGET_SR) / srcSampleRate));
      try {
        const offline = new OfflineAudioContext(1, targetLen, TARGET_SR);
        const buf = offline.createBuffer(1, monoFloat32.length, srcSampleRate);
        buf.copyToChannel(monoFloat32, 0);
        const src = offline.createBufferSource();
        src.buffer = buf;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        return new Float32Array(rendered.getChannelData(0));
      } catch {
        const out = new Float32Array(targetLen);
        const ratio = srcSampleRate / TARGET_SR;
        for (let i = 0; i < targetLen; i++) {
          const pos = i * ratio;
          const lo = Math.floor(pos);
          const hi = Math.min(monoFloat32.length - 1, lo + 1);
          const frac = pos - lo;
          out[i] = monoFloat32[lo] * (1 - frac) + monoFloat32[hi] * frac;
        }
        return out;
      }
    }

    function renderUI() {
      const total = state.prompts.length;
      const doneIndices = Object.keys(state.clips);
      const doneCount = doneIndices.length;
      let totalDur = 0;
      for (const key of doneIndices) {
        totalDur += Number(state.clips[key]?.metrics?.durationSec || 0);
      }
      el("progressText").textContent = "已录 " + doneCount + " / " + total + " 句";
      el("totalDurText").textContent = "总有效时长 " + totalDur.toFixed(1) + " 秒";
      el("progressFill").style.width = total > 0 ? Math.round((doneCount / total) * 100) + "%" : "0%";

      const dots = el("navDots");
      dots.innerHTML = "";
      for (let i = 0; i < total; i++) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "nav-dot" + (i === currentIdx ? " active" : "") + (state.clips[String(i)] ? " done" : "");
        b.textContent = String(i + 1);
        b.onclick = () => { if (!isRecording) { isEditing = false; currentIdx = i; renderUI(); } };
        dots.appendChild(b);
      }

      el("promptIndexLabel").textContent = "第 " + (currentIdx + 1) + " / " + total + " 句";
      const text = currentPromptText();
      el("promptText").textContent = text;
      el("promptEdit").value = text;
      el("promptText").style.display = isEditing ? "none" : "block";
      el("promptEdit").style.display = isEditing ? "block" : "none";
      el("btnToggleEdit").textContent = isEditing ? "保存字幕" : "编辑字幕";

      el("btnPrev").disabled = isRecording || currentIdx <= 0;
      el("btnNext").disabled = isRecording || currentIdx >= total - 1;

      const clip = state.clips[String(currentIdx)];
      el("btnDelete").disabled = isRecording || !clip;
      const qBox = el("qualityBox");
      if (clip) {
        qBox.classList.add("visible");
        const m = clip.metrics || {};
        const warns = (m.warnings || []).map((w) => WARNING_LABELS[w] || w);
        const badge = el("qualityBadge");
        if (warns.length === 0) {
          badge.className = "pill-ok";
          badge.textContent = "✓ 音频健康，可用于克隆";
        } else if (m.warnings?.includes("clipping") || m.warnings?.includes("too_quiet")) {
          badge.className = "pill-bad";
          badge.textContent = "⚠ 建议重录";
        } else {
          badge.className = "pill-warn";
          badge.textContent = "△ 轻度提示（可先试听）";
        }
        el("qualityWarnings").textContent = warns.join(" · ");
        el("qualityMetrics").innerHTML =
          "<span>时长: " + (m.durationSec ?? 0).toFixed(2) + "s</span>" +
          "<span>响度 RMS: " + (m.rmsDbfs ?? -99).toFixed(1) + " dBFS</span>" +
          "<span>峰值: " + (m.peakDbfs ?? -99).toFixed(1) + " dBFS</span>" +
          "<span>底噪估计: " + (m.noiseFloorDbfs ?? -99).toFixed(1) + " dBFS</span>";
        el("player").src = "/api/clips/" + currentIdx + "/audio?t=" + Date.now();
      } else {
        qBox.classList.remove("visible");
        el("player").removeAttribute("src");
      }

      const canFinish = doneCount > 0 && el("chkConsent").checked && !isRecording;
      el("btnFinish").disabled = !canFinish;
      el("btnFinish").textContent =
        doneCount > 0 ? "完成并保存（已录 " + doneCount + " / " + total + " 句）" : "完成并保存";

      const nextUnrec = state.prompts.findIndex((_, i) => i > currentIdx && !state.clips[String(i)]);
      const anyUnrec = nextUnrec >= 0 ? nextUnrec : state.prompts.findIndex((_, i) => !state.clips[String(i)]);
      const nextBar = el("nextPromptBar");
      if (clip && anyUnrec >= 0 && !isRecording) {
        nextBar.style.display = "flex";
        el("btnNextUnrecorded").textContent = "继续录第 " + (anyUnrec + 1) + " / " + total + " 句 →";
        el("btnNextUnrecorded").onclick = () => {
          isEditing = false;
          currentIdx = anyUnrec;
          renderUI();
        };
      } else {
        nextBar.style.display = "none";
      }
    }

    function drawIdleWave() {
      const canvas = el("wave");
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#2a3140";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, canvas.height / 2);
      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
      el("vuFill").style.width = "0%";
      el("dbReadout").textContent = "-∞ dB";
    }

    function drawLiveWave() {
      if (!isRecording || !analyserNode) return;
      const canvas = el("wave");
      const ctx = canvas.getContext("2d");
      const buf = new Float32Array(analyserNode.fftSize);
      analyserNode.getFloatTimeDomainData(buf);

      let sumSq = 0;
      let peak = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = buf[i];
        sumSq += v * v;
        const a = Math.abs(v);
        if (a > peak) peak = a;
      }
      const rms = Math.sqrt(sumSq / buf.length);
      const db = rms > 1e-6 ? 20 * Math.log10(rms) : -90;
      const pct = Math.max(0, Math.min(100, ((db + 55) / 55) * 100));
      const vu = el("vuFill");
      vu.style.width = pct.toFixed(0) + "%";
      vu.style.background = peak > 0.96 ? "#ef4444" : db < -38 ? "#f59e0b" : "#22c55e";
      el("dbReadout").textContent = db > -85 ? db.toFixed(1) + " dB" : "-∞ dB";
      const sec = ((performance.now() - recStartMs) / 1000).toFixed(1);
      el("recTimer").textContent = "录音中 " + sec + "s（按空格或点击按钮停止）";

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = peak > 0.96 ? "#ef4444" : "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      const step = Math.max(1, Math.floor(buf.length / canvas.width));
      for (let x = 0; x < canvas.width; x++) {
        const sample = buf[x * step] || 0;
        const y = (0.5 - sample * 0.45) * canvas.height;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      rafId = requestAnimationFrame(drawLiveWave);
    }

    async function uploadWav(idx, wavBytes, text) {
      setStatus("正在保存并质检第 " + (idx + 1) + " 句...");
      const resp = await fetch("/api/clips/" + idx, {
        method: "POST",
        headers: {
          "Content-Type": "audio/wav",
          "X-Recorder-Token": SESSION_TOKEN,
          "X-Clip-Text": encodeURIComponent(text),
        },
        body: wavBytes,
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "保存失败");
      }
      state.clips[String(idx)] = data.clip;
      state.prompts[idx] = data.clip.text;
      setStatus("第 " + (idx + 1) + " 句已保存（" + data.clip.metrics.durationSec.toFixed(2) + "s）");
      renderUI();
    }

    async function startRecording() {
      if (isRecording) return;
      if (isEditing) {
        state.prompts[currentIdx] = el("promptEdit").value.trim() || state.prompts[currentIdx];
        isEditing = false;
      }
      const denoise = el("chkDenoise").checked;
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: false,
            autoGainControl: false,
            noiseSuppression: denoise,
          },
        });
      } catch (err) {
        setStatus("无法访问麦克风：" + (err?.message || err));
        return;
      }

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      analyserNode = audioCtx.createAnalyser();
      analyserNode.fftSize = 1024;
      processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
      recordedChunks = [];
      processorNode.onaudioprocess = (ev) => {
        if (!isRecording) return;
        recordedChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };

      sourceNode.connect(analyserNode);
      analyserNode.connect(processorNode);
      processorNode.connect(audioCtx.destination);

      isRecording = true;
      recStartMs = performance.now();
      el("statusDot").classList.add("rec");
      el("btnRecord").classList.add("recording");
      el("btnRecord").textContent = "停止录音（空格）";
      renderUI();
      drawLiveWave();
    }

    async function stopRecording() {
      if (!isRecording) return;
      isRecording = false;
      if (rafId) cancelAnimationFrame(rafId);
      el("statusDot").classList.remove("rec");
      el("btnRecord").classList.remove("recording");
      el("btnRecord").textContent = "开始录音（空格）";
      el("recTimer").textContent = "正在编码 24 kHz WAV...";

      const srcSr = audioCtx ? audioCtx.sampleRate : 48000;
      try { processorNode?.disconnect(); } catch {}
      try { analyserNode?.disconnect(); } catch {}
      try { sourceNode?.disconnect(); } catch {}
      try { mediaStream?.getTracks().forEach((t) => t.stop()); } catch {}
      try { await audioCtx?.close(); } catch {}
      audioCtx = mediaStream = sourceNode = processorNode = analyserNode = null;

      let totalLen = 0;
      for (const c of recordedChunks) totalLen += c.length;
      const merged = new Float32Array(totalLen);
      let off = 0;
      for (const c of recordedChunks) {
        merged.set(c, off);
        off += c.length;
      }
      recordedChunks = [];

      drawIdleWave();
      el("recTimer").textContent = "待机（按空格键可快速开始/停止录音）";

      if (merged.length < srcSr * 0.25) {
        setStatus("录音过短（不足 0.25 秒），已忽略");
        renderUI();
        return;
      }

      try {
        const resampled = await resampleToTarget(merged, srcSr);
        const wavBytes = encodeWavPcm16(resampled, TARGET_SR);
        await uploadWav(currentIdx, wavBytes, currentPromptText());
        if (MODE === "studio" && currentIdx + 1 < state.prompts.length && !state.clips[String(currentIdx + 1)]) {
          currentIdx += 1;
          renderUI();
        }
      } catch (err) {
        setStatus("保存失败：" + (err?.message || err));
        renderUI();
      }
    }

    async function handleImportFile(file) {
      if (!file) return;
      setStatus("正在解码导入音频 " + file.name + " ...");
      try {
        const arrBuf = await file.arrayBuffer();
        const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
        const decoded = await decodeCtx.decodeAudioData(arrBuf.slice(0));
        await decodeCtx.close();
        const len = decoded.length;
        const mono = new Float32Array(len);
        const ch = decoded.numberOfChannels;
        for (let c = 0; c < ch; c++) {
          const data = decoded.getChannelData(c);
          for (let i = 0; i < len; i++) mono[i] += data[i] / ch;
        }
        const resampled = await resampleToTarget(mono, decoded.sampleRate);
        const wavBytes = encodeWavPcm16(resampled, TARGET_SR);
        await uploadWav(currentIdx, wavBytes, currentPromptText());
      } catch (err) {
        setStatus("导入音频失败：" + (err?.message || err));
      }
    }

    el("btnRecord").onclick = () => (isRecording ? stopRecording() : startRecording());
    el("btnPrev").onclick = () => { if (!isRecording && currentIdx > 0) { isEditing = false; currentIdx -= 1; renderUI(); } };
    el("btnNext").onclick = () => { if (!isRecording && currentIdx + 1 < state.prompts.length) { isEditing = false; currentIdx += 1; renderUI(); } };
    el("btnToggleEdit").onclick = async () => {
      if (!isEditing) {
        isEditing = true;
        renderUI();
        el("promptEdit").focus();
      } else {
        const newText = el("promptEdit").value.trim();
        if (newText) {
          state.prompts[currentIdx] = newText;
          if (state.clips[String(currentIdx)]) {
            const resp = await fetch("/api/clips/" + currentIdx + "/text", {
              method: "PATCH",
              headers: {
                "Content-Type": "application/json",
                "X-Recorder-Token": SESSION_TOKEN,
              },
              body: JSON.stringify({ text: newText }),
            });
            if (resp.ok) {
              const data = await resp.json();
              state.clips[String(currentIdx)] = data.clip;
            }
          }
        }
        isEditing = false;
        renderUI();
      }
    };

    el("btnDelete").onclick = async () => {
      if (isRecording) return;
      const resp = await fetch("/api/clips/" + currentIdx, {
        method: "DELETE",
        headers: { "X-Recorder-Token": SESSION_TOKEN },
      });
      if (resp.ok) {
        delete state.clips[String(currentIdx)];
        setStatus("已删除第 " + (currentIdx + 1) + " 句录音");
        renderUI();
      }
    };

    el("btnImport").onclick = () => el("fileInput").click();
    el("fileInput").onchange = (ev) => {
      const f = ev.target.files?.[0];
      ev.target.value = "";
      if (f) handleImportFile(f);
    };
    const dz = el("dropzone");
    dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
    dz.ondragleave = () => dz.classList.remove("dragover");
    dz.ondrop = (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      const f = e.dataTransfer?.files?.[0];
      if (f) handleImportFile(f);
    };

    el("chkConsent").onchange = renderUI;

    el("btnFinish").onclick = async () => {
      el("btnFinish").disabled = true;
      setStatus("正在汇总录音并关闭采集服务...");
      const resp = await fetch("/api/finish", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Recorder-Token": SESSION_TOKEN,
        },
        body: JSON.stringify({ consent: "self" }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus("保存失败：" + (data.error || "未知错误"));
        renderUI();
        return;
      }
      el("mainApp").style.display = "none";
      const banner = el("doneBanner");
      banner.classList.add("visible");
      el("doneDetail").textContent =
        "已保存 " + data.summary.recordedCount + " 段录音（总时长 " +
        data.summary.totalDurationSec.toFixed(1) + "s）到 " + data.summary.outDir;
      setTimeout(() => { try { window.close(); } catch {} }, 800);
    };

    el("btnCancel").onclick = async () => {
      await fetch("/api/cancel", {
        method: "POST",
        headers: { "X-Recorder-Token": SESSION_TOKEN },
      });
      el("mainApp").style.display = "none";
      const banner = el("doneBanner");
      banner.classList.add("visible");
      banner.querySelector("h2").textContent = "已取消本次采集";
      el("doneDetail").textContent = "本地录音服务已安全关闭，你可以关闭此窗口。";
      setTimeout(() => { try { window.close(); } catch {} }, 500);
    };

    window.addEventListener("keydown", (ev) => {
      if (ev.code === "Space" && document.activeElement?.tagName !== "TEXTAREA" && document.activeElement?.tagName !== "INPUT") {
        ev.preventDefault();
        if (isRecording) stopRecording();
        else startRecording();
      }
    });

    async function boot() {
      drawIdleWave();
      const resp = await fetch("/api/state");
      const data = await resp.json();
      state.prompts = data.prompts || [];
      state.clips = data.clips || {};
      const firstUnrecorded = state.prompts.findIndex((_, i) => !state.clips[String(i)]);
      currentIdx = firstUnrecorded >= 0 ? firstUnrecorded : 0;
      renderUI();
    }

    boot().catch((err) => setStatus("初始化失败：" + err));
  </script>
</body>
</html>`;
}
