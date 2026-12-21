// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Ephemeral localhost voice recorder (zero external npm deps, zero FFmpeg).
 *
 * Binds strictly to `127.0.0.1`, pops up a minimal browser app window for
 * 15-second reference recording (`clone` mode) or multi-sentence studio recording
 * (`studio` mode), validates acoustic health on uploaded 24 kHz PCM16 WAV clips,
 * and shuts down cleanly when the user clicks Finish or Cancel.
 */

import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, unlink, writeFile } from "node:fs/promises";
import http from "node:http";
import { join, resolve } from "node:path";

import { SUPPORTED_MODES, loadPrompts } from "./prompts.mjs";
import { renderRecorderHtml } from "./recorder_ui.mjs";
import { encodeWavPcm16 } from "./wav.mjs";

const MAX_UPLOAD_BYTES = 24 * 1024 * 1024; // 24 MiB safety cap per clip
const DEFAULT_SAMPLE_RATE = 24000;

function readAscii(view, offset, length) {
  let out = "";
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

/**
 * Decode a standard RIFF/WAVE PCM16 buffer into normalized mono `Float32Array` samples.
 *
 * @param {Uint8Array | Buffer} wavBytes
 * @returns {{ sampleRate: number, channels: number, pcm: Float32Array }}
 */
export function decodeWavPcm16(wavBytes) {
  const bytes =
    wavBytes instanceof Uint8Array
      ? wavBytes
      : new Uint8Array(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  if (bytes.byteLength < 44) {
    throw new Error(`WAV payload too small (${bytes.byteLength} bytes)`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readAscii(view, 0, 4) !== "RIFF" || readAscii(view, 8, 4) !== "WAVE") {
    throw new Error("Invalid WAV header: expected RIFF/WAVE");
  }

  let offset = 12;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= bytes.byteLength) {
    const chunkId = readAscii(view, offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const payloadStart = offset + 8;
    if (payloadStart + chunkSize > bytes.byteLength) {
      throw new Error(`Truncated WAV chunk '${chunkId}'`);
    }
    if (chunkId === "fmt ") {
      if (chunkSize < 16) throw new Error("Invalid WAV fmt chunk");
      audioFormat = view.getUint16(payloadStart, true);
      channels = view.getUint16(payloadStart + 2, true);
      sampleRate = view.getUint32(payloadStart + 4, true);
      bitsPerSample = view.getUint16(payloadStart + 14, true);
    } else if (chunkId === "data") {
      dataOffset = payloadStart;
      dataSize = chunkSize;
      break;
    }
    offset = payloadStart + chunkSize + (chunkSize % 2);
  }

  if (audioFormat !== 1 || bitsPerSample !== 16 || channels < 1 || sampleRate <= 0) {
    throw new Error(
      `Unsupported WAV format (format=${audioFormat}, bits=${bitsPerSample}, ch=${channels}, sr=${sampleRate}); expected PCM16`,
    );
  }
  if (dataOffset < 0) {
    throw new Error("WAV file missing data chunk");
  }

  const frameSize = channels * 2;
  const numFrames = Math.floor(dataSize / frameSize);
  const pcm = new Float32Array(numFrames);
  for (let i = 0; i < numFrames; i += 1) {
    let sum = 0;
    for (let c = 0; c < channels; c += 1) {
      const sample = view.getInt16(dataOffset + i * frameSize + c * 2, true);
      sum += sample / 32768;
    }
    pcm[i] = sum / channels;
  }

  return { sampleRate, channels, pcm };
}

/**
 * Compute lightweight pure-JS acoustic health metrics for a recorded PCM16 WAV clip.
 *
 * @param {Uint8Array | Buffer} wavBytes
 * @returns {{
 *   sampleRate: number,
 *   numSamples: number,
 *   durationSec: number,
 *   rms: number,
 *   rmsDbfs: number,
 *   peak: number,
 *   peakDbfs: number,
 *   clipRatio: number,
 *   noiseFloorDbfs: number,
 *   snrDb: number,
 *   passed: boolean,
 *   warnings: string[],
 * }}
 */
export function analyzeWavPcm16(wavBytes) {
  const { sampleRate, pcm } = decodeWavPcm16(wavBytes);
  const numSamples = pcm.length;
  const durationSec = sampleRate > 0 ? numSamples / sampleRate : 0;

  let sumSq = 0;
  let peak = 0;
  let clipped = 0;
  for (let i = 0; i < numSamples; i += 1) {
    const v = pcm[i];
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (a >= 0.995) clipped += 1;
  }
  const rms = numSamples > 0 ? Math.sqrt(sumSq / numSamples) : 0;
  const clipRatio = numSamples > 0 ? clipped / numSamples : 0;
  const rmsDbfs = rms > 1e-7 ? 20 * Math.log10(rms) : -120;
  const peakDbfs = peak > 1e-7 ? 20 * Math.log10(peak) : -120;

  // Estimate noise floor from the 5th percentile of 50 ms frame RMS energies.
  const frameLen = Math.max(1, Math.round(sampleRate * 0.05));
  const frameDbs = [];
  for (let start = 0; start + frameLen <= numSamples; start += frameLen) {
    let fSq = 0;
    for (let j = 0; j < frameLen; j += 1) {
      const s = pcm[start + j];
      fSq += s * s;
    }
    const fRms = Math.sqrt(fSq / frameLen);
    frameDbs.push(fRms > 1e-7 ? 20 * Math.log10(fRms) : -120);
  }
  frameDbs.sort((a, b) => a - b);
  const p05Idx = frameDbs.length > 0 ? Math.floor(frameDbs.length * 0.05) : 0;
  const noiseFloorDbfs = frameDbs.length > 0 ? frameDbs[p05Idx] : -120;
  const snrDb = rmsDbfs - noiseFloorDbfs;

  /** @type {string[]} */
  const warnings = [];
  if (durationSec < 2.0) warnings.push("too_short");
  if (durationSec > 20.0) warnings.push("too_long");
  if (rmsDbfs < -36.0) warnings.push("too_quiet");
  if (clipRatio > 0.005) warnings.push("clipping");
  if (noiseFloorDbfs > -32.0 && snrDb < 12.0) warnings.push("high_noise_floor");

  return {
    sampleRate,
    numSamples,
    durationSec: Number(durationSec.toFixed(4)),
    rms: Number(rms.toFixed(6)),
    rmsDbfs: Number(rmsDbfs.toFixed(2)),
    peak: Number(peak.toFixed(6)),
    peakDbfs: Number(peakDbfs.toFixed(2)),
    clipRatio: Number(clipRatio.toFixed(6)),
    noiseFloorDbfs: Number(noiseFloorDbfs.toFixed(2)),
    snrDb: Number(snrDb.toFixed(2)),
    passed: warnings.length === 0,
    warnings,
  };
}

/**
 * Trim excessive leading/trailing silence (> padSec) from a mono PCM array.
 *
 * @param {Float32Array} pcm
 * @param {number} sampleRate
 * @param {{ threshold?: number, padSec?: number }} [opts]
 * @returns {Float32Array}
 */
function trimEdgeSilence(pcm, sampleRate, { threshold = 0.008, padSec = 0.08 } = {}) {
  if (pcm.length === 0) return pcm;
  const pad = Math.round(sampleRate * padSec);
  let first = 0;
  while (first < pcm.length && Math.abs(pcm[first]) < threshold) first += 1;
  if (first >= pcm.length) return pcm;
  let last = pcm.length - 1;
  while (last > first && Math.abs(pcm[last]) < threshold) last -= 1;
  const start = Math.max(0, first - pad);
  const end = Math.min(pcm.length, last + pad + 1);
  return pcm.subarray(start, end);
}

/**
 * Concatenate multiple PCM16 WAV clips (at the same sample rate) with short silence gaps.
 *
 * @param {Array<Uint8Array | Buffer>} wavBuffers
 * @param {{ sampleRate?: number, gapSec?: number, trimSilence?: boolean }} [opts]
 * @returns {Uint8Array}
 */
export function mergeWavPcm16Clips(
  wavBuffers,
  { sampleRate = DEFAULT_SAMPLE_RATE, gapSec = 0.25, trimSilence = true } = {},
) {
  if (!Array.isArray(wavBuffers) || wavBuffers.length === 0) {
    throw new Error("mergeWavPcm16Clips requires at least one WAV buffer");
  }
  const segments = wavBuffers.map((buf) => {
    const decoded = decodeWavPcm16(buf);
    if (decoded.sampleRate !== sampleRate) {
      throw new Error(
        `Sample rate mismatch during merge: expected ${sampleRate} Hz, got ${decoded.sampleRate} Hz`,
      );
    }
    return trimSilence ? trimEdgeSilence(decoded.pcm, sampleRate) : decoded.pcm;
  });

  const gapSamples = Math.max(0, Math.round(sampleRate * gapSec));
  let totalSamples = 0;
  for (let i = 0; i < segments.length; i += 1) {
    totalSamples += segments[i].length;
    if (i + 1 < segments.length) totalSamples += gapSamples;
  }

  const merged = new Float32Array(totalSamples);
  let offset = 0;
  for (let i = 0; i < segments.length; i += 1) {
    merged.set(segments[i], offset);
    offset += segments[i].length;
    if (i + 1 < segments.length) offset += gapSamples;
  }
  return encodeWavPcm16(merged, sampleRate);
}

function stemForIndex(index) {
  return String(index + 1).padStart(4, "0");
}

function readRequestBody(req, maxBytes = MAX_UPLOAD_BYTES) {
  return new Promise((resolvePromise, rejectPromise) => {
    const chunks = [];
    let total = 0;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        rejectPromise(new Error(`Payload exceeds limit (${maxBytes} bytes)`));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolvePromise(Buffer.concat(chunks)));
    req.on("error", rejectPromise);
  });
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

/**
 * Best-effort popup of a minimal app-style browser window (falls back to default browser).
 *
 * @param {string} url
 */
export function openRecorderWindow(url) {
  try {
    if (process.platform === "win32") {
      const candidates = [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
      ];
      const browserBin = candidates.find((p) => existsSync(p));
      if (browserBin) {
        const child = spawn(browserBin, [`--app=${url}`, "--window-size=740,860"], {
          detached: true,
          stdio: "ignore",
        });
        child.unref();
        return;
      }
      const child = spawn("cmd.exe", ["/c", "start", "", url], {
        detached: true,
        stdio: "ignore",
      });
      child.unref();
      return;
    }

    if (process.platform === "darwin") {
      const child = spawn("open", [url], { detached: true, stdio: "ignore" });
      child.unref();
      return;
    }

    const child = spawn("xdg-open", [url], { detached: true, stdio: "ignore" });
    child.unref();
  } catch {
    // Non-fatal: caller prints the URL to stderr/stdout so the user can open it manually.
  }
}

/**
 * Launch the ephemeral local recording HTTP server.
 *
 * @param {{
 *   outDir: string,
 *   speaker?: string,
 *   mode?: "clone" | "studio",
 *   preset?: string,
 *   promptsFile?: string,
 *   port?: number,
 *   sampleRate?: number,
 *   openBrowser?: boolean,
 *   timeoutSec?: number,
 * }} options
 */
export async function startRecorderSession(options) {
  const outDir = resolve(options.outDir);
  const speaker = (options.speaker || "my_voice").trim();
  if (!speaker) throw new Error("speaker must be non-empty");

  const mode = (options.mode || "clone").trim().toLowerCase();
  if (!SUPPORTED_MODES.includes(mode)) {
    throw new Error(`Unsupported --mode '${options.mode}'; expected ${SUPPORTED_MODES.join("|")}`);
  }

  const sampleRate = options.sampleRate ?? DEFAULT_SAMPLE_RATE;
  const port = options.port ?? 0;
  const openBrowser = options.openBrowser !== false;
  const timeoutSec = options.timeoutSec ?? 0;

  await mkdir(outDir, { recursive: true });
  const { preset, prompts } = await loadPrompts({
    mode,
    preset: options.preset,
    promptsFile: options.promptsFile,
  });

  /** @type {Record<string, { index: number, stem: string, wavPath: string, txtPath: string, text: string, metrics: ReturnType<typeof analyzeWavPcm16> }>} */
  const clips = {};

  // Resume support: scan outDir for already-recorded 0001.wav / 0001.txt pairs.
  for (let i = 0; i < prompts.length; i += 1) {
    const stem = stemForIndex(i);
    const wavPath = join(outDir, `${stem}.wav`);
    const txtPath = join(outDir, `${stem}.txt`);
    if (existsSync(wavPath)) {
      try {
        const wavBytes = await readFile(wavPath);
        const metrics = analyzeWavPcm16(wavBytes);
        let text = prompts[i];
        if (existsSync(txtPath)) {
          const savedTxt = (await readFile(txtPath, "utf8")).trim();
          if (savedTxt) {
            text = savedTxt;
            prompts[i] = savedTxt;
          }
        }
        clips[String(i)] = { index: i, stem, wavPath, txtPath, text, metrics };
      } catch {
        // Ignore corrupted partial file on resume.
      }
    }
  }

  const token = randomBytes(16).toString("hex");
  const html = renderRecorderHtml({ token, speaker, mode, sampleRate });

  let resolveDone;
  const donePromise = new Promise((r) => {
    resolveDone = r;
  });
  let settled = false;
  let closed = false;
  let timeoutHandle = null;

  function settle(result) {
    if (!settled) {
      settled = true;
      resolveDone(result);
    }
  }

  const server = http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
      const pathname = reqUrl.pathname;
      const method = (req.method || "GET").toUpperCase();

      if (method === "GET" && pathname === "/") {
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
        });
        res.end(html);
        return;
      }

      if (method === "GET" && pathname === "/api/state") {
        sendJson(res, 200, {
          ok: true,
          speaker,
          mode,
          preset,
          sampleRate,
          prompts,
          clips,
        });
        return;
      }

      const audioMatch = pathname.match(/^\/api\/clips\/(\d+)\/audio$/);
      if (method === "GET" && audioMatch) {
        const idx = Number.parseInt(audioMatch[1], 10);
        const clip = clips[String(idx)];
        if (!clip || !existsSync(clip.wavPath)) {
          sendJson(res, 404, { ok: false, error: "Clip not found" });
          return;
        }
        const bytes = await readFile(clip.wavPath);
        res.writeHead(200, {
          "Content-Type": "audio/wav",
          "Content-Length": bytes.byteLength,
          "Cache-Control": "no-store",
        });
        res.end(bytes);
        return;
      }

      // All mutating routes require the per-session random CSRF token.
      const providedToken = req.headers["x-recorder-token"];
      if (providedToken !== token) {
        sendJson(res, 403, { ok: false, error: "Invalid or missing X-Recorder-Token" });
        return;
      }

      const clipMatch = pathname.match(/^\/api\/clips\/(\d+)$/);
      if (method === "POST" && clipMatch) {
        const idx = Number.parseInt(clipMatch[1], 10);
        if (!Number.isInteger(idx) || idx < 0 || idx >= prompts.length) {
          sendJson(res, 400, { ok: false, error: `Invalid clip index ${idx}` });
          return;
        }
        const wavBytes = await readRequestBody(req);
        const metrics = analyzeWavPcm16(wavBytes);
        if (metrics.sampleRate !== sampleRate) {
          sendJson(res, 400, {
            ok: false,
            error: `Expected ${sampleRate} Hz WAV, got ${metrics.sampleRate} Hz`,
          });
          return;
        }
        const rawHeaderText = req.headers["x-clip-text"];
        const text =
          typeof rawHeaderText === "string" && rawHeaderText.length > 0
            ? decodeURIComponent(rawHeaderText).trim()
            : prompts[idx];

        const stem = stemForIndex(idx);
        const wavPath = join(outDir, `${stem}.wav`);
        const txtPath = join(outDir, `${stem}.txt`);
        await writeFile(wavPath, wavBytes);
        await writeFile(txtPath, `${text}\n`, "utf8");
        prompts[idx] = text;

        const clip = { index: idx, stem, wavPath, txtPath, text, metrics };
        clips[String(idx)] = clip;
        sendJson(res, 200, { ok: true, clip });
        return;
      }

      const textMatch = pathname.match(/^\/api\/clips\/(\d+)\/text$/);
      if (method === "PATCH" && textMatch) {
        const idx = Number.parseInt(textMatch[1], 10);
        const clip = clips[String(idx)];
        if (!clip) {
          sendJson(res, 404, { ok: false, error: "Clip not found" });
          return;
        }
        const raw = await readRequestBody(req, 64 * 1024);
        const parsed = JSON.parse(raw.toString("utf8"));
        const newText = String(parsed?.text || "").trim();
        if (!newText) {
          sendJson(res, 400, { ok: false, error: "text must be non-empty" });
          return;
        }
        await writeFile(clip.txtPath, `${newText}\n`, "utf8");
        clip.text = newText;
        prompts[idx] = newText;
        sendJson(res, 200, { ok: true, clip });
        return;
      }

      if (method === "DELETE" && clipMatch) {
        const idx = Number.parseInt(clipMatch[1], 10);
        const clip = clips[String(idx)];
        if (clip) {
          await unlink(clip.wavPath).catch(() => {});
          await unlink(clip.txtPath).catch(() => {});
          delete clips[String(idx)];
        }
        sendJson(res, 200, { ok: true });
        return;
      }

      if (method === "POST" && pathname === "/api/finish") {
        const raw = await readRequestBody(req, 64 * 1024);
        let consent = "self";
        if (raw.byteLength > 0) {
          const parsed = JSON.parse(raw.toString("utf8"));
          if (parsed?.consent === "licensed_actor" || parsed?.consent === "self") {
            consent = parsed.consent;
          }
        }

        const orderedClips = Object.values(clips).sort((a, b) => a.index - b.index);
        if (orderedClips.length === 0) {
          sendJson(res, 400, { ok: false, error: "At least one recorded clip is required" });
          return;
        }

        const totalDurationSec = Number(
          orderedClips.reduce((acc, c) => acc + c.metrics.durationSec, 0).toFixed(3),
        );

        let referenceAudio = orderedClips[0].wavPath;
        let referenceText = orderedClips[0].text;

        if (mode === "clone") {
          const wavBufs = await Promise.all(orderedClips.map((c) => readFile(c.wavPath)));
          const mergedWav =
            wavBufs.length === 1
              ? wavBufs[0]
              : mergeWavPcm16Clips(wavBufs, { sampleRate, gapSec: 0.25, trimSilence: true });
          const mergedWavPath = join(outDir, "reference_merged.wav");
          const mergedTxtPath = join(outDir, "reference_merged.txt");
          const mergedText = orderedClips.map((c) => c.text).join(" ");
          await writeFile(mergedWavPath, mergedWav);
          await writeFile(mergedTxtPath, `${mergedText}\n`, "utf8");
          referenceAudio = mergedWavPath;
          referenceText = mergedText;
        }

        const summary = {
          command: "record",
          cancelled: false,
          speaker,
          mode,
          preset,
          consent,
          sampleRate,
          outDir,
          recordedCount: orderedClips.length,
          totalPrompts: prompts.length,
          totalDurationSec,
          referenceAudio,
          referenceText,
          clips: orderedClips.map((c) => ({
            index: c.index,
            stem: c.stem,
            wavPath: c.wavPath,
            txtPath: c.txtPath,
            text: c.text,
            durationSec: c.metrics.durationSec,
            rmsDbfs: c.metrics.rmsDbfs,
            peakDbfs: c.metrics.peakDbfs,
            warnings: c.metrics.warnings,
          })),
        };

        await writeFile(
          join(outDir, "recording_session.json"),
          `${JSON.stringify(summary, null, 2)}\n`,
          "utf8",
        );

        sendJson(res, 200, { ok: true, summary });
        settle(summary);
        setImmediate(() => {
          close();
        });
        return;
      }

      if (method === "POST" && pathname === "/api/cancel") {
        sendJson(res, 200, { ok: true });
        const summary = {
          command: "record",
          cancelled: true,
          speaker,
          mode,
          preset,
          sampleRate,
          outDir,
          recordedCount: Object.keys(clips).length,
          totalPrompts: prompts.length,
        };
        settle(summary);
        setImmediate(() => {
          close();
        });
        return;
      }

      sendJson(res, 404, { ok: false, error: "Not found" });
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      sendJson(res, 400, { ok: false, error: msg });
    }
  });

  await new Promise((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(port, "127.0.0.1", () => {
      server.off("error", rejectListen);
      resolveListen();
    });
  });

  const addr = server.address();
  const actualPort = typeof addr === "object" && addr ? addr.port : port;
  const url = `http://127.0.0.1:${actualPort}/`;

  async function close() {
    if (closed) return;
    closed = true;
    if (timeoutHandle) {
      clearTimeout(timeoutHandle);
      timeoutHandle = null;
    }
    if (typeof server.closeAllConnections === "function") {
      server.closeAllConnections();
    }
    await new Promise((r) => server.close(() => r()));
    settle({
      command: "record",
      cancelled: true,
      speaker,
      mode,
      preset,
      sampleRate,
      outDir,
      recordedCount: Object.keys(clips).length,
      totalPrompts: prompts.length,
    });
  }

  if (timeoutSec > 0) {
    timeoutHandle = setTimeout(() => {
      close();
    }, timeoutSec * 1000);
    timeoutHandle.unref?.();
  }

  if (openBrowser) {
    openRecorderWindow(url);
  }

  return {
    url,
    port: actualPort,
    token,
    outDir,
    waitForDone: () => donePromise,
    close,
  };
}
