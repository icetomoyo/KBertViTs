// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { runCli } from "../cli.mjs";
import {
  analyzeWavPcm16,
  decodeWavPcm16,
  encodeWavPcm16,
  loadPrompts,
  mergeWavPcm16Clips,
  startRecorderSession,
} from "../src/index.mjs";

function makeSineWav(durationSec, { sampleRate = 24000, amplitude = 0.25, freq = 220 } = {}) {
  const n = Math.round(durationSec * sampleRate);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    // 100 ms quiet padding at start/end so noise floor estimate sees quiet frames
    if (i < sampleRate * 0.1 || i > n - sampleRate * 0.1) {
      pcm[i] = 0.0005 * Math.sin((2 * Math.PI * 60 * i) / sampleRate);
    } else {
      pcm[i] = amplitude * Math.sin((2 * Math.PI * freq * i) / sampleRate);
    }
  }
  return encodeWavPcm16(pcm, sampleRate);
}

test("analyzeWavPcm16 reports clean vs clipped/quiet/short clips accurately", () => {
  const clean = makeSineWav(3.0, { amplitude: 0.22 });
  const mClean = analyzeWavPcm16(clean);
  assert.equal(mClean.sampleRate, 24000);
  assert.equal(mClean.passed, true);
  assert.deepEqual(mClean.warnings, []);
  assert.ok(mClean.durationSec >= 2.99 && mClean.durationSec <= 3.01);

  const shortClip = makeSineWav(0.8, { amplitude: 0.22 });
  assert.ok(analyzeWavPcm16(shortClip).warnings.includes("too_short"));

  const quietClip = makeSineWav(3.0, { amplitude: 0.003 });
  assert.ok(analyzeWavPcm16(quietClip).warnings.includes("too_quiet"));

  const clipped = makeSineWav(3.0, { amplitude: 1.5 });
  assert.ok(analyzeWavPcm16(clipped).warnings.includes("clipping"));
});

test("mergeWavPcm16Clips concatenates clips with clean silence gaps", () => {
  const w1 = makeSineWav(2.0, { amplitude: 0.2 });
  const w2 = makeSineWav(2.5, { amplitude: 0.2, freq: 330 });
  const merged = mergeWavPcm16Clips([w1, w2], { sampleRate: 24000, gapSec: 0.25, trimSilence: false });
  const decoded = decodeWavPcm16(merged);
  assert.equal(decoded.sampleRate, 24000);
  const expectedSamples = Math.round((2.0 + 2.5 + 0.25) * 24000);
  assert.equal(decoded.pcm.length, expectedSamples);
});

test("loadPrompts supports built-in presets and custom txt/jsonl files", async () => {
  const cloneSet = await loadPrompts({ mode: "clone" });
  assert.equal(cloneSet.preset, "clone");
  assert.equal(cloneSet.prompts.length, 3);

  const stdSet = await loadPrompts({ mode: "studio", preset: "standard" });
  assert.equal(stdSet.preset, "standard");
  assert.equal(stdSet.prompts.length, 60);

  const dir = await mkdtemp(join(tmpdir(), "kbertvits-prompts-"));
  try {
    const txtFile = join(dir, "custom.txt");
    await writeFile(txtFile, "# comment\n你好世界\n\nHello world\n", "utf8");
    const fromTxt = await loadPrompts({ promptsFile: txtFile });
    assert.deepEqual(fromTxt.prompts, ["你好世界", "Hello world"]);

    const jsonlFile = join(dir, "custom.jsonl");
    await writeFile(jsonlFile, '{"text":"第一句"}\n{"text":"Second line"}\n', "utf8");
    const fromJsonl = await loadPrompts({ promptsFile: jsonlFile });
    assert.deepEqual(fromJsonl.prompts, ["第一句", "Second line"]);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("startRecorderSession enforces CSRF token, persists clips, merges clone ref, and resumes", async () => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-rec-"));
  let session = null;
  let resumed = null;
  try {
    session = await startRecorderSession({
      outDir: dir,
      speaker: "alice_test",
      mode: "clone",
      openBrowser: false,
    });

    // HTML page serves offline
    const htmlResp = await fetch(session.url);
    assert.equal(htmlResp.status, 200);
    const htmlText = await htmlResp.text();
    assert.ok(htmlText.includes("KBertViTs 声音采集小窗"));

    // Reject upload without valid token
    const wav1 = makeSineWav(3.0, { amplitude: 0.25 });
    const unauthResp = await fetch(`${session.url}api/clips/0`, {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: wav1,
    });
    assert.equal(unauthResp.status, 403);

    // Upload clip 0 and clip 1 with valid token
    const up0 = await fetch(`${session.url}api/clips/0`, {
      method: "POST",
      headers: {
        "Content-Type": "audio/wav",
        "X-Recorder-Token": session.token,
        "X-Clip-Text": encodeURIComponent("你好，第一句测试录音。"),
      },
      body: wav1,
    });
    assert.equal(up0.status, 200);
    const up0Json = await up0.json();
    assert.equal(up0Json.ok, true);
    assert.equal(up0Json.clip.metrics.passed, true);

    const wav2 = makeSineWav(3.5, { amplitude: 0.22, freq: 300 });
    const up1 = await fetch(`${session.url}api/clips/1`, {
      method: "POST",
      headers: {
        "Content-Type": "audio/wav",
        "X-Recorder-Token": session.token,
        "X-Clip-Text": encodeURIComponent("第二句测试录音，清晰自然。"),
      },
      body: wav2,
    });
    assert.equal(up1.status, 200);

    // Playback endpoint returns WAV bytes
    const playResp = await fetch(`${session.url}api/clips/0/audio`);
    assert.equal(playResp.status, 200);
    assert.equal((await playResp.arrayBuffer()).byteLength, wav1.byteLength);

    // Edit transcript via PATCH
    const patchResp = await fetch(`${session.url}api/clips/0/text`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "X-Recorder-Token": session.token,
      },
      body: JSON.stringify({ text: "你好，修订后的第一句。" }),
    });
    assert.equal(patchResp.status, 200);

    // Finish session
    const finResp = await fetch(`${session.url}api/finish`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Recorder-Token": session.token,
      },
      body: JSON.stringify({ consent: "self" }),
    });
    assert.equal(finResp.status, 200);
    const summary = await session.waitForDone();
    await session.close();
    session = null;

    assert.equal(summary.cancelled, false);
    assert.equal(summary.recordedCount, 2);
    assert.equal(summary.consent, "self");
    assert.ok(existsSync(join(dir, "0001.wav")));
    assert.ok(existsSync(join(dir, "0001.txt")));
    assert.ok(existsSync(join(dir, "reference_merged.wav")));
    assert.ok(existsSync(join(dir, "reference_merged.txt")));
    assert.ok(existsSync(join(dir, "recording_session.json")));

    const mergedTxt = (await readFile(join(dir, "reference_merged.txt"), "utf8")).trim();
    assert.equal(mergedTxt, "你好，修订后的第一句。 第二句测试录音，清晰自然。");

    // Verify resume picks up existing 2 clips automatically
    resumed = await startRecorderSession({
      outDir: dir,
      speaker: "alice_test",
      mode: "clone",
      openBrowser: false,
    });
    const stateResp = await fetch(`${resumed.url}api/state`);
    const stateJson = await stateResp.json();
    assert.equal(Object.keys(stateJson.clips).length, 2);
    assert.equal(stateJson.clips["0"].text, "你好，修订后的第一句。");

    // Delete clip 1 and cancel
    const delResp = await fetch(`${resumed.url}api/clips/1`, {
      method: "DELETE",
      headers: { "X-Recorder-Token": resumed.token },
    });
    assert.equal(delResp.status, 200);
    assert.equal(existsSync(join(dir, "0002.wav")), false);

    await fetch(`${resumed.url}api/cancel`, {
      method: "POST",
      headers: { "X-Recorder-Token": resumed.token },
    });
    const cancelSummary = await resumed.waitForDone();
    assert.equal(cancelSummary.cancelled, true);
  } finally {
    if (session) await session.close();
    if (resumed) await resumed.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test("CLI record --help prints usage and returns 0", async () => {
  let stdout = "";
  let stderr = "";
  const code = await runCli(["record", "--help"], {
    stdout: { write: (s) => { stdout += s; } },
    stderr: { write: (s) => { stderr += s; } },
  });
  assert.equal(code, 0);
  assert.equal(stderr, "");
  assert.ok(stdout.includes("record options:"));
});
