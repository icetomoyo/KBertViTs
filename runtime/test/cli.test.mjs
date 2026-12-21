// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { writeMiniModelDir } from "./helpers/mini-onnx.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const CLI_SCRIPT = resolve(__dirname, "..", "cli.mjs");

function runCliSubprocess(args) {
  return spawnSync(process.execPath, [CLI_SCRIPT, ...args], {
    encoding: "utf8",
    timeout: 30000,
  });
}

function readAscii(bytes, start, len) {
  return String.fromCharCode(...bytes.slice(start, start + len));
}

function assertValidWav(bytes, expectedSampleRate) {
  assert.ok(bytes.byteLength >= 44, `WAV too short: ${bytes.byteLength} bytes`);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(readAscii(bytes, 0, 4), "RIFF");
  assert.equal(view.getUint32(4, true), bytes.byteLength - 8);
  assert.equal(readAscii(bytes, 8, 4), "WAVE");
  assert.equal(readAscii(bytes, 12, 4), "fmt ");
  assert.equal(view.getUint32(16, true), 16);
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // mono
  assert.equal(view.getUint32(24, true), expectedSampleRate);
  assert.equal(view.getUint16(34, true), 16); // bitsPerSample
  assert.equal(readAscii(bytes, 36, 4), "data");
  const dataSize = view.getUint32(40, true);
  assert.equal(bytes.byteLength, 44 + dataSize);
  assert.equal(dataSize % 2, 0);
  return dataSize / 2;
}

test("Seam 5 (CLI): synth and bench subcommands run against zero-Python ONNX fixture dir", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-cli-"));
  t.after(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  const modelDir = join(dir, "model");
  await writeMiniModelDir(modelDir, {
    includeBert: true,
    sampleRate: 24000,
    hopLength: 16,
    bertChannels: 8,
    speakerChannels: 16,
  });

  // 1. synth --json (single-shot)
  const outWav = join(dir, "nested", "out.wav");
  const synthRun = runCliSubprocess([
    "synth",
    "--model-dir",
    modelDir,
    "--text",
    "你好，帮我把 API v0.1.39 的 PR 合并一下。",
    "--voice",
    "narrator",
    "--provider",
    "cpu",
    "--length-scale",
    "1.0",
    "--noise-scale",
    "0",
    "--noise-scale-w",
    "0",
    "--sdp-ratio",
    "0",
    "--out",
    outWav,
    "--json",
  ]);
  assert.equal(synthRun.status, 0, `synth failed: ${synthRun.stderr}`);

  const synthJson = JSON.parse(synthRun.stdout);
  assert.equal(synthJson.command, "synth");
  assert.equal(synthJson.out, outWav);
  assert.equal(synthJson.sampleRate, 24000);
  assert.equal(synthJson.voice, "narrator");
  assert.ok(synthJson.durationSec > 0);
  assert.ok(Number.isFinite(synthJson.inferSec) && synthJson.inferSec >= 0);
  assert.ok(Number.isFinite(synthJson.rtf) && synthJson.rtf >= 0);

  const fileStat = await stat(outWav);
  assert.equal(synthJson.wavBytes, fileStat.size);
  const wavBytes = new Uint8Array(await readFile(outWav));
  const numSamples = assertValidWav(wavBytes, 24000);
  assert.ok(numSamples > 0);
  assert.ok(Math.abs(synthJson.durationSec - numSamples / 24000) < 1e-6);

  // 2. synth --stream --json (clause streaming concatenation)
  const streamWav = join(dir, "stream.wav");
  const streamRun = runCliSubprocess([
    "synth",
    "--model-dir",
    modelDir,
    "--text",
    "第一句你好。第二句测试流式输出！",
    "--stream",
    "--out",
    streamWav,
    "--json",
  ]);
  assert.equal(streamRun.status, 0, `synth --stream failed: ${streamRun.stderr}`);

  const streamJson = JSON.parse(streamRun.stdout);
  assert.equal(streamJson.command, "synth");
  assert.equal(streamJson.voice, "default");
  assert.equal(streamJson.sampleRate, 24000);
  assert.equal(streamJson.stream, true);
  const streamBytes = new Uint8Array(await readFile(streamWav));
  assert.equal(streamJson.wavBytes, streamBytes.byteLength);
  const streamSamples = assertValidWav(streamBytes, 24000);
  assert.ok(streamSamples > 0);

  // 3. bench --json
  const benchRun = runCliSubprocess([
    "bench",
    "--model-dir",
    modelDir,
    "--runs",
    "3",
    "--warmup",
    "1",
    "--json",
  ]);
  assert.equal(benchRun.status, 0, `bench failed: ${benchRun.stderr}`);

  const benchJson = JSON.parse(benchRun.stdout);
  assert.equal(benchJson.command, "bench");
  assert.equal(benchJson.runs, 3);
  assert.equal(benchJson.warmup, 1);
  assert.equal(benchJson.sampleRate, 24000);
  assert.ok(Number.isFinite(benchJson.meanInferSec) && benchJson.meanInferSec >= 0);
  assert.ok(Number.isFinite(benchJson.p95InferSec) && benchJson.p95InferSec >= 0);
  assert.ok(benchJson.audioSeconds > 0);
  assert.ok(Number.isFinite(benchJson.rtf) && benchJson.rtf >= 0);
  assert.ok(Number.isFinite(benchJson.peakRssMb) && benchJson.peakRssMb > 0);

  // 4. Unknown voice exits non-zero cleanly
  const badVoiceRun = runCliSubprocess([
    "synth",
    "--model-dir",
    modelDir,
    "--text",
    "你好",
    "--voice",
    "nonexistent_voice",
    "--out",
    join(dir, "bad.wav"),
  ]);
  assert.notEqual(badVoiceRun.status, 0);
  assert.match(badVoiceRun.stderr, /voice/i);

  // 5. Direct runCli() export works cleanly for human output and closes sessions
  const { runCli } = await import("../cli.mjs");
  let captured = "";
  const directOut = join(dir, "direct.wav");
  const exitCode = await runCli(
    ["synth", "--model-dir", modelDir, "--text", "你好", "--out", directOut],
    {
      stdout: { write: (s) => { captured += s; } },
      stderr: { write: () => {} },
    },
  );
  assert.equal(exitCode, 0);
  assert.match(captured, /WAV|synth/i);
  const directBytes = new Uint8Array(await readFile(directOut));
  assertValidWav(directBytes, 24000);

  let benchHuman = "";
  const benchHumanCode = await runCli(
    ["bench", "--model-dir", modelDir, "--runs", "2", "--warmup", "0"],
    {
      stdout: { write: (s) => { benchHuman += s; } },
      stderr: { write: () => {} },
    },
  );
  assert.equal(benchHumanCode, 0);
  assert.match(benchHuman, /RTF=/);
});

test("Seam 5 (CLI): --help exits 0 and invalid arguments return non-zero with stderr message", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-cli-err-"));
  t.after(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  const helpRun = runCliSubprocess(["--help"]);
  assert.equal(helpRun.status, 0);
  assert.match(helpRun.stdout, /synth/);
  assert.match(helpRun.stdout, /bench/);
  assert.match(helpRun.stdout, /--device-id/);
  assert.match(helpRun.stdout, /auto\|cpu\|dml\|cuda\|coreml/);

  // Valid cross-platform provider flags (--provider auto / cuda / coreml + --device-id)
  const modelDir = join(dir, "model");
  await writeMiniModelDir(modelDir, {
    includeBert: true,
    sampleRate: 24000,
    hopLength: 16,
    bertChannels: 8,
    speakerChannels: 16,
  });
  const autoBench = runCliSubprocess([
    "bench",
    "--model-dir",
    modelDir,
    "--provider",
    "auto",
    "--device-id",
    "0",
    "--runs",
    "1",
    "--warmup",
    "0",
    "--json",
  ]);
  assert.equal(autoBench.status, 0, `bench --provider auto failed: ${autoBench.stderr}`);
  const autoJson = JSON.parse(autoBench.stdout);
  assert.ok(["dml", "cuda", "coreml", "cpu"].includes(autoJson.provider));
  assert.ok(autoJson.deviceId === null || Number.isInteger(autoJson.deviceId));

  const badCases = [
    ["unknown-cmd"],
    ["synth", "--model-dir", dir, "--text", "你好"], // missing --out
    ["synth", "--model-dir", dir, "--out", join(dir, "a.wav")], // missing --text
    ["synth", "--text", "你好", "--out", join(dir, "a.wav")], // missing --model-dir
    ["bench"], // missing --model-dir
    ["bench", "--model-dir", dir, "--runs", "0"], // invalid runs
    ["bench", "--model-dir", dir, "--provider", "vulkan"], // invalid provider
    ["bench", "--model-dir", dir, "--provider", "auto", "--device-id", "-1"], // invalid device-id
    ["bench", "--model-dir", dir, "--provider", "auto", "--device-id", "abc"], // non-integer device-id
    ["bench", "--model-dir", join(dir, "missing-dir")], // missing dir on disk
  ];

  for (const args of badCases) {
    const res = runCliSubprocess(args);
    assert.notEqual(res.status, 0, `expected non-zero exit for args: ${JSON.stringify(args)}`);
    assert.ok(res.stderr.trim().length > 0, `expected stderr diagnostic for args: ${JSON.stringify(args)}`);
  }
});
