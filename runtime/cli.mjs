#!/usr/bin/env node
// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Thin zero-Python Node ESM CLI for KBertViTs (`synth` and `bench`).
 */

import { realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import {
  SUPPORTED_PROVIDERS,
  createSynthesizer,
  encodeWavPcm16,
  startRecorderSession,
} from "./src/index.mjs";

const DEFAULT_BENCH_TEXT = "你好，欢迎使用 KBertViTs 语音合成引擎，API v0.1.39 准备就绪。";

const USAGE = `Usage:
  kbertvits-rt <command> [options]
  node runtime/cli.mjs <command> [options]

Commands:
  synth   Synthesize text to a 16-bit mono PCM WAV file
  bench   Benchmark end-to-end synthesis RTF and RSS memory
  record  Pop up a minimal local 24 kHz voice recorder window (zero-dep, closes on finish)

synth options:
  --model-dir <dir>         Exported KBertViTs model directory (required)
  --text <string>           Input ZH/EN text to synthesize (required)
  --out <wav>               Output WAV file path (required)
  --voice <id>              Speaker voice ID from speakers.json (default: default/first)
  --provider <auto|cpu|dml|cuda|coreml>
                            Execution provider with automatic CPU fallback (default: cpu; recommend auto)
  --device-id <int>         Optional GPU adapter index >= 0 for dml/cuda (e.g. discrete GPU on laptops)
  --threads <int>           Optional ONNX Runtime intra-op thread count
  --length-scale <float>    Duration length scale > 0 (default: 1.0)
  --noise-scale <float>     Flow noise scale >= 0 (default: 0.667)
  --noise-scale-w <float>   Duration noise scale >= 0 (default: 0.8)
  --sdp-ratio <float>       Stochastic duration predictor ratio >= 0 (default: 0.5)
  --n-steps <int>           v3 CFM ODE solver steps >= 1 (default: from config.json)
  --cfg-scale <float>       v3 CFM CFG guidance scale >= 0 (default: from config.json)
  --temperature <float>     v3 CFM initial noise temperature >= 0 (default: from config.json)
  --seed <int>              Optional deterministic PRNG seed for v3 CFM
  --pause-scale <float>     Cross-chunk pause multiplier >= 0 in --stream mode (default: 1.0)
  --stream                  Synthesize chunk-by-chunk via synthesizeStream with natural pauses
  --json                    Print structured JSON output
  -h, --help                Show help

bench options:
  --model-dir <dir>         Exported KBertViTs model directory (required)
  --text <string>           Benchmark text (default built-in ZH/EN sentence)
  --voice <id>              Speaker voice ID from speakers.json
  --provider <auto|cpu|dml|cuda|coreml>
                            Execution provider with automatic CPU fallback (default: cpu; recommend auto)
  --device-id <int>         Optional GPU adapter index >= 0 for dml/cuda
  --threads <int>           Optional ONNX Runtime intra-op thread count
  --runs <int>              Timed iterations >= 1 (default: 5)
  --warmup <int>            Warmup iterations >= 0 (default: 1)
  --length-scale <float>    Duration length scale > 0 (default: 1.0)
  --noise-scale <float>     Flow noise scale >= 0 (default: 0.667)
  --noise-scale-w <float>   Duration noise scale >= 0 (default: 0.8)
  --sdp-ratio <float>       Stochastic duration predictor ratio >= 0 (default: 0.5)
  --json                    Print structured JSON output
  -h, --help                Show help

record options:
  --out <dir>               Output directory for recorded WAV + TXT clips (required)
  --speaker <id>            Target speaker / voice ID (default: my_voice)
  --mode <clone|studio>     clone = 15s quick reference (1-3 clips), studio = multi-clip (default: clone)
  --preset <clone|quick|standard>
                            Built-in prompt script preset (default: clone for clone, quick for studio)
  --prompts <file>          Optional custom .txt or .jsonl prompts file
  --port <int>              Optional localhost port (default: 0 = OS ephemeral port)
  --timeout <sec>           Optional auto-close timeout in seconds (0 = wait until finish/cancel)
  --no-open                 Do not automatically open the browser popup window
  --json                    Print structured JSON output
  -h, --help                Show help
`;

const COMMON_OPTIONS = {
  "model-dir": { type: "string" },
  text: { type: "string" },
  voice: { type: "string" },
  provider: { type: "string" },
  "device-id": { type: "string" },
  threads: { type: "string" },
  "length-scale": { type: "string" },
  "noise-scale": { type: "string" },
  "noise-scale-w": { type: "string" },
  "sdp-ratio": { type: "string" },
  "n-steps": { type: "string" },
  "cfg-scale": { type: "string" },
  temperature: { type: "string" },
  seed: { type: "string" },
  json: { type: "boolean", default: false },
  help: { type: "boolean", short: "h", default: false },
};

const SYNTH_OPTIONS = {
  ...COMMON_OPTIONS,
  out: { type: "string" },
  "pause-scale": { type: "string" },
  stream: { type: "boolean", default: false },
};

const BENCH_OPTIONS = {
  ...COMMON_OPTIONS,
  runs: { type: "string" },
  warmup: { type: "string" },
};

const RECORD_OPTIONS = {
  out: { type: "string" },
  speaker: { type: "string" },
  mode: { type: "string" },
  preset: { type: "string" },
  prompts: { type: "string" },
  port: { type: "string" },
  timeout: { type: "string" },
  "no-open": { type: "boolean", default: false },
  json: { type: "boolean", default: false },
  help: { type: "boolean", short: "h", default: false },
};

function parseFloatOpt(raw, name, fallback, { min = -Infinity, exclusiveMin = false } = {}) {
  if (raw === undefined) return fallback;
  const trimmed = String(raw).trim();
  if (!trimmed) {
    throw new Error(`Option --${name} requires a numeric value`);
  }
  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    throw new Error(`Invalid numeric value for --${name}: '${raw}'`);
  }
  if (exclusiveMin ? value <= min : value < min) {
    const cmp = exclusiveMin ? ">" : ">=";
    throw new Error(`Option --${name} must be ${cmp} ${min}, got ${value}`);
  }
  return value;
}

function parseIntOpt(raw, name, fallback, { min = 0 } = {}) {
  if (raw === undefined) return fallback;
  const trimmed = String(raw).trim();
  if (!/^-?\d+$/.test(trimmed)) {
    throw new Error(`Option --${name} must be an integer, got '${raw}'`);
  }
  const value = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(value) || value < min) {
    throw new Error(`Option --${name} must be an integer >= ${min}, got ${value}`);
  }
  return value;
}

function parseProvider(raw) {
  const value = (raw ?? "cpu").trim().toLowerCase();
  if (!SUPPORTED_PROVIDERS.includes(value)) {
    throw new Error(
      `Unsupported --provider '${raw}'; expected one of ${SUPPORTED_PROVIDERS.join(", ")}`,
    );
  }
  return value;
}

function parseCommonOptions(values) {
  const modelDir = values["model-dir"]?.trim();
  if (!modelDir) throw new Error("Missing required option: --model-dir <dir>");

  const provider = parseProvider(values.provider);
  const deviceId =
    values["device-id"] !== undefined
      ? parseIntOpt(values["device-id"], "device-id", undefined, { min: 0 })
      : undefined;
  const intraOpNumThreads =
    values.threads !== undefined
      ? parseIntOpt(values.threads, "threads", undefined, { min: 1 })
      : undefined;
  const lengthScale = parseFloatOpt(values["length-scale"], "length-scale", 1.0, {
    min: 0,
    exclusiveMin: true,
  });
  const noiseScale = parseFloatOpt(values["noise-scale"], "noise-scale", 0.667, { min: 0 });
  const synthBaseOpts = { lengthScale, noiseScale };
  if (values["noise-scale-w"] !== undefined) {
    synthBaseOpts.noiseScaleW = parseFloatOpt(values["noise-scale-w"], "noise-scale-w", 0.8, { min: 0 });
  }
  if (values["sdp-ratio"] !== undefined) {
    synthBaseOpts.sdpRatio = parseFloatOpt(values["sdp-ratio"], "sdp-ratio", 0.5, { min: 0 });
  }
  if (values["n-steps"] !== undefined) {
    synthBaseOpts.nSteps = parseIntOpt(values["n-steps"], "n-steps", 10, { min: 1 });
  }
  if (values["cfg-scale"] !== undefined) {
    synthBaseOpts.cfgScale = parseFloatOpt(values["cfg-scale"], "cfg-scale", 0.7, { min: 0 });
  }
  if (values.temperature !== undefined) {
    synthBaseOpts.temperature = parseFloatOpt(values.temperature, "temperature", 0.667, { min: 0 });
  }
  if (values.seed !== undefined) {
    synthBaseOpts.seed = parseIntOpt(values.seed, "seed", 0, { min: 0 });
  }

  return {
    modelDir,
    provider,
    deviceId,
    intraOpNumThreads,
    synthBaseOpts,
  };
}

function resolveVoice(synth, requestedVoice) {
  const voices = synth.listVoices();
  if (requestedVoice !== undefined) {
    return requestedVoice;
  }
  const cfgDefault = synth.config?.default_voice;
  if (cfgDefault && voices.includes(cfgDefault)) {
    return cfgDefault;
  }
  return voices.includes("default") ? "default" : voices[0];
}

function concatFloat32(chunks) {
  let total = 0;
  for (const chunk of chunks) total += chunk.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

function rssMb() {
  return process.memoryUsage().rss / (1024 * 1024);
}

async function handleSynth(rawArgs, io) {
  const { values } = parseArgs({
    args: rawArgs,
    options: SYNTH_OPTIONS,
    allowPositionals: false,
    strict: true,
  });

  if (values.help) {
    io.stdout.write(USAGE);
    return 0;
  }

  const { modelDir, provider, deviceId, intraOpNumThreads, synthBaseOpts } =
    parseCommonOptions(values);
  const text = values.text;
  const outPath = values.out?.trim();

  if (text === undefined || text.trim().length === 0) {
    throw new Error("Missing required non-empty option: --text <string>");
  }
  if (!outPath) throw new Error("Missing required option: --out <wav>");

  const stream = Boolean(values.stream);
  const pauseScale = parseFloatOpt(values["pause-scale"], "pause-scale", 1.0, { min: 0 });

  let synth = null;
  try {
    synth = await createSynthesizer({ modelDir, provider, deviceId, intraOpNumThreads });
    const voice = resolveVoice(synth, values.voice);
    const synthOpts = { voice, ...synthBaseOpts };

    let pcm;
    let sampleRate;
    let durationSec;
    let inferSec;
    let rtf;

    if (stream) {
      const chunks = [];
      let totalInferSec = 0;
      sampleRate = synth.config.sample_rate;
      for await (const chunk of synth.synthesizeStream(text, {
        ...synthOpts,
        pauseScale,
        appendPause: true,
      })) {
        chunks.push(chunk.pcm);
        totalInferSec += chunk.inferSec;
        sampleRate = chunk.sampleRate;
      }
      pcm = concatFloat32(chunks);
      inferSec = totalInferSec;
      durationSec = sampleRate > 0 ? pcm.length / sampleRate : 0;
      rtf = durationSec > 0 ? inferSec / durationSec : 0;
    } else {
      const res = await synth.synthesize(text, synthOpts);
      pcm = res.pcm;
      sampleRate = res.sampleRate;
      durationSec = res.durationSec;
      inferSec = res.inferSec;
      rtf = res.rtf;
    }

    const wavBytes = encodeWavPcm16(pcm, sampleRate);
    await mkdir(dirname(resolve(outPath)), { recursive: true });
    await writeFile(outPath, wavBytes);

    const report = {
      command: "synth",
      out: outPath,
      sampleRate,
      durationSec,
      inferSec,
      rtf,
      wavBytes: wavBytes.byteLength,
      voice,
      provider: synth.provider,
      deviceId: synth.deviceId,
      stream,
    };

    if (values.json) {
      io.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      io.stdout.write(
        `Synthesized WAV: ${outPath} (${wavBytes.byteLength} bytes, ` +
          `${durationSec.toFixed(2)}s @ ${sampleRate}Hz, voice=${voice}, ` +
          `infer=${(inferSec * 1000).toFixed(1)}ms, RTF=${rtf.toFixed(4)})\n`,
      );
    }
    return 0;
  } finally {
    await synth?.close();
  }
}

async function handleBench(rawArgs, io) {
  const { values } = parseArgs({
    args: rawArgs,
    options: BENCH_OPTIONS,
    allowPositionals: false,
    strict: true,
  });

  if (values.help) {
    io.stdout.write(USAGE);
    return 0;
  }

  const { modelDir, provider, deviceId, intraOpNumThreads, synthBaseOpts } =
    parseCommonOptions(values);
  const text = values.text !== undefined ? values.text : DEFAULT_BENCH_TEXT;
  if (text.trim().length === 0) {
    throw new Error("Option --text must be non-empty");
  }

  const runs = parseIntOpt(values.runs, "runs", 5, { min: 1 });
  const warmup = parseIntOpt(values.warmup, "warmup", 1, { min: 0 });

  let synth = null;
  try {
    synth = await createSynthesizer({ modelDir, provider, deviceId, intraOpNumThreads });
    const voice = resolveVoice(synth, values.voice);
    const synthOpts = { voice, ...synthBaseOpts };

    let peakRssMb = rssMb();
    for (let i = 0; i < warmup; i += 1) {
      await synth.synthesize(text, synthOpts);
      peakRssMb = Math.max(peakRssMb, rssMb());
    }

    const inferTimes = [];
    let totalAudioSec = 0;
    let sampleRate = synth.config.sample_rate;

    for (let i = 0; i < runs; i += 1) {
      const t0 = performance.now();
      const res = await synth.synthesize(text, synthOpts);
      const elapsedSec = (performance.now() - t0) / 1000;
      inferTimes.push(elapsedSec);
      totalAudioSec += res.durationSec;
      sampleRate = res.sampleRate;
      peakRssMb = Math.max(peakRssMb, rssMb());
    }

    const sorted = [...inferTimes].sort((a, b) => a - b);
    const meanInferSec = inferTimes.reduce((acc, v) => acc + v, 0) / runs;
    const p95InferSec = percentile(sorted, 95);
    const audioSeconds = totalAudioSec / runs;
    const rtf = audioSeconds > 0 ? meanInferSec / audioSeconds : 0;

    const report = {
      command: "bench",
      modelDir,
      provider: synth.provider,
      deviceId: synth.deviceId,
      voice,
      runs,
      warmup,
      sampleRate,
      meanInferSec,
      p95InferSec,
      audioSeconds,
      rtf,
      peakRssMb,
    };

    if (values.json) {
      io.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      io.stdout.write(
        `Benchmark (${synth.provider}, voice=${voice}, runs=${runs}, warmup=${warmup}): ` +
          `RTF=${rtf.toFixed(4)} mean=${(meanInferSec * 1000).toFixed(1)}ms ` +
          `p95=${(p95InferSec * 1000).toFixed(1)}ms audio=${audioSeconds.toFixed(2)}s ` +
          `peakRss=${peakRssMb.toFixed(1)}MB\n`,
      );
    }
    return 0;
  } finally {
    await synth?.close();
  }
}

async function handleRecord(rawArgs, io) {
  const { values } = parseArgs({
    args: rawArgs,
    options: RECORD_OPTIONS,
    allowPositionals: false,
    strict: true,
  });

  if (values.help) {
    io.stdout.write(USAGE);
    return 0;
  }

  const outDir = values.out?.trim();
  if (!outDir) {
    throw new Error("Missing required option: --out <dir>");
  }

  const speaker = values.speaker?.trim() || "my_voice";
  const mode = (values.mode || "clone").trim().toLowerCase();
  const preset = values.preset?.trim() || undefined;
  const promptsFile = values.prompts?.trim() || undefined;
  const port = parseIntOpt(values.port, "port", 0, { min: 0 });
  const timeoutSec = parseIntOpt(values.timeout, "timeout", 0, { min: 0 });
  const openBrowser = !values["no-open"];

  const session = await startRecorderSession({
    outDir,
    speaker,
    mode,
    preset,
    promptsFile,
    port,
    openBrowser,
    timeoutSec,
  });

  io.stderr.write(
    `[kbertvits-rt] Recorder listening at ${session.url} (mode=${mode}, speaker=${speaker}, out=${session.outDir})\n`,
  );

  const onSigint = () => {
    session.close();
  };
  process.once("SIGINT", onSigint);
  process.once("SIGTERM", onSigint);

  let summary;
  try {
    summary = await session.waitForDone();
  } finally {
    process.off("SIGINT", onSigint);
    process.off("SIGTERM", onSigint);
    await session.close();
  }

  if (values.json) {
    io.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
  } else if (summary.cancelled) {
    io.stdout.write(`Recording cancelled (${summary.recordedCount} clip(s) present in ${summary.outDir}).\n`);
  } else {
    io.stdout.write(
      `Recorded ${summary.recordedCount} clip(s) (${summary.totalDurationSec.toFixed(2)}s total) -> ${summary.outDir}\n` +
        `Primary reference: ${summary.referenceAudio}\n`,
    );
  }
  return summary.cancelled ? 130 : 0;
}

/**
 * Execute the KBertViTs Node CLI and return a numeric exit code without calling `process.exit()`.
 *
 * @param {string[]} argv
 * @param {{ stdout?: { write(s: string): unknown }, stderr?: { write(s: string): unknown } }} [io]
 * @returns {Promise<number>}
 */
export async function runCli(argv, io = { stdout: process.stdout, stderr: process.stderr }) {
  const out = io.stdout ?? process.stdout;
  const err = io.stderr ?? process.stderr;
  const [subcommand, ...rest] = argv ?? [];

  if (!subcommand || subcommand === "-h" || subcommand === "--help") {
    out.write(USAGE);
    return 0;
  }

  try {
    if (subcommand === "synth") {
      return await handleSynth(rest, { stdout: out, stderr: err });
    }
    if (subcommand === "bench") {
      return await handleBench(rest, { stdout: out, stderr: err });
    }
    if (subcommand === "record") {
      return await handleRecord(rest, { stdout: out, stderr: err });
    }
    err.write(`[kbertvits-rt] Unknown command '${subcommand}'. Run with --help for usage.\n`);
    return 1;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    err.write(`[kbertvits-rt] Error: ${message}\n`);
    return 1;
  }
}

function isMainModule() {
  if (!process.argv[1]) return false;
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
  }
}

if (isMainModule()) {
  process.exitCode = await runCli(process.argv.slice(2));
}
