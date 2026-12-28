// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Zero-Python `onnxruntime-node` KBertViTs streaming synthesizer (CPU / DirectML).
 *
 * Matches the flat model directory and ONNX I/O contract exported by
 * `kbertvits/export/bundle.py`, `vits_onnx.py`, and `modernbert_onnx.py`.
 */

import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { cpus } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";

import {
  computeBoundaryPauseMs,
  planSpeechChunks,
  splitLinesWithBreaks,
  textToPhones,
} from "./g2p.mjs";
import {
  alignBertFeatures,
  loadTokenizer,
  prepareSegmentBertEncoding,
} from "./tokenizer.mjs";

function makeAbortError() {
  return new DOMException("The synthesis operation was aborted.", "AbortError");
}

function disposeTensor(tensor) {
  if (tensor && typeof tensor.dispose === "function") {
    try {
      tensor.dispose();
    } catch {
      // Ignore already-disposed tensors on cleanup.
    }
  }
}

async function releaseSession(session) {
  if (session && typeof session.release === "function") {
    await session.release();
  }
}

export const SUPPORTED_PROVIDERS = Object.freeze(["auto", "cpu", "dml", "cuda", "coreml"]);

/**
 * Default Mel-frame (`tMel`, 50 Hz = 20 ms/frame) bucket sizes used on DirectML
 * so variable-length utterances share pre-compiled DX12/HLSL shaders instead of
 * triggering multi-second driver shader recompilation on every new sentence length.
 */
/**
 * Default Mel-frame (`tMel`, 50 Hz = 20 ms/frame) bucket sizes used on DirectML.
 *
 * ONNX Runtime's DirectML EP locks its fastest GPU graph/allocation plan to the
 * first shape executed on a session (`cfm_estimator` / `hift_vocoder`), while
 * other shapes pay a 3-4x dispatch penalty and recompile shaders. Using a single
 * primary bucket of `320` frames (6.40s — covering ~99% of conversational clauses)
 * keeps every normal utterance on the pre-compiled DirectML fast path.
 */
export const DEFAULT_DML_MEL_BUCKETS = Object.freeze([320, 512]);
const MEL_BUCKET_OVERFLOW_STEP = 128;

function normalizeMelBuckets(rawBuckets, activeProvider) {
  if (rawBuckets === undefined) {
    return activeProvider === "dml" ? DEFAULT_DML_MEL_BUCKETS : null;
  }
  if (rawBuckets === false || rawBuckets === null) {
    return null;
  }
  if (!Array.isArray(rawBuckets)) {
    throw new TypeError("melBuckets must be an array of positive integers, false, or null");
  }
  if (rawBuckets.length === 0) {
    return null;
  }
  const unique = new Set();
  for (const b of rawBuckets) {
    if (typeof b !== "number" || !Number.isSafeInteger(b) || b <= 0) {
      throw new RangeError(`Invalid mel bucket '${b}'; expected positive integer`);
    }
    unique.add(b);
  }
  return Object.freeze([...unique].sort((a, b) => a - b));
}

/**
 * Round `tMel` up to the smallest bucket >= `tMel` (or the next multiple of 128
 * above the largest bucket). Returns `tMel` unchanged when `buckets` is null/empty.
 */
export function pickMelBucket(tMel, buckets = DEFAULT_DML_MEL_BUCKETS) {
  if (!Number.isSafeInteger(tMel) || tMel <= 0) {
    return tMel;
  }
  if (!Array.isArray(buckets) || buckets.length === 0) {
    return tMel;
  }
  for (let i = 0; i < buckets.length; i += 1) {
    if (buckets[i] >= tMel) {
      return buckets[i];
    }
  }
  return Math.ceil(tMel / MEL_BUCKET_OVERFLOW_STEP) * MEL_BUCKET_OVERFLOW_STEP;
}

function padChannelLast(src, channels, tSrc, tDst) {
  if (tDst === tSrc) {
    return src;
  }
  const dst = new Float32Array(channels * tDst);
  for (let c = 0; c < channels; c += 1) {
    const srcOff = c * tSrc;
    dst.set(src.subarray(srcOff, srcOff + tSrc), c * tDst);
  }
  return dst;
}

function normalizeProvider(provider) {
  if (typeof provider !== "string") {
    throw new RangeError(
      `Unsupported provider '${provider}'; expected one of ${SUPPORTED_PROVIDERS.join(", ")}`,
    );
  }
  const normalized = provider.trim().toLowerCase();
  if (!SUPPORTED_PROVIDERS.includes(normalized)) {
    throw new RangeError(
      `Unsupported provider '${provider}'; expected one of ${SUPPORTED_PROVIDERS.join(", ")}`,
    );
  }
  return normalized;
}

function normalizeDeviceId(deviceId) {
  if (deviceId === undefined || deviceId === null) {
    return null;
  }
  if (typeof deviceId !== "number" || !Number.isSafeInteger(deviceId) || deviceId < 0) {
    throw new RangeError(`Invalid deviceId '${deviceId}'; expected a non-negative integer`);
  }
  return deviceId;
}

/**
 * Resolve ordered ONNX Runtime execution provider candidates for graceful hardware fallback.
 *
 * Each entry contains:
 * - `provider`: canonical backend name (`"dml" | "cuda" | "coreml" | "cpu"`)
 * - `ep`: value passed into `sessionOptions.executionProviders` (string or `{ name, deviceId }`)
 * - `deviceId`: active numeric adapter ID for GPU backends (`dml` / `cuda`), or `null` for `cpu` / `coreml`
 *
 * @param {"auto" | "cpu" | "dml" | "cuda" | "coreml"} provider
 * @param {{ deviceId?: number | null, platform?: string }} [options]
 * @returns {Array<{ provider: "dml" | "cuda" | "coreml" | "cpu", ep: string | { name: string, deviceId: number }, deviceId: number | null }>}
 */
export function resolveProviderCandidates(
  provider = "cpu",
  { deviceId = null, platform = process.platform } = {},
) {
  const reqProvider = normalizeProvider(provider);
  const devId = normalizeDeviceId(deviceId);
  const cpuCandidate = { provider: "cpu", ep: "cpu", deviceId: null };

  if (reqProvider === "cpu") {
    return [cpuCandidate];
  }

  if (reqProvider === "auto") {
    if (platform === "win32") {
      if (devId !== null && devId !== 0) {
        return [
          { provider: "dml", ep: { name: "dml", deviceId: devId }, deviceId: devId },
          { provider: "dml", ep: "dml", deviceId: 0 },
          cpuCandidate,
        ];
      }
      if (devId === 0) {
        return [{ provider: "dml", ep: { name: "dml", deviceId: 0 }, deviceId: 0 }, cpuCandidate];
      }
      return [{ provider: "dml", ep: "dml", deviceId: 0 }, cpuCandidate];
    }
    if (platform === "linux") {
      return [
        devId !== null
          ? { provider: "cuda", ep: { name: "cuda", deviceId: devId }, deviceId: devId }
          : { provider: "cuda", ep: "cuda", deviceId: 0 },
        cpuCandidate,
      ];
    }
    // macOS (darwin) and other platforms conservatively default to CPU until CoreML
    // dynamic-shape performance is benchmarked on real Apple Silicon hardware.
    return [cpuCandidate];
  }

  if (reqProvider === "dml") {
    if (devId !== null && devId !== 0) {
      return [
        { provider: "dml", ep: { name: "dml", deviceId: devId }, deviceId: devId },
        { provider: "dml", ep: "dml", deviceId: 0 },
        cpuCandidate,
      ];
    }
    if (devId === 0) {
      return [{ provider: "dml", ep: { name: "dml", deviceId: 0 }, deviceId: 0 }, cpuCandidate];
    }
    return [{ provider: "dml", ep: "dml", deviceId: 0 }, cpuCandidate];
  }

  if (reqProvider === "cuda") {
    return [
      devId !== null
        ? { provider: "cuda", ep: { name: "cuda", deviceId: devId }, deviceId: devId }
        : { provider: "cuda", ep: "cuda", deviceId: 0 },
      cpuCandidate,
    ];
  }

  // Explicit "coreml" -> fallback to CPU if unavailable
  return [{ provider: "coreml", ep: "coreml", deviceId: null }, cpuCandidate];
}

export function resolveDefaultIntraOpThreads(providerName = "cpu", cpuCount = cpus().length) {
  const logical = Math.max(1, Math.trunc(Number(cpuCount) || 4));
  if (providerName === "dml" || providerName === "cuda") {
    return Math.min(2, logical);
  }
  return Math.max(2, Math.min(6, Math.floor(logical / 2)));
}

async function createSessionsForProvider(
  ort,
  {
    architecture,
    vitsPath,
    cfmEncoderPath,
    cfmEstimatorPath,
    hiftPath,
    bertPath,
    executionProvider,
    providerName,
    deviceId,
    intraOpNumThreads,
    logSeverityLevel = 3,
  },
) {
  const resolvedThreads =
    Number.isInteger(intraOpNumThreads) && intraOpNumThreads > 0
      ? intraOpNumThreads
      : resolveDefaultIntraOpThreads(providerName);
  const sessionOptions = {
    executionProviders: [executionProvider],
    intraOpNumThreads: resolvedThreads,
  };
  if (Number.isInteger(logSeverityLevel) && logSeverityLevel >= 0 && logSeverityLevel <= 4) {
    sessionOptions.logSeverityLevel = logSeverityLevel;
  }

  // On DirectML for cfm_hift_v3, modernbert (~2ms) and cfm_encoder (~12ms) have
  // dynamic text/phone lengths and trigger 1-2s DX12 shader recompiles on every
  // unseen length, while accounting for <0.5% of compute. Keeping these two
  // tiny frontend graphs on CPU while running the heavy 10-step cfm_estimator
  // and hift_vocoder on DirectML eliminates frontend shader stalls and cuts
  // session load time & VRAM usage with identical audio output.
  const useCpuFrontendForDmlV3 = architecture === "cfm_hift_v3" && providerName === "dml";
  const frontendThreads =
    Number.isInteger(intraOpNumThreads) && intraOpNumThreads > 0
      ? intraOpNumThreads
      : Math.min(4, resolveDefaultIntraOpThreads("cpu"));
  const frontendOptions = useCpuFrontendForDmlV3
    ? {
        executionProviders: ["cpu"],
        intraOpNumThreads: frontendThreads,
        ...(Number.isInteger(logSeverityLevel) && logSeverityLevel >= 0 && logSeverityLevel <= 4
          ? { logSeverityLevel }
          : {}),
      }
    : sessionOptions;

  let vitsSession = null;
  let cfmEncoderSession = null;
  let cfmEstimatorSession = null;
  let hiftSession = null;
  let bertSession = null;
  try {
    if (architecture === "cfm_hift_v3") {
      cfmEncoderSession = await ort.InferenceSession.create(cfmEncoderPath, frontendOptions);
      cfmEstimatorSession = await ort.InferenceSession.create(cfmEstimatorPath, sessionOptions);
      hiftSession = await ort.InferenceSession.create(hiftPath, sessionOptions);
    } else {
      vitsSession = await ort.InferenceSession.create(vitsPath, sessionOptions);
    }
    if (bertPath) {
      bertSession = await ort.InferenceSession.create(bertPath, frontendOptions);
    }
    return {
      vitsSession,
      cfmEncoderSession,
      cfmEstimatorSession,
      hiftSession,
      bertSession,
      activeProvider: providerName,
      activeDeviceId: deviceId,
    };
  } catch (err) {
    await releaseSession(bertSession);
    await releaseSession(hiftSession);
    await releaseSession(cfmEstimatorSession);
    await releaseSession(cfmEncoderSession);
    await releaseSession(vitsSession);
    throw err;
  }
}

function makeRng(seed) {
  if (seed === undefined || seed === null) {
    return Math.random;
  }
  let state = (Number(seed) >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fillGaussian(buf, rng, scale = 1.0) {
  let i = 0;
  while (i < buf.length) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1)) * scale;
    const theta = 2.0 * Math.PI * u2;
    buf[i] = mag * Math.cos(theta);
    if (i + 1 < buf.length) {
      buf[i + 1] = mag * Math.sin(theta);
    }
    i += 2;
  }
}

function fillUniform(buf, rng) {
  for (let i = 0; i < buf.length; i += 1) {
    buf[i] = rng();
  }
}

function applyEdgeFade(pcm, sampleRate, fadeMs = 6) {
  if (!pcm || pcm.length === 0 || fadeMs <= 0 || sampleRate <= 0) {
    return pcm;
  }
  const fadeSamples = Math.min(Math.floor(pcm.length / 4), Math.round((sampleRate * fadeMs) / 1000));
  if (fadeSamples <= 1) return pcm;
  const out = new Float32Array(pcm);
  const denom = fadeSamples - 1;
  for (let i = 0; i < fadeSamples; i += 1) {
    const gain = 0.5 * (1.0 - Math.cos((Math.PI * i) / denom));
    out[i] *= gain;
    out[out.length - 1 - i] *= gain;
  }
  return out;
}

function appendSilenceSamples(pcm, sampleRate, pauseMs) {
  if (!pauseMs || pauseMs <= 0 || sampleRate <= 0) return pcm;
  const extra = Math.round((sampleRate * pauseMs) / 1000);
  if (extra <= 0) return pcm;
  const out = new Float32Array(pcm.length + extra);
  out.set(pcm, 0);
  return out;
}

function parseConfig(rawConfig, modelDir) {
  const architecture =
    typeof rawConfig?.architecture === "string" && rawConfig.architecture.trim()
      ? rawConfig.architecture.trim()
      : "vits_v2";
  const prosodyVersion = Number.isInteger(Number(rawConfig?.prosody_version))
    ? Number(rawConfig.prosody_version)
    : 1;
  const dpType =
    typeof rawConfig?.dp_type === "string" && rawConfig.dp_type.trim()
      ? rawConfig.dp_type.trim()
      : "conv";
  const bertPunctFeatures = Boolean(rawConfig?.bert_punct_features);
  const sampleRate = Number(rawConfig?.sample_rate);
  const hopLength = Number(rawConfig?.hop_length);
  const bertChannels = Number(rawConfig?.bert_channels);
  const speakerChannels = Number(rawConfig?.speaker_channels);
  const nVocab = Number(rawConfig?.n_vocab);

  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new Error(`Invalid sample_rate in ${join(modelDir, "config.json")}`);
  }
  if (!Number.isInteger(hopLength) || hopLength <= 0) {
    throw new Error(`Invalid hop_length in ${join(modelDir, "config.json")}`);
  }
  if (!Number.isInteger(bertChannels) || bertChannels <= 0) {
    throw new Error(`Invalid bert_channels in ${join(modelDir, "config.json")}`);
  }
  if (!Number.isInteger(speakerChannels) || speakerChannels <= 0) {
    throw new Error(`Invalid speaker_channels in ${join(modelDir, "config.json")}`);
  }
  if (!Number.isInteger(nVocab) || nVocab <= 0) {
    throw new Error(`Invalid n_vocab in ${join(modelDir, "config.json")}`);
  }

  let nMels = Number(rawConfig?.n_mels ?? 80);
  let melMean = null;
  let melStd = null;
  let cfmDefaults = null;
  if (architecture === "cfm_hift_v3") {
    if (!Number.isInteger(nMels) || nMels <= 0) {
      throw new Error(`Invalid n_mels in ${join(modelDir, "config.json")}`);
    }
    if (!Array.isArray(rawConfig?.mel_mean) || rawConfig.mel_mean.length !== nMels) {
      throw new Error(`Invalid mel_mean (expected ${nMels} floats) in ${join(modelDir, "config.json")}`);
    }
    if (!Array.isArray(rawConfig?.mel_std) || rawConfig.mel_std.length !== nMels) {
      throw new Error(`Invalid mel_std (expected ${nMels} floats) in ${join(modelDir, "config.json")}`);
    }
    melMean = Float32Array.from(rawConfig.mel_mean, Number);
    melStd = Float32Array.from(rawConfig.mel_std, Number);
    const rawDef = rawConfig?.cfm_defaults ?? {};
    cfmDefaults = Object.freeze({
      n_steps: Number.isInteger(Number(rawDef.n_steps)) && Number(rawDef.n_steps) > 0 ? Number(rawDef.n_steps) : 10,
      cfg_scale: Number.isFinite(Number(rawDef.cfg_scale)) ? Number(rawDef.cfg_scale) : 0.7,
      temperature: Number.isFinite(Number(rawDef.temperature)) ? Number(rawDef.temperature) : 0.667,
      sdp_ratio: Number.isFinite(Number(rawDef.sdp_ratio))
        ? Number(rawDef.sdp_ratio)
        : dpType === "transformer"
          ? 0.35
          : 0.0,
      noise_scale_w: Number.isFinite(Number(rawDef.noise_scale_w)) ? Number(rawDef.noise_scale_w) : 0.8,
    });
  }

  return Object.freeze({
    ...rawConfig,
    architecture,
    prosody_version: prosodyVersion,
    dp_type: dpType,
    bert_punct_features: bertPunctFeatures,
    sample_rate: sampleRate,
    hop_length: hopLength,
    n_mels: nMels,
    bert_channels: bertChannels,
    speaker_channels: speakerChannels,
    n_vocab: nVocab,
    mel_mean_f32: melMean,
    mel_std_f32: melStd,
    cfm_defaults: cfmDefaults,
  });
}

function parseSpeakers(rawSpeakers, speakerChannels, modelDir) {
  if (!rawSpeakers || typeof rawSpeakers !== "object" || Array.isArray(rawSpeakers)) {
    throw new Error(`Invalid speakers.json in ${modelDir}: expected object mapping`);
  }
  const entries = Object.entries(rawSpeakers);
  if (entries.length === 0) {
    throw new Error(`Invalid speakers.json in ${modelDir}: must contain at least one voice`);
  }

  const map = new Map();
  for (const [name, vec] of entries) {
    if (!Array.isArray(vec) || vec.length !== speakerChannels) {
      throw new Error(
        `Invalid speaker embedding for '${name}' in ${join(modelDir, "speakers.json")}: ` +
          `expected length ${speakerChannels}, got ${Array.isArray(vec) ? vec.length : typeof vec}`,
      );
    }
    map.set(name, Float32Array.from(vec, Number));
  }
  return map;
}

/**
 * Create a KBertViTs ONNX Runtime synthesizer from an exported flat model directory.
 *
 * @param {{
 *   modelDir: string,
 *   provider?: "auto" | "cpu" | "dml" | "cuda" | "coreml",
 *   deviceId?: number | null,
 *   intraOpNumThreads?: number,
 *   logSeverityLevel?: number,
 *   melBuckets?: number[] | false | null,
 *   lexicon?: Record<string, string | string[]> | null,
 *   platform?: string,
 *   ort?: typeof import("onnxruntime-node"),
 * }} options
 */
export async function createSynthesizer({
  modelDir,
  provider = "cpu",
  deviceId = undefined,
  intraOpNumThreads,
  logSeverityLevel = 3,
  melBuckets = undefined,
  lexicon: defaultLexicon = undefined,
  platform = process.platform,
  ort: injectedOrt,
} = {}) {
  if (!modelDir || typeof modelDir !== "string") {
    throw new TypeError("modelDir must be a non-empty directory path string");
  }
  const candidates = resolveProviderCandidates(provider, { deviceId, platform });

  const configPath = join(modelDir, "config.json");
  const speakersPath = join(modelDir, "speakers.json");
  const bertPath = join(modelDir, "modernbert.onnx");
  const tokenizerPath = join(modelDir, "tokenizer.json");

  if (!existsSync(configPath)) {
    throw new Error(`config.json not found in modelDir: ${modelDir}`);
  }
  if (!existsSync(speakersPath)) {
    throw new Error(`speakers.json not found in modelDir: ${modelDir}`);
  }

  const config = parseConfig(JSON.parse(await readFile(configPath, "utf8")), modelDir);
  const isCfmV3 = config.architecture === "cfm_hift_v3";

  const vitsPath = join(modelDir, "vits_infer.onnx");
  const cfmEncoderPath = join(modelDir, config.files?.cfm_encoder ?? "cfm_encoder.onnx");
  const cfmEstimatorPath = join(modelDir, config.files?.cfm_estimator ?? "cfm_estimator.onnx");
  const hiftPath = join(modelDir, config.files?.hift_vocoder ?? "hift_vocoder.onnx");

  if (isCfmV3) {
    for (const reqPath of [cfmEncoderPath, cfmEstimatorPath, hiftPath]) {
      if (!existsSync(reqPath)) {
        throw new Error(`Required v3 ONNX file not found: ${reqPath}`);
      }
    }
  } else if (!existsSync(vitsPath)) {
    throw new Error(`vits_infer.onnx not found in modelDir: ${modelDir}`);
  }

  const speakers = parseSpeakers(
    JSON.parse(await readFile(speakersPath, "utf8")),
    config.speaker_channels,
    modelDir,
  );
  const voiceNames = Object.freeze([...speakers.keys()]);
  const defaultVoice =
    config.default_voice && speakers.has(config.default_voice)
      ? config.default_voice
      : speakers.has("default")
        ? "default"
        : voiceNames[0];

  const hasBertFile = existsSync(bertPath);
  let tokenizer = null;
  if (hasBertFile) {
    if (!existsSync(tokenizerPath)) {
      throw new Error(
        `tokenizer.json is required in ${modelDir} when modernbert.onnx is present`,
      );
    }
    tokenizer = await loadTokenizer(tokenizerPath);
  }

  const ort = injectedOrt ?? (await import("onnxruntime-node"));
  const targetBertPath = hasBertFile ? bertPath : null;

  let vitsSession = null;
  let cfmEncoderSession = null;
  let cfmEstimatorSession = null;
  let hiftSession = null;
  let bertSession = null;
  let activeProvider = "cpu";
  let activeDeviceId = null;

  const sessionPaths = {
    architecture: config.architecture,
    vitsPath,
    cfmEncoderPath,
    cfmEstimatorPath,
    hiftPath,
    bertPath: targetBertPath,
    intraOpNumThreads,
    logSeverityLevel,
  };

  let created = null;
  let lastError = null;
  for (const candidate of candidates) {
    try {
      created = await createSessionsForProvider(ort, {
        ...sessionPaths,
        executionProvider: candidate.ep,
        providerName: candidate.provider,
        deviceId: candidate.deviceId,
      });
      break;
    } catch (err) {
      lastError = err;
    }
  }
  if (!created) {
    throw lastError;
  }

  vitsSession = created.vitsSession;
  cfmEncoderSession = created.cfmEncoderSession;
  cfmEstimatorSession = created.cfmEstimatorSession;
  hiftSession = created.hiftSession;
  bertSession = created.bertSession;
  activeProvider = created.activeProvider;
  activeDeviceId = created.activeDeviceId;
  const activeMelBuckets = normalizeMelBuckets(melBuckets, activeProvider);

  let closed = false;

  function assertOpen() {
    if (closed) {
      throw new Error("Synthesizer has been closed");
    }
  }

  async function computeBertFeatures(g2p, signal) {
    const numPhones = g2p.phoneIds.length;
    const bertChannels = config.bert_channels;

    if (!bertSession || !tokenizer) {
      return new Float32Array(numPhones * bertChannels);
    }

    const { encoded, groups } = prepareSegmentBertEncoding(g2p.segments, tokenizer, {
      includePunct: config.bert_punct_features,
    });
    const seqLen = encoded.inputIds.length;
    if (seqLen === 0) {
      return new Float32Array(numPhones * bertChannels);
    }

    const inputIdsTensor = new ort.Tensor("int64", encoded.inputIds, [1, seqLen]);
    const attentionMaskTensor = new ort.Tensor("int64", encoded.attentionMask, [1, seqLen]);

    let bertOutputs;
    try {
      bertOutputs = await bertSession.run({
        input_ids: inputIdsTensor,
        attention_mask: attentionMaskTensor,
      });
    } finally {
      disposeTensor(inputIdsTensor);
      disposeTensor(attentionMaskTensor);
    }

    const hiddenTensor =
      bertOutputs.last_hidden_state ?? Object.values(bertOutputs)[0];
    try {
      if (signal?.aborted) {
        throw makeAbortError();
      }
      const dims = hiddenTensor.dims;
      const hiddenSize = dims[dims.length - 1];
      if (hiddenSize !== bertChannels) {
        throw new Error(
          `ModernBERT hidden_size (${hiddenSize}) does not match config.bert_channels (${bertChannels})`,
        );
      }
      return alignBertFeatures(
        hiddenTensor.data,
        seqLen,
        hiddenSize,
        groups,
        g2p.word2ph,
      );
    } finally {
      disposeTensor(hiddenTensor);
    }
  }

  /**
   * Synthesize a single text string to mono float32 PCM.
   * Rejects with `AbortError` if `opts.signal` is aborted before or during synthesis.
   */
  async function synthesize(text, opts = {}) {
    assertOpen();
    const {
      voice = defaultVoice,
      lengthScale = 1.0,
      noiseScale = 0.667,
      noiseScaleW = isCfmV3 ? (config.cfm_defaults?.noise_scale_w ?? 0.8) : 0.8,
      sdpRatio = isCfmV3 ? (config.cfm_defaults?.sdp_ratio ?? 0.0) : 0.5,
      nSteps = config.cfm_defaults?.n_steps ?? 10,
      cfgScale = config.cfm_defaults?.cfg_scale ?? 0.7,
      temperature = config.cfm_defaults?.temperature ?? 0.667,
      seed,
      signal,
      lexicon: callLexicon,
    } = opts;

    if (signal?.aborted) {
      throw makeAbortError();
    }

    const speakerVec = speakers.get(voice);
    if (!speakerVec) {
      throw new Error(
        `Unknown voice '${voice}'. Available voices: ${voiceNames.join(", ")}`,
      );
    }
    if (!Number.isFinite(lengthScale) || lengthScale <= 0) {
      throw new RangeError(`lengthScale must be a positive finite number, got ${lengthScale}`);
    }
    if (!Number.isFinite(noiseScale) || !Number.isFinite(noiseScaleW) || !Number.isFinite(sdpRatio)) {
      throw new RangeError("noiseScale, noiseScaleW, and sdpRatio must be finite numbers");
    }

    // Preserve explicit line breaks (\n) and paragraph breaks (\n\n) in single-shot
    // synthesis as well, so multi-line lists or unpunctuated headings pause naturally
    // instead of having newlines stripped by text normalization.
    if (/[\r\n]/.test(String(text ?? ""))) {
      const lineBlocks = splitLinesWithBreaks(text);
      if (lineBlocks.length > 1) {
        const pauseScale =
          opts.pauseScale !== undefined && Number.isFinite(Number(opts.pauseScale)) && Number(opts.pauseScale) >= 0
            ? Number(opts.pauseScale)
            : 1.0;
        const pieces = [];
        const durPieces = [];
        let totalInferSec = 0;
        let totalSamples = 0;
        let totalDurLen = 0;
        for (let bIdx = 0; bIdx < lineBlocks.length; bIdx += 1) {
          if (signal?.aborted) {
            throw makeAbortError();
          }
          const blk = lineBlocks[bIdx];
          const subSeed = seed !== undefined && seed !== null ? Number(seed) + bIdx * 31 : undefined;
          const subRes = await synthesize(blk.text, { ...opts, seed: subSeed });
          totalInferSec += subRes.inferSec;
          if (subRes.pcm.length > 0) {
            let segPcm = applyEdgeFade(subRes.pcm, subRes.sampleRate, 6);
            if (bIdx < lineBlocks.length - 1) {
              const pauseMs = computeBoundaryPauseMs(blk.text, {
                isParagraphEnd: blk.breakType === "paragraph",
                isNewlineEnd: blk.breakType === "newline",
                pauseScale: pauseScale * lengthScale,
              });
              segPcm = appendSilenceSamples(segPcm, subRes.sampleRate, pauseMs);
            }
            pieces.push(segPcm);
            totalSamples += segPcm.length;
          }
          if (subRes.durations.length > 0) {
            durPieces.push(subRes.durations);
            totalDurLen += subRes.durations.length;
          }
        }
        const mergedPcm = new Float32Array(totalSamples);
        let pOff = 0;
        for (const p of pieces) {
          mergedPcm.set(p, pOff);
          pOff += p.length;
        }
        const mergedDurs = new Float32Array(totalDurLen);
        let dOff = 0;
        for (const d of durPieces) {
          mergedDurs.set(d, dOff);
          dOff += d.length;
        }
        const durationSec = mergedPcm.length / config.sample_rate;
        return {
          pcm: mergedPcm,
          sampleRate: config.sample_rate,
          durationSec,
          inferSec: totalInferSec,
          rtf: durationSec > 0 ? totalInferSec / durationSec : 0,
          durations: mergedDurs,
        };
      }
    }

    const effectiveLexicon =
      defaultLexicon && callLexicon
        ? { ...defaultLexicon, ...callLexicon }
        : (callLexicon ?? defaultLexicon);
    const g2p = textToPhones(text, effectiveLexicon ? { lexicon: effectiveLexicon } : undefined);
    const numPhones = g2p.phoneIds.length;
    if (numPhones === 0) {
      return {
        pcm: new Float32Array(0),
        sampleRate: config.sample_rate,
        durationSec: 0,
        inferSec: 0,
        rtf: 0,
        durations: new Float32Array(0),
      };
    }

    const t0 = performance.now();
    const bertData = await computeBertFeatures(g2p, signal);

    if (signal?.aborted) {
      throw makeAbortError();
    }

    let pcm;
    let durations;

    if (isCfmV3) {
      const steps = Math.max(1, Math.trunc(Number(nSteps)));
      const cfg = Number(cfgScale);
      const temp = Number(temperature);
      if (!Number.isFinite(cfg) || cfg < 0 || !Number.isFinite(temp) || temp < 0) {
        throw new RangeError("cfgScale and temperature must be non-negative finite numbers");
      }

      const phoneTensor = new ort.Tensor(
        "int64",
        BigInt64Array.from(g2p.phoneIds, BigInt),
        [1, numPhones],
      );
      const phoneLenTensor = new ort.Tensor("int64", new BigInt64Array([BigInt(numPhones)]), [1]);
      const bertTensor = new ort.Tensor("float32", bertData, [1, numPhones, config.bert_channels]);
      const speakerTensor = new ort.Tensor("float32", speakerVec, [1, config.speaker_channels, 1]);
      const lengthScaleTensor = new ort.Tensor("float32", new Float32Array([lengthScale]), [1]);

      const encInputNames = Array.isArray(cfmEncoderSession.inputNames)
        ? cfmEncoderSession.inputNames
        : null;
      const usesProsodyInputs = encInputNames
        ? encInputNames.includes("dp_noise")
        : config.dp_type === "transformer";

      let sdpRatioTensor = null;
      let noiseScaleWTensor = null;
      let dpNoiseTensor = null;
      const encFeeds = {
        phone: phoneTensor,
        phone_lengths: phoneLenTensor,
        bert: bertTensor,
        speaker_embedding: speakerTensor,
        length_scale: lengthScaleTensor,
      };
      if (usesProsodyInputs) {
        const dpRng = makeRng(seed !== undefined && seed !== null ? (Number(seed) ^ 0x5a17) : undefined);
        const dpNoiseBuf = new Float32Array(numPhones);
        fillGaussian(dpNoiseBuf, dpRng, 1.0);
        sdpRatioTensor = new ort.Tensor("float32", new Float32Array([sdpRatio]), [1]);
        noiseScaleWTensor = new ort.Tensor("float32", new Float32Array([noiseScaleW]), [1]);
        dpNoiseTensor = new ort.Tensor("float32", dpNoiseBuf, [1, 1, numPhones]);
        encFeeds.sdp_ratio = sdpRatioTensor;
        encFeeds.noise_scale_w = noiseScaleWTensor;
        encFeeds.dp_noise = dpNoiseTensor;
      }

      let encOutputs;
      try {
        encOutputs = await cfmEncoderSession.run(encFeeds);
      } finally {
        disposeTensor(phoneTensor);
        disposeTensor(phoneLenTensor);
        disposeTensor(bertTensor);
        disposeTensor(speakerTensor);
        disposeTensor(lengthScaleTensor);
        disposeTensor(sdpRatioTensor);
        disposeTensor(noiseScaleWTensor);
        disposeTensor(dpNoiseTensor);
      }

      const muExpTensor = encOutputs.mu_exp;
      const condExpTensor = encOutputs.cond_exp;
      const melMaskTensor = encOutputs.mel_mask;
      const durationsTensor = encOutputs.durations;

      const tMel = muExpTensor.dims[2];
      const nMels = config.n_mels;
      const hiddenDim = condExpTensor.dims[1];
      const muExpRaw = new Float32Array(muExpTensor.data);
      const condExpRaw = new Float32Array(condExpTensor.data);
      const melMaskRaw = new Float32Array(melMaskTensor.data);
      durations = durationsTensor ? new Float32Array(durationsTensor.data) : new Float32Array(0);

      disposeTensor(muExpTensor);
      disposeTensor(condExpTensor);
      disposeTensor(melMaskTensor);
      disposeTensor(durationsTensor);

      // Bucket-pad tMel on DirectML (or when explicit melBuckets are configured)
      // so variable-length sentences share pre-compiled GPU shaders.
      const tPad = activeMelBuckets ? pickMelBucket(tMel, activeMelBuckets) : tMel;
      const muExpData = padChannelLast(muExpRaw, nMels, tMel, tPad);
      const condExpData = padChannelLast(condExpRaw, hiddenDim, tMel, tPad);
      const melMaskData = tPad === tMel ? melMaskRaw : padChannelLast(melMaskRaw, 1, tMel, tPad);

      const rng = makeRng(seed);
      const melSize = nMels * tPad;
      const x = new Float32Array(melSize);
      if (tPad === tMel) {
        fillGaussian(x, rng, temp);
      } else {
        const xUnpadded = new Float32Array(nMels * tMel);
        fillGaussian(xUnpadded, rng, temp);
        for (let c = 0; c < nMels; c += 1) {
          const srcOff = c * tMel;
          x.set(xUnpadded.subarray(srcOff, srcOff + tMel), c * tPad);
        }
      }
      for (let c = 0; c < nMels; c += 1) {
        const off = c * tPad;
        for (let t = 0; t < tMel; t += 1) {
          x[off + t] *= melMaskData[t];
        }
      }

      const useCfg = cfg > 0;
      const batch = useCfg ? 2 : 1;
      const muInData = new Float32Array(batch * melSize);
      muInData.set(muExpData, 0);
      const condSize = hiddenDim * tPad;
      const condInData = new Float32Array(batch * condSize);
      condInData.set(condExpData, 0);
      const spkInData = new Float32Array(batch * config.speaker_channels);
      spkInData.set(speakerVec, 0);
      const maskInData = new Float32Array(batch * tPad);
      maskInData.set(melMaskData, 0);
      if (useCfg) {
        maskInData.set(melMaskData, tPad);
      }

      const muInTensor = new ort.Tensor("float32", muInData, [batch, nMels, tPad]);
      const condInTensor = new ort.Tensor("float32", condInData, [batch, hiddenDim, tPad]);
      const spkInTensor = new ort.Tensor("float32", spkInData, [batch, config.speaker_channels, 1]);
      const maskInTensor = new ort.Tensor("float32", maskInData, [batch, 1, tPad]);
      const xInBuf = new Float32Array(batch * melSize);

      try {
        for (let stepIdx = 0; stepIdx < steps; stepIdx += 1) {
          if (signal?.aborted) {
            throw makeAbortError();
          }
          const tCur = 1.0 - Math.cos(0.5 * Math.PI * (stepIdx / steps));
          const tNext = 1.0 - Math.cos(0.5 * Math.PI * ((stepIdx + 1) / steps));
          const dt = tNext - tCur;

          xInBuf.set(x, 0);
          if (useCfg) {
            xInBuf.set(x, melSize);
          }
          const xTensor = new ort.Tensor("float32", xInBuf, [batch, nMels, tPad]);
          const tTensor = new ort.Tensor(
            "float32",
            useCfg ? new Float32Array([tCur, tCur]) : new Float32Array([tCur]),
            [batch],
          );

          let estOutputs;
          try {
            estOutputs = await cfmEstimatorSession.run({
              x_t: xTensor,
              t: tTensor,
              mu: muInTensor,
              cond: condInTensor,
              speaker_embedding: spkInTensor,
              mel_mask: maskInTensor,
            });
          } finally {
            disposeTensor(xTensor);
            disposeTensor(tTensor);
          }

          const velTensor = estOutputs.velocity;
          try {
            const vData = velTensor.data;
            if (useCfg) {
              const wCond = 1.0 + cfg;
              for (let c = 0; c < nMels; c += 1) {
                const off = c * tPad;
                for (let t = 0; t < tMel; t += 1) {
                  const idx = off + t;
                  const v = wCond * vData[idx] - cfg * vData[melSize + idx];
                  x[idx] = (x[idx] + dt * v) * melMaskData[t];
                }
              }
            } else {
              for (let c = 0; c < nMels; c += 1) {
                const off = c * tPad;
                for (let t = 0; t < tMel; t += 1) {
                  const idx = off + t;
                  x[idx] = (x[idx] + dt * vData[idx]) * melMaskData[t];
                }
              }
            }
          } finally {
            disposeTensor(velTensor);
          }
        }
      } finally {
        disposeTensor(muInTensor);
        disposeTensor(condInTensor);
        disposeTensor(spkInTensor);
        disposeTensor(maskInTensor);
      }

      if (signal?.aborted) {
        throw makeAbortError();
      }

      // Denormalize Mel to physical 50 Hz CosyVoice3 Log-Mel (padded frames stay 0)
      const melMean = config.mel_mean_f32;
      const melStd = config.mel_std_f32;
      for (let c = 0; c < nMels; c += 1) {
        const off = c * tPad;
        const m = melMean[c];
        const s = melStd[c];
        for (let t = 0; t < tMel; t += 1) {
          x[off + t] = (x[off + t] * s + m) * melMaskData[t];
        }
      }

      const wavLenPad = tPad * config.hop_length;
      const wavLenExact = tMel * config.hop_length;
      const sourceNoise = new Float32Array(wavLenPad * 9);
      fillUniform(sourceNoise, rng);
      const melTensor = new ort.Tensor("float32", x, [1, nMels, tPad]);
      const noiseTensor = new ort.Tensor("float32", sourceNoise, [1, wavLenPad, 9]);

      let hiftOutputs;
      try {
        hiftOutputs = await hiftSession.run({
          mel: melTensor,
          source_noise: noiseTensor,
        });
      } finally {
        disposeTensor(melTensor);
        disposeTensor(noiseTensor);
      }

      const audioTensor = hiftOutputs.audio;
      try {
        const rawPcm = audioTensor.data;
        const outLen = Math.min(rawPcm.length, wavLenExact);
        pcm = new Float32Array(outLen);
        for (let i = 0; i < outLen; i += 1) {
          const v = rawPcm[i];
          pcm[i] = v > 1.0 ? 1.0 : v < -1.0 ? -1.0 : v;
        }
      } finally {
        disposeTensor(audioTensor);
      }
    } else {
      const phoneTensor = new ort.Tensor(
        "int64",
        BigInt64Array.from(g2p.phoneIds, BigInt),
        [1, numPhones],
      );
      const phoneLenTensor = new ort.Tensor(
        "int64",
        new BigInt64Array([BigInt(numPhones)]),
        [1],
      );
      const bertTensor = new ort.Tensor("float32", bertData, [
        1,
        numPhones,
        config.bert_channels,
      ]);
      const speakerTensor = new ort.Tensor("float32", speakerVec, [
        1,
        config.speaker_channels,
        1,
      ]);
      const noiseScaleTensor = new ort.Tensor("float32", new Float32Array([noiseScale]), [1]);
      const lengthScaleTensor = new ort.Tensor("float32", new Float32Array([lengthScale]), [1]);
      const noiseScaleWTensor = new ort.Tensor("float32", new Float32Array([noiseScaleW]), [1]);
      const sdpRatioTensor = new ort.Tensor("float32", new Float32Array([sdpRatio]), [1]);

      let vitsOutputs;
      try {
        vitsOutputs = await vitsSession.run({
          phone: phoneTensor,
          phone_lengths: phoneLenTensor,
          bert: bertTensor,
          speaker_embedding: speakerTensor,
          noise_scale: noiseScaleTensor,
          length_scale: lengthScaleTensor,
          noise_scale_w: noiseScaleWTensor,
          sdp_ratio: sdpRatioTensor,
        });
      } finally {
        disposeTensor(phoneTensor);
        disposeTensor(phoneLenTensor);
        disposeTensor(bertTensor);
        disposeTensor(speakerTensor);
        disposeTensor(noiseScaleTensor);
        disposeTensor(lengthScaleTensor);
        disposeTensor(noiseScaleWTensor);
        disposeTensor(sdpRatioTensor);
      }

      const audioTensor = vitsOutputs.audio;
      const durationsTensor = vitsOutputs.durations;
      try {
        pcm = new Float32Array(audioTensor.data);
        durations = durationsTensor ? new Float32Array(durationsTensor.data) : new Float32Array(0);
      } finally {
        disposeTensor(audioTensor);
        disposeTensor(durationsTensor);
      }
    }

    const inferSec = (performance.now() - t0) / 1000;
    const durationSec = pcm.length / config.sample_rate;
    const rtf = durationSec > 0 ? inferSec / durationSec : 0;

    return {
      pcm,
      sampleRate: config.sample_rate,
      durationSec,
      inferSec,
      rtf,
      durations,
    };
  }

  /**
   * Stream synthesis with natural multi-sentence grouping (enabled by default for v3.1
   * prosody models) and calibrated cross-chunk pause metadata + click-free edge fades.
   *
   * Checks `opts.signal?.aborted` before and after each chunk so barge-in
   * stops remaining chunks immediately and returns cleanly without throwing.
   */
  async function* synthesizeStream(text, opts = {}) {
    assertOpen();
    const {
      signal,
      maxChars,
      firstMaxChars,
      naturalGrouping,
      pauseScale = 1.0,
      appendPause,
      edgeFadeMs = 6,
      ...synthOpts
    } = opts;
    if (signal?.aborted) return;

    const mergeSentences =
      naturalGrouping !== undefined ? Boolean(naturalGrouping) : config.prosody_version >= 2;
    const shouldAppendPause =
      appendPause !== undefined ? Boolean(appendPause) : config.prosody_version >= 2;
    const effectivePauseScale =
      Number.isFinite(Number(pauseScale)) && Number(pauseScale) >= 0
        ? Number(pauseScale) * (Number.isFinite(Number(synthOpts.lengthScale)) ? Number(synthOpts.lengthScale) : 1.0)
        : 1.0;

    const planned = planSpeechChunks(text, {
      ...(firstMaxChars !== undefined ? { firstMaxChars } : {}),
      ...(maxChars !== undefined ? { maxChars } : { maxChars: mergeSentences ? 44 : 36 }),
      mergeSentences,
      pauseScale: effectivePauseScale,
    });
    const total = planned.length;

    for (let index = 0; index < total; index += 1) {
      if (signal?.aborted) return;
      const item = planned[index];
      let result;
      try {
        result = await synthesize(item.text, { ...synthOpts, signal });
      } catch (err) {
        if (err?.name === "AbortError" && signal?.aborted) {
          return;
        }
        throw err;
      }
      if (signal?.aborted) return;

      let outPcm = applyEdgeFade(result.pcm, result.sampleRate, edgeFadeMs);
      if (shouldAppendPause && item.pauseAfterMs > 0) {
        outPcm = appendSilenceSamples(outPcm, result.sampleRate, item.pauseAfterMs);
      }
      yield {
        clause: item.text,
        boundary: item.boundary,
        pauseAfterMs: item.pauseAfterMs,
        pcm: outPcm,
        sampleRate: result.sampleRate,
        index,
        total,
        durationSec: outPcm.length / result.sampleRate,
        inferSec: result.inferSec,
      };
    }
  }

  /**
   * Pre-warm ONNX Runtime sessions, thread pools, and (on DirectML) compile the
   * primary Mel-bucket GPU shaders so the very first real utterance speaks
   * without cold shader-compilation latency.
   *
   * Safe to cancel via `opts.signal` (resolves cleanly with `{ ok: false, aborted: true }`).
   */
  async function warmup({
    voice = defaultVoice,
    signal,
  } = {}) {
    assertOpen();
    if (signal?.aborted) {
      return { ok: false, aborted: true, warmedBuckets: [], warmupMs: 0 };
    }
    const t0 = performance.now();
    try {
      await synthesize("你好。", { voice, nSteps: 1, seed: 0, signal });
    } catch (err) {
      if (err?.name === "AbortError" && signal?.aborted) {
        return {
          ok: false,
          aborted: true,
          warmedBuckets: [],
          warmupMs: Math.round(performance.now() - t0),
        };
      }
      throw err;
    }

    const warmedBuckets =
      isCfmV3 && activeMelBuckets && activeMelBuckets.length > 0 ? [activeMelBuckets[0]] : [];

    return {
      ok: true,
      aborted: false,
      warmedBuckets,
      warmupMs: Math.round(performance.now() - t0),
    };
  }

  async function close() {
    if (closed) return;
    closed = true;
    const b = bertSession;
    const v = vitsSession;
    const ce = cfmEncoderSession;
    const cs = cfmEstimatorSession;
    const hf = hiftSession;
    bertSession = null;
    vitsSession = null;
    cfmEncoderSession = null;
    cfmEstimatorSession = null;
    hiftSession = null;
    await releaseSession(b);
    await releaseSession(v);
    await releaseSession(ce);
    await releaseSession(cs);
    await releaseSession(hf);
  }

  return {
    config,
    provider: activeProvider,
    deviceId: activeDeviceId,
    melBuckets: activeMelBuckets,
    hasBert: Boolean(bertSession),
    listVoices: () => [...voiceNames],
    warmup,
    synthesize,
    synthesizeStream,
    close,
  };
}
