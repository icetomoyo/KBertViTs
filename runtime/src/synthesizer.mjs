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
import { join } from "node:path";
import { performance } from "node:perf_hooks";

import { splitClauses, textToPhones } from "./g2p.mjs";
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

async function createSessionsForProvider(
  ort,
  { vitsPath, bertPath, provider, intraOpNumThreads },
) {
  const sessionOptions = { executionProviders: [provider] };
  if (Number.isInteger(intraOpNumThreads) && intraOpNumThreads > 0) {
    sessionOptions.intraOpNumThreads = intraOpNumThreads;
  }

  let vitsSession = null;
  let bertSession = null;
  try {
    vitsSession = await ort.InferenceSession.create(vitsPath, sessionOptions);
    if (bertPath) {
      bertSession = await ort.InferenceSession.create(bertPath, sessionOptions);
    }
    return { vitsSession, bertSession, activeProvider: provider };
  } catch (err) {
    await releaseSession(bertSession);
    await releaseSession(vitsSession);
    throw err;
  }
}

function parseConfig(rawConfig, modelDir) {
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

  return Object.freeze({
    ...rawConfig,
    sample_rate: sampleRate,
    hop_length: hopLength,
    bert_channels: bertChannels,
    speaker_channels: speakerChannels,
    n_vocab: nVocab,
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
 *   provider?: "cpu" | "dml",
 *   intraOpNumThreads?: number,
 *   ort?: typeof import("onnxruntime-node"),
 * }} options
 */
export async function createSynthesizer({
  modelDir,
  provider = "cpu",
  intraOpNumThreads,
  ort: injectedOrt,
} = {}) {
  if (!modelDir || typeof modelDir !== "string") {
    throw new TypeError("modelDir must be a non-empty directory path string");
  }
  if (provider !== "cpu" && provider !== "dml") {
    throw new RangeError(`Unsupported provider '${provider}'; expected 'cpu' or 'dml'`);
  }

  const configPath = join(modelDir, "config.json");
  const speakersPath = join(modelDir, "speakers.json");
  const vitsPath = join(modelDir, "vits_infer.onnx");
  const bertPath = join(modelDir, "modernbert.onnx");
  const tokenizerPath = join(modelDir, "tokenizer.json");

  if (!existsSync(configPath)) {
    throw new Error(`config.json not found in modelDir: ${modelDir}`);
  }
  if (!existsSync(speakersPath)) {
    throw new Error(`speakers.json not found in modelDir: ${modelDir}`);
  }
  if (!existsSync(vitsPath)) {
    throw new Error(`vits_infer.onnx not found in modelDir: ${modelDir}`);
  }

  const config = parseConfig(JSON.parse(await readFile(configPath, "utf8")), modelDir);
  const speakers = parseSpeakers(
    JSON.parse(await readFile(speakersPath, "utf8")),
    config.speaker_channels,
    modelDir,
  );
  const voiceNames = Object.freeze([...speakers.keys()]);
  const defaultVoice = speakers.has("default") ? "default" : voiceNames[0];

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
  let bertSession = null;
  let activeProvider = "cpu";

  if (provider === "dml") {
    try {
      const created = await createSessionsForProvider(ort, {
        vitsPath,
        bertPath: targetBertPath,
        provider: "dml",
        intraOpNumThreads,
      });
      vitsSession = created.vitsSession;
      bertSession = created.bertSession;
      activeProvider = created.activeProvider;
    } catch {
      // DirectML EP unavailable or failed on one of the sessions;
      // any partial DML session was already released, so fall back to CPU for both.
      const created = await createSessionsForProvider(ort, {
        vitsPath,
        bertPath: targetBertPath,
        provider: "cpu",
        intraOpNumThreads,
      });
      vitsSession = created.vitsSession;
      bertSession = created.bertSession;
      activeProvider = created.activeProvider;
    }
  } else {
    const created = await createSessionsForProvider(ort, {
      vitsPath,
      bertPath: targetBertPath,
      provider: "cpu",
      intraOpNumThreads,
    });
    vitsSession = created.vitsSession;
    bertSession = created.bertSession;
    activeProvider = created.activeProvider;
  }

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

    const { encoded, groups } = prepareSegmentBertEncoding(g2p.segments, tokenizer);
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
      noiseScaleW = 0.8,
      sdpRatio = 0.5,
      signal,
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

    const g2p = textToPhones(text);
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
    let pcm;
    let durations;
    try {
      pcm = new Float32Array(audioTensor.data);
      durations = durationsTensor ? new Float32Array(durationsTensor.data) : new Float32Array(0);
    } finally {
      disposeTensor(audioTensor);
      disposeTensor(durationsTensor);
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
   * Stream clause-by-clause synthesis using `splitClauses(text)`.
   *
   * Checks `opts.signal?.aborted` before and after each clause so barge-in
   * stops remaining clauses immediately and returns cleanly without throwing.
   */
  async function* synthesizeStream(text, opts = {}) {
    assertOpen();
    const { signal, maxChars, ...synthOpts } = opts;
    if (signal?.aborted) return;

    const clauses = splitClauses(text, maxChars !== undefined ? { maxChars } : undefined);
    const total = clauses.length;

    for (let index = 0; index < total; index += 1) {
      if (signal?.aborted) return;
      const clause = clauses[index];
      let result;
      try {
        result = await synthesize(clause, { ...synthOpts, signal });
      } catch (err) {
        if (err?.name === "AbortError" && signal?.aborted) {
          return;
        }
        throw err;
      }
      if (signal?.aborted) return;
      yield {
        clause,
        pcm: result.pcm,
        sampleRate: result.sampleRate,
        index,
        total,
        durationSec: result.durationSec,
        inferSec: result.inferSec,
      };
    }
  }

  async function close() {
    if (closed) return;
    closed = true;
    const b = bertSession;
    const v = vitsSession;
    bertSession = null;
    vitsSession = null;
    await releaseSession(b);
    await releaseSession(v);
  }

  return {
    config,
    provider: activeProvider,
    hasBert: Boolean(bertSession),
    listVoices: () => [...voiceNames],
    synthesize,
    synthesizeStream,
    close,
  };
}
