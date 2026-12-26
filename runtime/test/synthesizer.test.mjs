// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  DEFAULT_DML_MEL_BUCKETS,
  SUPPORTED_PROVIDERS,
  alignBertFeatures,
  createSynthesizer,
  createTokenizerFromJson,
  encodeWavPcm16,
  loadTokenizer,
  pickMelBucket,
  resolveDefaultIntraOpThreads,
  resolveProviderCandidates,
  textToPhones,
} from "../src/index.mjs";
import {
  buildMiniWordPieceTokenizerJson,
  writeMiniModelDir,
} from "./helpers/mini-onnx.mjs";

function readAscii(bytes, start, len) {
  return String.fromCharCode(...bytes.slice(start, start + len));
}

function buildByteLevelBpeTokenizerJson() {
  // Byte-level UTF-8 representation of "你" (E4 BD A0) -> "ä½ł", "好" (E5 A5 BD) -> "å¥½"
  // Using GPT-2 bytes_to_unicode:
  // 0x20 (' ') -> U+0120 ('Ġ'), 0xA0 -> U+0142 ('ł'), 0xAD -> U+0143 ('Ń')
  // Printable Latin-1 0xA1..0xAC, 0xAE..0xFF stay themselves:
  // 0xE4 -> 'ä', 0xBD -> '½', 0xA0 -> 'ł'
  // 0xE5 -> 'å', 0xA5 -> '¥', 0xBD -> '½'
  const vocab = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "ä": 3,
    "½": 4,
    "ł": 5,
    "ä½": 6,
    "ä½ł": 7, // full "你" merged
    "å": 8,
    "¥": 9,
    "å¥": 10, // "好" intentionally split into "å¥" + "½" (2 subword tokens for 1 Hanzi!)
    "Ġ": 11,
    "h": 12,
    "e": 13,
    "l": 14,
    "o": 15,
    "he": 16,
    "lo": 17,
    "Ġw": 18,
    "r": 19,
    "d": 20,
    "w": 21,
    "Ġwo": 22,
    "rl": 23,
    "rld": 24,
  };

  // Mix of tuple merges (ModernBERT/tokenizers >=0.20) and string merges
  const merges = [
    ["ä", "½"],
    ["ä½", "ł"],
    ["å", "¥"],
    ["h", "e"],
    ["l", "o"],
    ["Ġ", "w"],
    ["Ġw", "o"],
    ["r", "l"],
    ["rl", "d"],
  ];

  return {
    version: "1.0",
    added_tokens: [
      { id: 0, content: "[UNK]", special: true },
      { id: 1, content: "[CLS]", special: true },
      { id: 2, content: "[SEP]", special: true },
    ],
    normalizer: { type: "NFC" },
    pre_tokenizer: {
      type: "ByteLevel",
      add_prefix_space: false,
      trim_offsets: true,
      use_regex: true,
    },
    post_processor: {
      type: "TemplateProcessing",
      single: [
        { SpecialToken: { id: "[CLS]", type_id: 0 } },
        { Sequence: { id: "A", type_id: 0 } },
        { SpecialToken: { id: "[SEP]", type_id: 0 } },
      ],
      special_tokens: {
        "[CLS]": { id: "[CLS]", ids: [1], tokens: ["[CLS]"] },
        "[SEP]": { id: "[SEP]", ids: [2], tokens: ["[SEP]"] },
      },
    },
    model: {
      type: "BPE",
      unk_token: "[UNK]",
      vocab,
      merges,
    },
  };
}

test("encodeWavPcm16 writes exact 44-byte RIFF/WAVE PCM16 mono header and clamps samples", () => {
  const sampleRate = 24000;
  const pcm = new Float32Array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, Number.NaN, Infinity]);
  const wav = encodeWavPcm16(pcm, sampleRate);

  assert.ok(wav instanceof Uint8Array);
  assert.equal(wav.byteLength, 44 + pcm.length * 2);

  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  assert.equal(readAscii(wav, 0, 4), "RIFF");
  assert.equal(view.getUint32(4, true), 36 + pcm.length * 2);
  assert.equal(readAscii(wav, 8, 4), "WAVE");
  assert.equal(readAscii(wav, 12, 4), "fmt ");
  assert.equal(view.getUint32(16, true), 16);
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // mono
  assert.equal(view.getUint32(24, true), sampleRate);
  assert.equal(view.getUint32(28, true), sampleRate * 2); // byteRate
  assert.equal(view.getUint16(32, true), 2); // blockAlign
  assert.equal(view.getUint16(34, true), 16); // bitsPerSample
  assert.equal(readAscii(wav, 36, 4), "data");
  assert.equal(view.getUint32(40, true), pcm.length * 2);

  // Sample values: clamped to int16 [-32768, 32767], non-finite -> 0
  assert.equal(view.getInt16(44 + 0, true), -32768);
  assert.equal(view.getInt16(44 + 2, true), -32768);
  assert.equal(view.getInt16(44 + 4, true), -16384);
  assert.equal(view.getInt16(44 + 6, true), 0);
  assert.equal(view.getInt16(44 + 8, true), 16384);
  assert.equal(view.getInt16(44 + 10, true), 32767);
  assert.equal(view.getInt16(44 + 12, true), 32767);
  assert.equal(view.getInt16(44 + 14, true), 0);
  assert.equal(view.getInt16(44 + 16, true), 0);

  // Empty PCM yields exact 44-byte valid WAV header
  const emptyWav = encodeWavPcm16(new Float32Array(0), 24000);
  assert.equal(emptyWav.byteLength, 44);
  const emptyView = new DataView(emptyWav.buffer, emptyWav.byteOffset, emptyWav.byteLength);
  assert.equal(emptyView.getUint32(40, true), 0);
});

test("loadTokenizer supports ByteLevel BPE and WordPiece with accurate character offsets", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-tok-"));
  t.after(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  // 1. ByteLevel BPE (ModernBERT style, including split UTF-8 Hanzi & English subwords)
  const bpePath = join(dir, "bpe-tokenizer.json");
  await writeFile(bpePath, JSON.stringify(buildByteLevelBpeTokenizerJson()), "utf8");
  const bpe = await loadTokenizer(bpePath);
  assert.equal(bpe.clsId, 1);
  assert.equal(bpe.sepId, 2);
  assert.equal(bpe.unkId, 0);

  const bpeText = "你好 helo world";
  const bpeEnc = bpe.encodeWithOffsets(bpeText);
  assert.ok(bpeEnc.inputIds instanceof BigInt64Array);
  assert.ok(bpeEnc.attentionMask instanceof BigInt64Array);
  assert.equal(bpeEnc.inputIds.length, bpeEnc.attentionMask.length);
  assert.equal(bpeEnc.inputIds.length, bpeEnc.offsets.length);
  assert.equal(bpeEnc.inputIds.length, bpeEnc.specials.length);

  // [CLS] ... [SEP]
  assert.equal(bpeEnc.inputIds[0], 1n);
  assert.equal(bpeEnc.specials[0], true);
  assert.equal(bpeEnc.inputIds[bpeEnc.inputIds.length - 1], 2n);
  assert.equal(bpeEnc.specials[bpeEnc.specials.length - 1], true);

  // "你" merged to single token id=7 at [0, 1]
  assert.equal(bpeEnc.inputIds[1], 7n);
  assert.deepEqual(bpeEnc.offsets[1], [0, 1]);

  // "好" split into 2 byte-level tokens (10="å¥", 4="½"), both mapping to char offset [1, 2]!
  assert.equal(bpeEnc.inputIds[2], 10n);
  assert.deepEqual(bpeEnc.offsets[2], [1, 2]);
  assert.equal(bpeEnc.inputIds[3], 4n);
  assert.deepEqual(bpeEnc.offsets[3], [1, 2]);

  // Non-special tokens cover "world"
  const worldStart = bpeText.indexOf("world");
  const worldEnd = worldStart + "world".length;
  const worldTokens = bpeEnc.offsets
    .map((off, idx) => ({ off, idx, special: bpeEnc.specials[idx] }))
    .filter(({ off, special }) => !special && Math.min(off[1], worldEnd) > Math.max(off[0], worldStart));
  assert.equal(worldTokens.length, 2, `expected 'world' to split into 2 BPE tokens, got ${JSON.stringify(worldTokens)}`);

  // 2. WordPiece (BERT style with lowercase + ## subwords)
  const wpPath = join(dir, "wp-tokenizer.json");
  await writeFile(wpPath, JSON.stringify(buildMiniWordPieceTokenizerJson()), "utf8");
  const wp = await loadTokenizer(wpPath);
  assert.equal(wp.clsId, 2);
  assert.equal(wp.sepId, 3);
  assert.equal(wp.unkId, 1);

  const wpText = "你好 Hello world";
  const wpEnc = wp.encodeWithOffsets(wpText);
  // [CLS]=2, 你=4, 好=5, hel=18, ##lo=19, world=20, [SEP]=3
  assert.deepEqual(Array.from(wpEnc.inputIds, Number), [2, 4, 5, 18, 19, 20, 3]);
  assert.deepEqual(wpEnc.specials, [true, false, false, false, false, false, true]);
  assert.deepEqual(wpEnc.offsets[1], [0, 1]);
  assert.deepEqual(wpEnc.offsets[2], [1, 2]);
  assert.deepEqual(wpEnc.offsets[3], [3, 6]);
  assert.deepEqual(wpEnc.offsets[4], [6, 8]);
  assert.deepEqual(wpEnc.offsets[5], [9, 14]);

  // 3. Metaspace BPE with legacy space-separated string merges & <s>/</s> post-processing
  const metaPath = join(dir, "meta-bpe-tokenizer.json");
  await writeFile(
    metaPath,
    JSON.stringify({
      version: "1.0",
      added_tokens: [
        { id: 0, content: "<unk>", special: true },
        { id: 1, content: "<s>", special: true },
        { id: 2, content: "</s>", special: true },
      ],
      normalizer: { type: "Sequence", normalizers: [{ type: "NFC" }, { type: "Lowercase" }] },
      pre_tokenizer: { type: "Metaspace", replacement: "▁", prepend_scheme: "always" },
      post_processor: {
        type: "RobertaProcessing",
        cls: ["<s>", 1],
        sep: ["</s>", 2],
      },
      model: {
        type: "BPE",
        unk_token: "<unk>",
        vocab: {
          "<unk>": 0,
          "<s>": 1,
          "</s>": 2,
          "▁": 3,
          a: 4,
          p: 5,
          i: 6,
          "▁a": 7,
          "▁ap": 8,
          "▁api": 9,
          "你": 10,
          "▁你": 11,
        },
        merges: ["▁ a", "▁a p", "▁ap i", "▁ 你"],
      },
    }),
    "utf8",
  );
  const meta = await loadTokenizer(metaPath);
  assert.equal(meta.clsId, 1);
  assert.equal(meta.sepId, 2);
  const metaEnc = meta.encodeWithOffsets("你 API");
  assert.deepEqual(Array.from(metaEnc.inputIds, Number), [1, 11, 9, 2]);
  assert.deepEqual(metaEnc.offsets[1], [0, 1]);
  assert.deepEqual(metaEnc.offsets[2], [1, 5]);
});

test("alignBertFeatures averages multi-token groups and expands by word2ph with zero sentinels", () => {
  const hiddenSize = 4;
  // seqLen = 5: [CLS]=row0, tok1=row1, tok2=row2, tok3=row3, [SEP]=row4
  const hidden = new Float32Array([
    9, 9, 9, 9, // row 0 ([CLS])
    1, 2, 3, 4, // row 1
    3, 6, 9, 12, // row 2
    10, 20, 30, 40, // row 3
    8, 8, 8, 8, // row 4 ([SEP])
  ]);
  // 2 units: unit 0 pools [1, 2] -> mean [2, 4, 6, 8]; unit 1 takes [3] -> [10, 20, 30, 40]
  // word2ph: [1 (sop), 4 (unit0), 3 (unit1), 1 (eop)] -> total phones = 9
  const groups = [[1, 2], [3]];
  const word2ph = [1, 4, 3, 1];
  const aligned = alignBertFeatures(hidden, 5, hiddenSize, groups, word2ph);

  assert.ok(aligned instanceof Float32Array);
  assert.equal(aligned.length, 9 * hiddenSize);

  const row = (r) => Array.from(aligned.slice(r * hiddenSize, (r + 1) * hiddenSize));
  assert.deepEqual(row(0), [0, 0, 0, 0]); // sop sentinel = zeros
  for (let r = 1; r <= 4; r += 1) {
    assert.deepEqual(row(r), [2, 4, 6, 8]);
  }
  for (let r = 5; r <= 7; r += 1) {
    assert.deepEqual(row(r), [10, 20, 30, 40]);
  }
  assert.deepEqual(row(8), [0, 0, 0, 0]); // eop sentinel = zeros

  // Mismatched group length throws
  assert.throws(
    () => alignBertFeatures(hidden, 5, hiddenSize, [[1]], word2ph),
    /groups|word2ph/i,
  );
});

test("Seam 5: createSynthesizer loads ONNX fixture dir, runs BERT+VITS synthesis, WAV, streaming & AbortSignal", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-rt-"));
  let synth = null;
  let synthNoBert = null;
  let synthDml = null;

  t.after(async () => {
    // Explicit handle release BEFORE removing temp dir (Windows EBUSY safety)
    await synth?.close();
    await synthNoBert?.close();
    await synthDml?.close();
    await rm(dir, { recursive: true, force: true });
  });

  const fullDir = join(dir, "full");
  const acousticOnlyDir = join(dir, "acoustic-only");
  await writeMiniModelDir(fullDir, { includeBert: true, hopLength: 16, bertChannels: 8, speakerChannels: 16 });
  await writeMiniModelDir(acousticOnlyDir, { includeBert: false, hopLength: 16, bertChannels: 8, speakerChannels: 16 });

  // 1. Full BERT + VITS synthesizer
  synth = await createSynthesizer({ modelDir: fullDir, provider: "cpu", intraOpNumThreads: 2 });
  assert.deepEqual(synth.listVoices().sort(), ["default", "narrator"]);
  assert.equal(synth.hasBert, true);

  const text = "你好，帮我把 API v0.1.39 的 PR 合并一下。";
  const expectedG2p = textToPhones(text);
  const res1 = await synth.synthesize(text, {
    noiseScale: 0,
    noiseScaleW: 0,
    sdpRatio: 0,
    lengthScale: 1.0,
  });
  const res2 = await synth.synthesize(text, {
    noiseScale: 0,
    noiseScaleW: 0,
    sdpRatio: 0,
    lengthScale: 1.0,
  });

  assert.ok(res1.pcm instanceof Float32Array);
  assert.ok(res1.durations instanceof Float32Array);
  assert.equal(res1.sampleRate, 24000);
  assert.equal(res1.durations.length, expectedG2p.phoneIds.length);
  const totalFrames = res1.durations.reduce((acc, v) => acc + v, 0);
  assert.equal(res1.pcm.length, totalFrames * 16);
  assert.ok(res1.durationSec > 0);
  assert.ok(res1.inferSec >= 0);
  assert.ok(Number.isFinite(res1.rtf) && res1.rtf >= 0);
  assert.deepEqual(res1.pcm, res2.pcm, "deterministic synthesis must match bit-for-bit");

  // WAV encoding from real synthesized PCM
  const wav = encodeWavPcm16(res1.pcm, res1.sampleRate);
  assert.equal(wav.byteLength, 44 + res1.pcm.length * 2);
  assert.equal(readAscii(wav, 0, 4), "RIFF");
  assert.equal(readAscii(wav, 8, 4), "WAVE");

  // lengthScale changes output audio length proportionally
  const slower = await synth.synthesize(text, {
    noiseScale: 0,
    noiseScaleW: 0,
    sdpRatio: 0,
    lengthScale: 2.0,
  });
  assert.equal(slower.pcm.length, res1.pcm.length * 2);

  // Voice switching produces distinct audio; unknown voice throws
  const narratorRes = await synth.synthesize(text, {
    voice: "narrator",
    noiseScale: 0,
    noiseScaleW: 0,
    sdpRatio: 0,
  });
  assert.notDeepEqual(narratorRes.pcm, res1.pcm, "different speaker embeddings must change audio");
  await assert.rejects(() => synth.synthesize(text, { voice: "unknown_voice" }), /voice/i);

  // Empty text returns zero-length PCM cleanly
  const emptyRes = await synth.synthesize("   ");
  assert.equal(emptyRes.pcm.length, 0);
  assert.equal(emptyRes.durationSec, 0);

  // Pre-aborted AbortSignal rejects cleanly with AbortError in synthesize()
  const preAborted = new AbortController();
  preAborted.abort();
  await assert.rejects(
    () => synth.synthesize(text, { signal: preAborted.signal }),
    (err) => err?.name === "AbortError",
  );

  // 2. Streaming synthesis + AbortSignal barge-in
  const multiClause = "第一句你好。第二句测试流式输出！第三句应该被打断？";
  const allChunks = [];
  for await (const chunk of synth.synthesizeStream(multiClause)) {
    allChunks.push(chunk);
  }
  assert.equal(allChunks.length, 3);
  for (let i = 0; i < allChunks.length; i += 1) {
    assert.equal(allChunks[i].index, i);
    assert.equal(allChunks[i].total, 3);
    assert.equal(allChunks[i].sampleRate, 24000);
    assert.ok(allChunks[i].pcm instanceof Float32Array && allChunks[i].pcm.length > 0);
    assert.ok(allChunks[i].durationSec > 0);
    assert.ok(allChunks[i].inferSec >= 0);
  }

  const bargeController = new AbortController();
  const bargeChunks = [];
  for await (const chunk of synth.synthesizeStream(multiClause, {
    signal: bargeController.signal,
  })) {
    bargeChunks.push(chunk);
    bargeController.abort(); // user interrupts after first clause
  }
  assert.equal(bargeChunks.length, 1, "AbortSignal must stop remaining clauses immediately");
  assert.equal(bargeChunks[0].index, 0);

  // Pre-aborted stream yields zero chunks without throwing
  const preStreamChunks = [];
  for await (const chunk of synth.synthesizeStream(multiClause, {
    signal: preAborted.signal,
  })) {
    preStreamChunks.push(chunk);
  }
  assert.equal(preStreamChunks.length, 0);

  // 3. Acoustic-only bundle (no modernbert.onnx) falls back cleanly to zero BERT features
  synthNoBert = await createSynthesizer({ modelDir: acousticOnlyDir, provider: "cpu" });
  assert.equal(synthNoBert.hasBert, false);
  const noBertRes = await synthNoBert.synthesize(text, {
    noiseScale: 0,
    noiseScaleW: 0,
    sdpRatio: 0,
  });
  assert.equal(noBertRes.pcm.length, res1.pcm.length);
  assert.notDeepEqual(
    noBertRes.pcm,
    res1.pcm,
    "BERT-enabled model must inject non-zero aligned BERT features compared to zero fallback",
  );

  // 4. DML provider resolves (uses dml when available, or gracefully falls back to cpu) with BERT + VITS
  synthDml = await createSynthesizer({ modelDir: fullDir, provider: "dml" });
  assert.ok(synthDml.provider === "dml" || synthDml.provider === "cpu");
  assert.equal(synthDml.hasBert, true);
  const dmlRes = await synthDml.synthesize("你好");
  assert.ok(dmlRes.pcm.length > 0);

  // 5. close() is idempotent and prevents further calls
  await synthDml.close();
  await synthDml.close();
  await assert.rejects(() => synthDml.synthesize("你好"), /closed/i);
  synthDml = null;
});

test("Split pre-tokenizer supports invert, all 5 behaviors, ModernBERT (?i:...) + ByteLevel, and rejects invalid regex", () => {
  function makeSplitWordTokenizer(preTokenizer, vocabWords) {
    const vocab = { "[UNK]": 0 };
    for (const w of vocabWords) {
      if (vocab[w] === undefined) {
        vocab[w] = Object.keys(vocab).length;
      }
    }
    return {
      vocab,
      tok: createTokenizerFromJson({
        version: "1.0",
        added_tokens: [{ id: 0, content: "[UNK]", special: true }],
        normalizer: null,
        pre_tokenizer: preTokenizer,
        post_processor: { type: "TemplateProcessing", single: [{ Sequence: { id: "A", type_id: 0 } }] },
        model: { type: "WordPiece", unk_token: "[UNK]", vocab },
      }),
    };
  }

  function decodeSplitPieces(preTokenizer, text, expectedPieces) {
    const { vocab, tok } = makeSplitWordTokenizer(preTokenizer, expectedPieces);
    const enc = tok.encodeWithOffsets(text);
    const actualPieces = enc.offsets.map(([s, e]) => text.slice(s, e));
    assert.deepEqual(actualPieces, expectedPieces);
    // Every piece must match its exact vocab entry (no [UNK]=0)
    assert.deepEqual(
      Array.from(enc.inputIds, Number),
      expectedPieces.map((w) => vocab[w]),
    );
  }

  // 1. Canonical HuggingFace Split semantics with invert: false on "the-final--countdown"
  const sample = "the-final--countdown";
  decodeSplitPieces(
    { type: "Split", pattern: { String: "-" }, behavior: "Removed", invert: false },
    sample,
    ["the", "final", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { String: "-" }, behavior: "Isolated", invert: false },
    sample,
    ["the", "-", "final", "-", "-", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { String: "-" }, behavior: "MergedWithPrevious", invert: false },
    sample,
    ["the-", "final-", "-", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { String: "-" }, behavior: "MergedWithNext", invert: false },
    sample,
    ["the", "-final", "-", "-countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { String: "-" }, behavior: "Contiguous", invert: false },
    sample,
    ["the", "-", "final", "--", "countdown"],
  );

  // 2. Inverted Split (invert: true) with regex matching words: non-matches act as delimiters
  decodeSplitPieces(
    { type: "Split", pattern: { Regex: "[a-z]+" }, behavior: "Removed", invert: true },
    sample,
    ["the", "final", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { Regex: "[a-z]+" }, behavior: "Isolated", invert: true },
    sample,
    ["the", "-", "final", "--", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { Regex: "[a-z]+" }, behavior: "MergedWithPrevious", invert: true },
    sample,
    ["the-", "final--", "countdown"],
  );
  decodeSplitPieces(
    { type: "Split", pattern: { Regex: "[a-z]+" }, behavior: "MergedWithNext", invert: true },
    sample,
    ["the", "-final", "--countdown"],
  );
  // Consecutive inverted delimiters (e.g. non-matching chunks adjacent after regex splits)
  decodeSplitPieces(
    { type: "Split", pattern: { Regex: "\\p{L}+" }, behavior: "Contiguous", invert: true },
    "foo12bar",
    ["foo", "12", "bar"],
  );

  // 3. ModernBERT-style Sequence(Split with (?i:...) + \p{L} + \p{N}, ByteLevel use_regex: false)
  const modernBertVocab = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    I: 3,
    t: 4,
    It: 5,
    "'": 6,
    S: 7,
    "'S": 8,
    "Ġ": 9,
    "1": 10,
    "2": 11,
    "3": 12,
    "4": 13,
    "5": 14,
    "12": 15,
    "123": 16,
    "45": 17,
    "ä": 18,
    "½": 19,
    "ł": 20,
    "ä½": 21,
    "ä½ł": 22,
    "Ġä½ł": 23,
  };
  const modernBertTok = createTokenizerFromJson({
    version: "1.0",
    added_tokens: [
      { id: 0, content: "[UNK]", special: true },
      { id: 1, content: "[CLS]", special: true },
      { id: 2, content: "[SEP]", special: true },
    ],
    normalizer: null,
    pre_tokenizer: {
      type: "Sequence",
      pretokenizers: [
        {
          type: "Split",
          pattern: {
            Regex:
              "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
          },
          behavior: "Isolated",
          invert: false,
        },
        {
          type: "ByteLevel",
          add_prefix_space: false,
          trim_offsets: true,
          use_regex: false,
        },
      ],
    },
    post_processor: {
      type: "TemplateProcessing",
      single: [
        { SpecialToken: { id: "[CLS]", type_id: 0 } },
        { Sequence: { id: "A", type_id: 0 } },
        { SpecialToken: { id: "[SEP]", type_id: 0 } },
      ],
      special_tokens: {
        "[CLS]": { id: "[CLS]", ids: [1], tokens: ["[CLS]"] },
        "[SEP]": { id: "[SEP]", ids: [2], tokens: ["[SEP]"] },
      },
    },
    model: {
      type: "BPE",
      unk_token: "[UNK]",
      vocab: modernBertVocab,
      merges: [
        ["I", "t"],
        ["'", "S"],
        ["1", "2"],
        ["12", "3"],
        ["4", "5"],
        ["ä", "½"],
        ["ä½", "ł"],
        ["Ġ", "ä½ł"],
      ],
    },
  });

  // "It'S 12345 你" -> [CLS], "It", "'S", " ", "123", "45", " 你", [SEP]
  const text = "It'S 12345 你";
  const enc = modernBertTok.encodeWithOffsets(text);
  assert.deepEqual(Array.from(enc.inputIds, Number), [1, 5, 8, 9, 16, 17, 23, 2]);
  assert.deepEqual(enc.offsets, [
    [0, 0], // [CLS]
    [0, 2], // "It"
    [2, 4], // "'S" (matched via translated (?i:'s|...))
    [4, 5], // " "
    [5, 8], // "123"
    [8, 10], // "45"
    [11, 12], // " 你" with trim_offsets=true -> [11, 12]
    [0, 0], // [SEP]
  ]);

  // 4. Invalid regex patterns in Split must throw descriptive errors (never silently swallowed)
  for (const badPattern of ["[unclosed", "(?invalid:foo)", "(?i:unclosed"]) {
    assert.throws(
      () =>
        createTokenizerFromJson({
          version: "1.0",
          normalizer: null,
          pre_tokenizer: {
            type: "Split",
            pattern: { Regex: badPattern },
            behavior: "Isolated",
            invert: false,
          },
          model: { type: "WordPiece", unk_token: "[UNK]", vocab: { "[UNK]": 0 } },
        }),
      /Failed to compile Split pre-tokenizer regex pattern/i,
    );
  }
});

test("createSynthesizer provider='dml' attempts DML-only first, releases partial session on failure, and falls back to CPU for both BERT+VITS", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-dml-fb-"));
  const synths = [];
  t.after(async () => {
    for (const s of synths) {
      await s?.close();
    }
    await rm(dir, { recursive: true, force: true });
  });

  const fullDir = join(dir, "full");
  await writeMiniModelDir(fullDir, { includeBert: true, hopLength: 16, bertChannels: 8, speakerChannels: 16 });
  const realOrt = await import("onnxruntime-node");

  // Scenario A: DML fails immediately on first session (vits) -> both fall back to CPU
  const attemptsA = [];
  const ortFailAllDml = {
    Tensor: realOrt.Tensor,
    InferenceSession: {
      async create(modelPath, options) {
        attemptsA.push({ modelPath, providers: [...options.executionProviders] });
        if (options.executionProviders.includes("dml")) {
          throw new Error("Simulated DML EP unavailable");
        }
        return realOrt.InferenceSession.create(modelPath, options);
      },
    },
  };

  const synthA = await createSynthesizer({
    modelDir: fullDir,
    provider: "dml",
    ort: ortFailAllDml,
  });
  synths.push(synthA);

  assert.equal(synthA.provider, "cpu");
  assert.equal(synthA.hasBert, true);
  assert.deepEqual(attemptsA[0].providers, ["dml"], "must attempt DML-only without silent cpu fallback");
  assert.deepEqual(attemptsA[1].providers, ["cpu"]);
  assert.deepEqual(attemptsA[2].providers, ["cpu"]);
  const resA = await synthA.synthesize("你好", { noiseScale: 0, noiseScaleW: 0, sdpRatio: 0 });
  assert.ok(resA.pcm.length > 0);

  // Scenario B: DML succeeds on vits, fails on modernbert -> vits DML session is released, then BOTH fall back to CPU
  const attemptsB = [];
  let partialDmlReleased = false;
  const ortFailSecondDml = {
    Tensor: realOrt.Tensor,
    InferenceSession: {
      async create(modelPath, options) {
        attemptsB.push({ modelPath, providers: [...options.executionProviders] });
        if (options.executionProviders.includes("dml")) {
          if (modelPath.endsWith("modernbert.onnx")) {
            throw new Error("Simulated DML failure on ModernBERT");
          }
          // Return a real CPU session wrapped to observe release() on partial DML rollback
          const realSession = await realOrt.InferenceSession.create(modelPath, {
            executionProviders: ["cpu"],
          });
          return {
            run: (...args) => realSession.run(...args),
            async release() {
              partialDmlReleased = true;
              await realSession.release();
            },
          };
        }
        return realOrt.InferenceSession.create(modelPath, options);
      },
    },
  };

  const synthB = await createSynthesizer({
    modelDir: fullDir,
    provider: "dml",
    ort: ortFailSecondDml,
  });
  synths.push(synthB);

  assert.equal(partialDmlReleased, true, "already-created VITS DML session must be released before CPU fallback");
  assert.equal(synthB.provider, "cpu");
  assert.equal(synthB.hasBert, true);
  assert.deepEqual(
    attemptsB.map((a) => a.providers),
    [["dml"], ["dml"], ["cpu"], ["cpu"]],
  );
  const resB = await synthB.synthesize("你好", { noiseScale: 0, noiseScaleW: 0, sdpRatio: 0 });
  assert.deepEqual(resB.pcm, resA.pcm);
});

test("resolveProviderCandidates covers auto/explicit cross-platform chains and RangeError validation", () => {
  assert.deepEqual(SUPPORTED_PROVIDERS, ["auto", "cpu", "dml", "cuda", "coreml"]);

  // auto on win32
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "win32" }),
    [
      { provider: "dml", ep: "dml", deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "win32", deviceId: 1 }),
    [
      { provider: "dml", ep: { name: "dml", deviceId: 1 }, deviceId: 1 },
      { provider: "dml", ep: "dml", deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "win32", deviceId: 0 }),
    [
      { provider: "dml", ep: { name: "dml", deviceId: 0 }, deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );

  // auto on linux
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "linux" }),
    [
      { provider: "cuda", ep: "cuda", deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "linux", deviceId: 2 }),
    [
      { provider: "cuda", ep: { name: "cuda", deviceId: 2 }, deviceId: 2 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );

  // auto on darwin -> conservative cpu
  assert.deepEqual(
    resolveProviderCandidates("auto", { platform: "darwin" }),
    [{ provider: "cpu", ep: "cpu", deviceId: null }],
  );

  // explicit dml / cuda / coreml
  assert.deepEqual(
    resolveProviderCandidates("dml", { deviceId: 1 }),
    [
      { provider: "dml", ep: { name: "dml", deviceId: 1 }, deviceId: 1 },
      { provider: "dml", ep: "dml", deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );
  assert.deepEqual(
    resolveProviderCandidates("cuda", { deviceId: 0 }),
    [
      { provider: "cuda", ep: { name: "cuda", deviceId: 0 }, deviceId: 0 },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );
  assert.deepEqual(
    resolveProviderCandidates("coreml"),
    [
      { provider: "coreml", ep: "coreml", deviceId: null },
      { provider: "cpu", ep: "cpu", deviceId: null },
    ],
  );

  // Invalid provider & deviceId throw RangeError
  for (const badProvider of ["vulkan", "", "gpu", 123, null]) {
    assert.throws(() => resolveProviderCandidates(badProvider), RangeError);
  }
  for (const badDev of [-1, 1.5, NaN, Infinity, "0", true]) {
    assert.throws(() => resolveProviderCandidates("auto", { deviceId: badDev }), RangeError);
  }
});

test("createSynthesizer cross-platform auto/cuda/coreml fallback chains and session cleanup", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-xp-ep-"));
  const synths = [];
  t.after(async () => {
    for (const s of synths) {
      await s?.close();
    }
    await rm(dir, { recursive: true, force: true });
  });

  const fullDir = join(dir, "full");
  await writeMiniModelDir(fullDir, { includeBert: true, hopLength: 16, bertChannels: 8, speakerChannels: 16 });
  const realOrt = await import("onnxruntime-node");

  function makeMockOrt({ failPredicate, partialFailPredicate }) {
    const attempts = [];
    let releasedPartialCount = 0;
    const ort = {
      Tensor: realOrt.Tensor,
      InferenceSession: {
        async create(modelPath, options) {
          const ep = options.executionProviders[0];
          attempts.push({ modelPath, ep });
          if (failPredicate?.(ep, modelPath)) {
            throw new Error(`Simulated EP failure for ${JSON.stringify(ep)}`);
          }
          if (partialFailPredicate?.(ep, modelPath)) {
            throw new Error(`Simulated partial EP failure on ${modelPath}`);
          }
          const realSession = await realOrt.InferenceSession.create(modelPath, {
            executionProviders: ["cpu"],
          });
          return {
            run: (...args) => realSession.run(...args),
            async release() {
              if (ep !== "cpu") releasedPartialCount += 1;
              await realSession.release();
            },
          };
        },
      },
    };
    return { ort, attempts, getReleasedPartialCount: () => releasedPartialCount };
  }

  // 1. win32 auto with deviceId=1: discrete DML (partial fail) -> default DML (fail) -> CPU
  const mWin3Tier = makeMockOrt({
    partialFailPredicate: (ep, p) => typeof ep === "object" && ep.name === "dml" && ep.deviceId === 1 && p.endsWith("modernbert.onnx"),
    failPredicate: (ep) => ep === "dml",
  });
  const sWinCpu = await createSynthesizer({
    modelDir: fullDir,
    provider: "auto",
    deviceId: 1,
    platform: "win32",
    ort: mWin3Tier.ort,
  });
  synths.push(sWinCpu);
  assert.equal(sWinCpu.provider, "cpu");
  assert.equal(sWinCpu.deviceId, null);
  assert.equal(mWin3Tier.getReleasedPartialCount(), 1, "partial discrete DML session must be released");
  assert.deepEqual(
    mWin3Tier.attempts.map((a) => a.ep),
    [
      { name: "dml", deviceId: 1 },
      { name: "dml", deviceId: 1 },
      "dml",
      "cpu",
      "cpu",
    ],
  );

  // 2. win32 auto with deviceId=1: discrete DML fails -> default DML succeeds (deviceId=0)
  const mWinTier2 = makeMockOrt({
    failPredicate: (ep) => typeof ep === "object" && ep.name === "dml" && ep.deviceId === 1,
  });
  const sWinIgpu = await createSynthesizer({
    modelDir: fullDir,
    provider: "auto",
    deviceId: 1,
    platform: "win32",
    ort: mWinTier2.ort,
  });
  synths.push(sWinIgpu);
  assert.equal(sWinIgpu.provider, "dml");
  assert.equal(sWinIgpu.deviceId, 0);
  assert.deepEqual(
    mWinTier2.attempts.map((a) => a.ep),
    [{ name: "dml", deviceId: 1 }, "dml", "dml"],
  );

  // 3. linux auto: CUDA succeeds with explicit deviceId=1
  const mLinuxOk = makeMockOrt({});
  const sLinuxCuda = await createSynthesizer({
    modelDir: fullDir,
    provider: "auto",
    deviceId: 1,
    platform: "linux",
    ort: mLinuxOk.ort,
  });
  synths.push(sLinuxCuda);
  assert.equal(sLinuxCuda.provider, "cuda");
  assert.equal(sLinuxCuda.deviceId, 1);
  assert.deepEqual(
    mLinuxOk.attempts.map((a) => a.ep),
    [
      { name: "cuda", deviceId: 1 },
      { name: "cuda", deviceId: 1 },
    ],
  );

  // 4. linux auto: CUDA fails -> CPU fallback
  const mLinuxFb = makeMockOrt({
    failPredicate: (ep) => ep === "cuda",
  });
  const sLinuxCpu = await createSynthesizer({
    modelDir: fullDir,
    provider: "auto",
    platform: "linux",
    ort: mLinuxFb.ort,
  });
  synths.push(sLinuxCpu);
  assert.equal(sLinuxCpu.provider, "cpu");
  assert.equal(sLinuxCpu.deviceId, null);
  assert.deepEqual(mLinuxFb.attempts.map((a) => a.ep), ["cuda", "cpu", "cpu"]);

  // 5. darwin auto: directly CPU (never attempts coreml)
  const mDarwin = makeMockOrt({});
  const sDarwin = await createSynthesizer({
    modelDir: fullDir,
    provider: "auto",
    platform: "darwin",
    ort: mDarwin.ort,
  });
  synths.push(sDarwin);
  assert.equal(sDarwin.provider, "cpu");
  assert.equal(sDarwin.deviceId, null);
  assert.deepEqual(mDarwin.attempts.map((a) => a.ep), ["cpu", "cpu"]);

  // 6. explicit coreml: success AND failure fallback to CPU
  const mCoremlOk = makeMockOrt({});
  const sCoremlOk = await createSynthesizer({
    modelDir: fullDir,
    provider: "coreml",
    platform: "darwin",
    ort: mCoremlOk.ort,
  });
  synths.push(sCoremlOk);
  assert.equal(sCoremlOk.provider, "coreml");
  assert.equal(sCoremlOk.deviceId, null);
  assert.deepEqual(mCoremlOk.attempts.map((a) => a.ep), ["coreml", "coreml"]);

  const mCoremlFb = makeMockOrt({
    partialFailPredicate: (ep, p) => ep === "coreml" && p.endsWith("modernbert.onnx"),
  });
  const sCoremlFb = await createSynthesizer({
    modelDir: fullDir,
    provider: "coreml",
    platform: "darwin",
    ort: mCoremlFb.ort,
  });
  synths.push(sCoremlFb);
  assert.equal(sCoremlFb.provider, "cpu");
  assert.equal(sCoremlFb.deviceId, null);
  assert.equal(mCoremlFb.getReleasedPartialCount(), 1, "partial coreml session must be released");
  assert.deepEqual(mCoremlFb.attempts.map((a) => a.ep), ["coreml", "coreml", "cpu", "cpu"]);

  // 7. Invalid provider or deviceId throws RangeError immediately
  await assert.rejects(
    () => createSynthesizer({ modelDir: fullDir, provider: "vulkan", ort: mDarwin.ort }),
    RangeError,
  );
  await assert.rejects(
    () => createSynthesizer({ modelDir: fullDir, provider: "auto", deviceId: -1, ort: mDarwin.ort }),
    RangeError,
  );
});

test("pickMelBucket and resolveDefaultIntraOpThreads compute cross-platform defaults cleanly", () => {
  assert.deepEqual(DEFAULT_DML_MEL_BUCKETS, [320, 512]);
  assert.equal(pickMelBucket(1), 320);
  assert.equal(pickMelBucket(320), 320);
  assert.equal(pickMelBucket(321), 512);
  assert.equal(pickMelBucket(512), 512);
  assert.equal(pickMelBucket(513), 640);
  assert.equal(pickMelBucket(640), 640);
  assert.equal(pickMelBucket(100, null), 100);
  assert.equal(pickMelBucket(100, []), 100);
  assert.equal(pickMelBucket(100, [64, 128, 256]), 128);

  // Adaptive CPU threads: avoids Apple Silicon 8-thread P-core oversubscription
  assert.equal(resolveDefaultIntraOpThreads("cpu", 4), 2);
  assert.equal(resolveDefaultIntraOpThreads("cpu", 8), 4);
  assert.equal(resolveDefaultIntraOpThreads("cpu", 10), 5);
  assert.equal(resolveDefaultIntraOpThreads("cpu", 12), 6);
  assert.equal(resolveDefaultIntraOpThreads("cpu", 24), 6);
  // GPU sessions cap CPU-fallback intra-op threads at 2 to prevent spinlock overhead
  assert.equal(resolveDefaultIntraOpThreads("dml", 24), 2);
  assert.equal(resolveDefaultIntraOpThreads("cuda", 16), 2);
  assert.equal(resolveDefaultIntraOpThreads("dml", 1), 1);
});

test("cfm_hift_v3 DirectML uses hybrid CPU frontend, bucket-pads tMel, slices exact PCM, and supports warmup()", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-v3-bucket-"));
  const synths = [];
  t.after(async () => {
    for (const s of synths) {
      await s?.close();
    }
    await rm(dir, { recursive: true, force: true });
  });

  // Minimal flat cfm_hift_v3 directory (dummy .onnx files since mock ORT intercepts create)
  const nMels = 4;
  const hopLength = 8;
  const bertChannels = 4;
  const speakerChannels = 6;
  const hiddenDim = 4;
  await writeFile(
    join(dir, "config.json"),
    JSON.stringify({
      architecture: "cfm_hift_v3",
      sample_rate: 24000,
      hop_length: hopLength,
      n_mels: nMels,
      bert_channels: bertChannels,
      speaker_channels: speakerChannels,
      n_vocab: 512,
      default_voice: "kbot_lin",
      mel_mean: [0, 0, 0, 0],
      mel_std: [1, 1, 1, 1],
      cfm_defaults: { n_steps: 2, cfg_scale: 0.7, temperature: 0.5 },
    }),
    "utf8",
  );
  await writeFile(
    join(dir, "speakers.json"),
    JSON.stringify({ kbot_lin: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] }),
    "utf8",
  );
  await writeFile(join(dir, "tokenizer.json"), JSON.stringify(buildMiniWordPieceTokenizerJson()), "utf8");
  for (const name of ["modernbert.onnx", "cfm_encoder.onnx", "cfm_estimator.onnx", "hift_vocoder.onnx"]) {
    await writeFile(join(dir, name), "mock-onnx", "utf8");
  }

  const realOrt = await import("onnxruntime-node");
  const sessionCalls = [];
  const estimatorShapes = [];
  const hiftShapes = [];
  let lastMaskPadTailAllZero = null;

  const mockOrt = {
    Tensor: realOrt.Tensor,
    InferenceSession: {
      async create(modelPath, options) {
        const file = modelPath.split(/[\\/]/).pop();
        sessionCalls.push({ file, ep: options.executionProviders[0], logSeverityLevel: options.logSeverityLevel, threads: options.intraOpNumThreads });
        return {
          async run(feeds) {
            if (file === "modernbert.onnx") {
              const seqLen = feeds.input_ids.dims[1];
              return { last_hidden_state: new realOrt.Tensor("float32", new Float32Array(seqLen * bertChannels).fill(0.25), [1, seqLen, bertChannels]) };
            }
            if (file === "cfm_encoder.onnx") {
              const numPhones = feeds.phone.dims[1];
              const tMel = Math.max(3, numPhones);
              return {
                mu_exp: new realOrt.Tensor("float32", new Float32Array(nMels * tMel).fill(0.1), [1, nMels, tMel]),
                cond_exp: new realOrt.Tensor("float32", new Float32Array(hiddenDim * tMel).fill(0.2), [1, hiddenDim, tMel]),
                mel_mask: new realOrt.Tensor("float32", new Float32Array(tMel).fill(1), [1, 1, tMel]),
                durations: new realOrt.Tensor("float32", new Float32Array(numPhones).fill(1), [1, numPhones]),
              };
            }
            if (file === "cfm_estimator.onnx") {
              const [batch, c, tPad] = feeds.x_t.dims;
              estimatorShapes.push([batch, c, tPad]);
              const mask = feeds.mel_mask.data;
              // Check padded region has mask === 0 when tPad > real tMel
              let tailZero = true;
              for (let i = Math.floor(tPad / 2); i < tPad; i += 1) {
                if (mask[i] !== 0) tailZero = false;
              }
              lastMaskPadTailAllZero = tailZero;
              return { velocity: new realOrt.Tensor("float32", new Float32Array(batch * c * tPad).fill(0.05), [batch, c, tPad]) };
            }
            if (file === "hift_vocoder.onnx") {
              const tPad = feeds.mel.dims[2];
              hiftShapes.push({ mel: [...feeds.mel.dims], noise: [...feeds.source_noise.dims] });
              const out = new Float32Array(tPad * hopLength);
              for (let i = 0; i < out.length; i += 1) out[i] = 0.25;
              return { audio: new realOrt.Tensor("float32", out, [1, out.length]) };
            }
            throw new Error(`Unexpected mock model ${file}`);
          },
          async release() {},
        };
      },
    },
  };

  // DirectML v3: hybrid CPU frontend (modernbert + cfm_encoder) + DML acoustic (cfm_estimator + hift)
  const sDml = await createSynthesizer({
    modelDir: dir,
    provider: "dml",
    deviceId: 0,
    platform: "win32",
    ort: mockOrt,
  });
  synths.push(sDml);
  assert.equal(sDml.provider, "dml");
  assert.deepEqual(sDml.melBuckets, [320, 512]);
  const epByFile = Object.fromEntries(sessionCalls.map((c) => [c.file, c.ep]));
  assert.deepEqual(epByFile, {
    "cfm_encoder.onnx": "cpu",
    "cfm_estimator.onnx": { name: "dml", deviceId: 0 },
    "hift_vocoder.onnx": { name: "dml", deviceId: 0 },
    "modernbert.onnx": "cpu",
  });
  for (const call of sessionCalls) {
    assert.equal(call.logSeverityLevel, 3, "ORT warning spam must be silenced by default");
  }

  // warmup() compiles primary bucket [320] with 1 ODE step
  const wRes = await sDml.warmup({ voice: "kbot_lin" });
  assert.equal(wRes.ok, true);
  assert.equal(wRes.aborted, false);
  assert.deepEqual(wRes.warmedBuckets, [320]);
  assert.equal(estimatorShapes.length, 1);
  assert.deepEqual(estimatorShapes[0], [2, nMels, 320]);
  assert.deepEqual(hiftShapes[0], { mel: [1, nMels, 320], noise: [1, 320 * hopLength, 9] });
  assert.equal(lastMaskPadTailAllZero, true);

  // Real synthesis pads to 320 in estimator/hift, but slices PCM back to exact tMel * hopLength!
  const g2p = textToPhones("你好");
  const expectedTMel = Math.max(3, g2p.phoneIds.length);
  const res = await sDml.synthesize("你好", { voice: "kbot_lin", seed: 7 });
  assert.equal(res.pcm.length, expectedTMel * hopLength);
  assert.deepEqual(estimatorShapes[estimatorShapes.length - 1], [2, nMels, 320]);

  // Pre-aborted warmup resolves cleanly without throwing
  const ac = new AbortController();
  ac.abort();
  const wAbort = await sDml.warmup({ signal: ac.signal });
  assert.equal(wAbort.ok, false);
  assert.equal(wAbort.aborted, true);

  // CPU provider disables bucket padding by default (no wasted CPU FLOPs)
  estimatorShapes.length = 0;
  const sCpu = await createSynthesizer({
    modelDir: dir,
    provider: "cpu",
    ort: mockOrt,
  });
  synths.push(sCpu);
  assert.equal(sCpu.melBuckets, null);
  await sCpu.synthesize("你好", { voice: "kbot_lin", seed: 7 });
  assert.deepEqual(estimatorShapes[0], [2, nMels, expectedTMel]);
});

test("cfm_hift_v3.1 prosody mode passes dp_noise, punctuation BERT features, naturalGrouping, and cross-chunk pauses", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "kbertvits-v31-prosody-"));
  const synths = [];
  t.after(async () => {
    for (const s of synths) {
      await s?.close();
    }
    await rm(dir, { recursive: true, force: true });
  });

  const nMels = 4;
  const hopLength = 8;
  const bertChannels = 4;
  const speakerChannels = 6;
  const hiddenDim = 4;

  await writeFile(
    join(dir, "config.json"),
    JSON.stringify({
      architecture: "cfm_hift_v3",
      prosody_version: 2,
      dp_type: "transformer",
      bert_punct_features: true,
      sample_rate: 24000,
      hop_length: hopLength,
      n_mels: nMels,
      bert_channels: bertChannels,
      speaker_channels: speakerChannels,
      n_vocab: 512,
      default_voice: "kbot_lin",
      mel_mean: [0, 0, 0, 0],
      mel_std: [1, 1, 1, 1],
      cfm_defaults: { n_steps: 2, cfg_scale: 0.7, temperature: 0.5, sdp_ratio: 0.35, noise_scale_w: 0.8 },
    }),
    "utf8",
  );
  await writeFile(
    join(dir, "speakers.json"),
    JSON.stringify({ kbot_lin: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] }),
    "utf8",
  );
  await writeFile(join(dir, "tokenizer.json"), JSON.stringify(buildMiniWordPieceTokenizerJson()), "utf8");
  for (const name of ["modernbert.onnx", "cfm_encoder.onnx", "cfm_estimator.onnx", "hift_vocoder.onnx"]) {
    await writeFile(join(dir, name), "mock-onnx", "utf8");
  }

  const realOrt = await import("onnxruntime-node");
  const seenEncFeeds = [];

  const mockOrt = {
    Tensor: realOrt.Tensor,
    InferenceSession: {
      async create(modelPath) {
        const file = modelPath.split(/[\\/]/).pop();
        return {
          inputNames:
            file === "cfm_encoder.onnx"
              ? ["phone", "phone_lengths", "bert", "speaker_embedding", "length_scale", "sdp_ratio", "noise_scale_w", "dp_noise"]
              : undefined,
          async run(feeds) {
            if (file === "modernbert.onnx") {
              const seqLen = feeds.input_ids.dims[1];
              return { last_hidden_state: new realOrt.Tensor("float32", new Float32Array(seqLen * bertChannels).fill(0.5), [1, seqLen, bertChannels]) };
            }
            if (file === "cfm_encoder.onnx") {
              seenEncFeeds.push({
                sdpRatio: feeds.sdp_ratio?.data?.[0],
                noiseScaleW: feeds.noise_scale_w?.data?.[0],
                dpNoise: feeds.dp_noise ? Array.from(feeds.dp_noise.data) : null,
                bert: Array.from(feeds.bert.data),
              });
              const numPhones = feeds.phone.dims[1];
              const tMel = Math.max(4, numPhones);
              return {
                mu_exp: new realOrt.Tensor("float32", new Float32Array(nMels * tMel).fill(0.1), [1, nMels, tMel]),
                cond_exp: new realOrt.Tensor("float32", new Float32Array(hiddenDim * tMel).fill(0.2), [1, hiddenDim, tMel]),
                mel_mask: new realOrt.Tensor("float32", new Float32Array(tMel).fill(1), [1, 1, tMel]),
                durations: new realOrt.Tensor("float32", new Float32Array(numPhones).fill(1), [1, numPhones]),
              };
            }
            if (file === "cfm_estimator.onnx") {
              const [batch, c, tPad] = feeds.x_t.dims;
              return { velocity: new realOrt.Tensor("float32", new Float32Array(batch * c * tPad).fill(0.05), [batch, c, tPad]) };
            }
            if (file === "hift_vocoder.onnx") {
              const tPad = feeds.mel.dims[2];
              return { audio: new realOrt.Tensor("float32", new Float32Array(tPad * hopLength).fill(0.2), [1, tPad * hopLength]) };
            }
            throw new Error(`Unexpected mock model ${file}`);
          },
          async release() {},
        };
      },
    },
  };

  const synth = await createSynthesizer({ modelDir: dir, provider: "cpu", ort: mockOrt });
  synths.push(synth);
  assert.equal(synth.config.prosody_version, 2);
  assert.equal(synth.config.bert_punct_features, true);

  // Deterministic dp_noise & non-zero punctuation BERT vector on "你好，"
  await synth.synthesize("你好，", { voice: "kbot_lin", seed: 42 });
  await synth.synthesize("你好，", { voice: "kbot_lin", seed: 42 });
  assert.equal(seenEncFeeds.length, 2);
  assert.ok(Math.abs(seenEncFeeds[0].sdpRatio - 0.35) < 1e-6);
  assert.ok(Math.abs(seenEncFeeds[0].noiseScaleW - 0.8) < 1e-6);
  assert.deepEqual(seenEncFeeds[0].dpNoise, seenEncFeeds[1].dpNoise);
  // Punctuation "," occupies the second-to-last phone (before eop) and must have non-zero BERT feature (0.5)
  const bertRows = seenEncFeeds[0].bert.length / bertChannels;
  const punctRowStart = (bertRows - 2) * bertChannels;
  assert.equal(seenEncFeeds[0].bert[punctRowStart], 0.5, "v3.1 must preserve punctuation BERT features");

  // Streaming defaults to naturalGrouping=true AND appendPause=true for prosody_version>=2
  const chunks = [];
  for await (const ch of synth.synthesizeStream("好的。马上好。\n\n第二段第一行\n第二段第二行", {
    voice: "kbot_lin",
    seed: 1,
  })) {
    chunks.push(ch);
  }
  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].clause, "好的。马上好。");
  assert.equal(chunks[0].boundary, "paragraph");
  assert.equal(chunks[0].pauseAfterMs, 480);
  assert.equal(chunks[1].clause, "第二段第一行");
  assert.equal(chunks[1].boundary, "newline");
  assert.equal(chunks[1].pauseAfterMs, 340);
  assert.equal(chunks[2].boundary, "end");
  assert.equal(chunks[2].pauseAfterMs, 0);
  // Appended 480 ms silence at 24000 Hz = 11520 extra trailing zeros on chunk 0
  assert.ok(chunks[0].pcm.length > 11520);
  assert.equal(chunks[0].pcm[chunks[0].pcm.length - 1], 0);

  // Single-shot synthesize() also preserves newline & paragraph pauses (even without trailing punct!)
  const singleMulti = await synth.synthesize("今日待办\n第一件修问题\n\n全部完成", {
    voice: "kbot_lin",
    seed: 1,
  });
  const singleJoined = await synth.synthesize("今日待办第一件修问题全部完成", {
    voice: "kbot_lin",
    seed: 1,
  });
  // Expect at least 340ms + 480ms = 820ms (~19680 samples) more silence than unseparated text
  assert.ok(singleMulti.pcm.length >= singleJoined.pcm.length + 18000);
});
