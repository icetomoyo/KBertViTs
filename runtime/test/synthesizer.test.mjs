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
  alignBertFeatures,
  createSynthesizer,
  encodeWavPcm16,
  loadTokenizer,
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

  // 4. DML provider resolves (uses dml when available, or gracefully falls back to cpu)
  synthDml = await createSynthesizer({ modelDir: acousticOnlyDir, provider: "dml" });
  assert.ok(synthDml.provider === "dml" || synthDml.provider === "cpu");
  const dmlRes = await synthDml.synthesize("你好");
  assert.ok(dmlRes.pcm.length > 0);

  // 5. close() is idempotent and prevents further calls
  await synthDml.close();
  await synthDml.close();
  await assert.rejects(() => synthDml.synthesize("你好"), /closed/i);
  synthDml = null;
});
