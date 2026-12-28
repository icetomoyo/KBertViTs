// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

import {
  G2P_SPEC_VERSION,
  SYMBOLS,
  SYMBOL_TO_ID,
  VOCAB_SIZE,
} from "../src/symbols.mjs";
import {
  computeBoundaryPauseMs,
  planSpeechChunks,
  splitClauses,
  textToPhones,
} from "../src/g2p.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const BATCH_SCRIPT = resolve(__dirname, "..", "g2p-batch.mjs");

function sum(arr) {
  return arr.reduce((acc, v) => acc + v, 0);
}

function stripBlanksAndSentinels(phones) {
  if (phones.length === 0) return [];
  assert.equal(phones[0], "sop");
  assert.equal(phones[phones.length - 1], "eop");
  const inner = phones.slice(1, -1);
  const raw = [];
  for (let i = 0; i < inner.length; i += 1) {
    if (i % 2 === 1) {
      assert.equal(inner[i], "blank", `expected blank at inner index ${i}`);
    } else {
      raw.push(inner[i]);
    }
  }
  return raw;
}

function assertAlignmentInvariants(result, label) {
  assert.equal(
    sum(result.word2ph),
    result.phoneIds.length,
    `${label}: sum(word2ph) must equal phoneIds.length`,
  );
  assert.equal(
    result.phones.length,
    result.phoneIds.length,
    `${label}: phones.length must equal phoneIds.length`,
  );
  for (const id of result.phoneIds) {
    assert.ok(
      Number.isInteger(id) && id >= 0 && id < VOCAB_SIZE,
      `${label}: phoneId ${id} out of range [0, ${VOCAB_SIZE})`,
    );
  }
  if (result.phoneIds.length > 0) {
    assert.equal(result.phoneIds[0], SYMBOL_TO_ID.sop, `${label}: must start with sop`);
    assert.equal(
      result.phoneIds[result.phoneIds.length - 1],
      SYMBOL_TO_ID.eop,
      `${label}: must end with eop`,
    );
    const rawPhones = stripBlanksAndSentinels(result.phones);
    assert.equal(
      result.phoneIds.length,
      2 * rawPhones.length + 1,
      `${label}: interleaved length must be 2*N + 1`,
    );
    const totalSegmentPhones = result.segments.reduce(
      (acc, seg) => acc + sum(seg.phoneCounts),
      0,
    );
    assert.equal(
      totalSegmentPhones,
      rawPhones.length,
      `${label}: sum of segment phoneCounts must equal raw phone count`,
    );
  }
}

test("symbol table satisfies vocab size and special token contract", () => {
  assert.equal(G2P_SPEC_VERSION, "zh_en_v1");
  assert.equal(VOCAB_SIZE, SYMBOLS.length);
  assert.ok(VOCAB_SIZE > 100 && VOCAB_SIZE <= 512, `VOCAB_SIZE=${VOCAB_SIZE} must be <= 512`);
  assert.equal(SYMBOL_TO_ID.blank, 0);
  assert.equal(SYMBOL_TO_ID.sop, 1);
  assert.equal(SYMBOL_TO_ID.eop, 2);
  assert.equal(SYMBOL_TO_ID.unk, 3);

  const unique = new Set(SYMBOLS);
  assert.equal(unique.size, SYMBOLS.length, "SYMBOLS must not contain duplicates");
  for (let i = 0; i < SYMBOLS.length; i += 1) {
    assert.equal(SYMBOL_TO_ID[SYMBOLS[i]], i);
  }
});

test("Mandarin G2P decomposes initials, zero-initial finals, apical vowels, and neutral tone", () => {
  const ai = textToPhones("爱");
  assertAlignmentInvariants(ai, "爱");
  assert.deepEqual(stripBlanksAndSentinels(ai.phones), ["ai4"]);

  const er = textToPhones("儿");
  assertAlignmentInvariants(er, "儿");
  assert.deepEqual(stripBlanksAndSentinels(er.phones), ["er2"]);

  const zhiSi = textToPhones("知丝绿雨的");
  assertAlignmentInvariants(zhiSi, "知丝绿雨的");
  const raw = stripBlanksAndSentinels(zhiSi.phones);
  assert.deepEqual(raw, ["zh", "ir1", "s", "i01", "l", "v4", "y", "v3", "d", "e5"]);
  assert.ok(!zhiSi.phoneIds.includes(SYMBOL_TO_ID.unk));
});

test("Mandarin 3rd-tone sandhi handles 2-char and 3-char consecutive 3rd tones", () => {
  const niHao = textToPhones("你好");
  assertAlignmentInvariants(niHao, "你好");
  assert.deepEqual(stripBlanksAndSentinels(niHao.phones), ["n", "i2", "h", "ao3"]);

  const zhanLanGuan = textToPhones("展览馆");
  assertAlignmentInvariants(zhanLanGuan, "展览馆");
  assert.deepEqual(stripBlanksAndSentinels(zhanLanGuan.phones), [
    "zh",
    "an2",
    "l",
    "an2",
    "g",
    "uan3",
  ]);
});

test("Mandarin '一' and '不' tone sandhi rules apply accurately", () => {
  const yiGe = textToPhones("一个");
  assertAlignmentInvariants(yiGe, "一个");
  assert.deepEqual(stripBlanksAndSentinels(yiGe.phones).slice(0, 2), ["y", "i2"]);

  const yiTian = textToPhones("一天");
  assertAlignmentInvariants(yiTian, "一天");
  assert.deepEqual(stripBlanksAndSentinels(yiTian.phones).slice(0, 2), ["y", "i4"]);

  const diYi = textToPhones("第一");
  assertAlignmentInvariants(diYi, "第一");
  assert.deepEqual(stripBlanksAndSentinels(diYi.phones), ["d", "i4", "y", "i1"]);

  const buYao = textToPhones("不要");
  assertAlignmentInvariants(buYao, "不要");
  assert.deepEqual(stripBlanksAndSentinels(buYao.phones), ["b", "u2", "y", "ao4"]);

  const buHao = textToPhones("不好");
  assertAlignmentInvariants(buHao, "不好");
  assert.deepEqual(stripBlanksAndSentinels(buHao.phones), ["b", "u4", "h", "ao3"]);
});

test("English G2P handles CMUdict words, tech acronyms, and OOV fallback without unk", () => {
  const hello = textToPhones("Hello world!");
  assertAlignmentInvariants(hello, "Hello world!");
  assert.ok(!hello.phoneIds.includes(SYMBOL_TO_ID.unk));
  const rawHello = stripBlanksAndSentinels(hello.phones);
  assert.equal(rawHello[rawHello.length - 1], "!");
  assert.ok(hello.segments.some((s) => s.language === "en"));
  assert.ok(hello.segments.some((s) => s.language === "punct" && s.text === "!"));

  const acronyms = textToPhones("API PR TTS ONNX CPU GPU CLI");
  assertAlignmentInvariants(acronyms, "acronyms");
  assert.ok(!acronyms.phoneIds.includes(SYMBOL_TO_ID.unk));
  const rawAcronyms = stripBlanksAndSentinels(acronyms.phones);
  assert.ok(rawAcronyms.length >= 20, "acronyms should expand into spoken ARPAbet phones");

  const oov = textToPhones("zxqplm kbertvits");
  assertAlignmentInvariants(oov, "oov");
  assert.ok(!oov.phoneIds.includes(SYMBOL_TO_ID.unk));
  assert.ok(oov.phoneIds.length > 3);

  const enNorm = textToPhones("Release v0.1.39 at 9:30 is 24.5% faster in 2026 — don't miss it!");
  assertAlignmentInvariants(enNorm, "enNorm");
  assert.ok(!enNorm.phoneIds.includes(SYMBOL_TO_ID.unk));
  assert.ok(enNorm.normText.includes("don't"), `contraction should be preserved: ${enNorm.normText}`);
  assert.ok(enNorm.normText.includes("nine thirty"), `time should normalize in EN: ${enNorm.normText}`);
  assert.ok(enNorm.normText.includes("percent"), `percent should normalize in EN: ${enNorm.normText}`);
  assert.ok(!/\d/.test(enNorm.normText), `digits should be normalized in EN: ${enNorm.normText}`);
});

test("Mixed ZH/EN technical sentence normalizes version, time, numbers and maintains invariants", () => {
  const input = "帮我把 API v0.1.39 的 PR 合并一下，上午 9:30 开会";
  const res = textToPhones(input);
  assertAlignmentInvariants(res, "mixed tech sentence");
  assert.ok(!res.phoneIds.includes(SYMBOL_TO_ID.unk), "mixed sentence should have zero unk");
  assert.ok(res.normText.includes("九点三十分"), `expected 九点三十分 in normText: ${res.normText}`);
  assert.ok(res.normText.includes("API"), `expected API in normText: ${res.normText}`);
  assert.ok(res.normText.includes("PR"), `expected PR in normText: ${res.normText}`);
  assert.ok(!/\d/.test(res.normText), `digits should be normalized out of normText: ${res.normText}`);

  const langs = new Set(res.segments.map((s) => s.language));
  assert.ok(langs.has("zh"));
  assert.ok(langs.has("en"));
  assert.ok(langs.has("punct"));

  const stats = textToPhones("2026年增长24.5%，共300人。");
  assertAlignmentInvariants(stats, "zh numbers");
  assert.ok(!stats.phoneIds.includes(SYMBOL_TO_ID.unk));
  assert.ok(stats.normText.includes("百分之二十四点五"), `normText: ${stats.normText}`);
  assert.ok(!/\d/.test(stats.normText), `digits should be normalized: ${stats.normText}`);
});

test("Handles empty/whitespace input, punctuation pauses, and deterministic repeat calls", () => {
  for (const empty of ["", "   ", "\n\t  "]) {
    const res = textToPhones(empty);
    assert.equal(res.normText, "");
    assert.deepEqual(res.phoneIds, []);
    assert.deepEqual(res.phones, []);
    assert.deepEqual(res.word2ph, []);
    assert.deepEqual(res.segments, []);
    assertAlignmentInvariants(res, `empty(${JSON.stringify(empty)})`);
  }

  const punct = textToPhones("你好，世界！准备好了吗？开始。");
  assertAlignmentInvariants(punct, "punct pauses");
  const rawPunct = stripBlanksAndSentinels(punct.phones);
  for (const sym of [",", "!", "?", "."]) {
    assert.ok(rawPunct.includes(sym), `expected pause symbol ${sym}`);
  }

  const sample = "帮我把 API v0.1.39 的 PR 合并一下，上午 9:30 开会";
  const a = textToPhones(sample);
  const b = textToPhones(sample);
  assert.deepEqual(a, b, "textToPhones must be strictly deterministic");
});

test("splitClauses splits Chinese/English clauses cleanly without breaking version or time tokens", () => {
  assert.deepEqual(splitClauses(""), []);
  assert.deepEqual(splitClauses("   "), []);

  const short = splitClauses("你好！今天天气真好。准备好了吗？");
  assert.deepEqual(short, ["你好！", "今天天气真好。", "准备好了吗？"]);

  const tech = splitClauses(
    "帮我把 API v0.1.39 的 PR 合并一下，上午 9:30 开会，下午还要做一次完整的性能回归测试。",
    { maxChars: 24 },
  );
  assert.ok(tech.length >= 2, `expected long clause split: ${JSON.stringify(tech)}`);
  assert.ok(tech.some((c) => c.includes("v0.1.39")), "must not break version token");
  assert.ok(tech.some((c) => c.includes("9:30")), "must not break time token");
});

test("g2p-batch.mjs processes stdin JSONL to stdout JSONL and rejects malformed JSON", () => {
  const inputs = [
    { id: "zh-1", text: "你好，世界。" },
    { id: "en-1", text: "Hello ONNX runtime." },
    { id: "mix-1", text: "帮我把 API v0.1.39 的 PR 合并一下，上午 9:30 开会" },
    { id: "empty-1", text: "   " },
  ];
  const stdinPayload = inputs.map((row) => JSON.stringify(row)).join("\n") + "\n";

  const okRun = spawnSync(process.execPath, [BATCH_SCRIPT], {
    input: stdinPayload,
    encoding: "utf8",
    timeout: 15000,
    windowsHide: true,
  });

  assert.equal(okRun.status, 0, `expected exit 0, stderr: ${okRun.stderr}`);
  const lines = okRun.stdout.trim().split(/\r?\n/).filter(Boolean);
  assert.equal(lines.length, inputs.length);

  for (let i = 0; i < inputs.length; i += 1) {
    const parsed = JSON.parse(lines[i]);
    const expected = textToPhones(inputs[i].text);
    assert.equal(parsed.id, inputs[i].id);
    assert.equal(parsed.normText, expected.normText);
    assert.deepEqual(parsed.phoneIds, expected.phoneIds);
    assert.deepEqual(parsed.word2ph, expected.word2ph);
    assert.deepEqual(parsed.segments, expected.segments);
    assert.ok(Array.isArray(parsed.units), `${inputs[i].id}: expected units array`);
    if (expected.phoneIds.length === 0) {
      assert.deepEqual(parsed.units, []);
    } else {
      assert.equal(
        parsed.units.length,
        expected.word2ph.length - 2,
        `${inputs[i].id}: units.length must match non-sentinel word2ph entries`,
      );
      assert.deepEqual(
        parsed.units.map((u) => u.word2ph),
        expected.word2ph.slice(1, -1),
        `${inputs[i].id}: per-unit word2ph must match word2ph.slice(1, -1)`,
      );
      const rawPhoneCount = stripBlanksAndSentinels(expected.phones).length;
      assert.equal(
        sum(parsed.units.map((u) => u.phoneCount)),
        rawPhoneCount,
        `${inputs[i].id}: sum of unit phoneCount must equal raw phone count`,
      );
      for (const u of parsed.units) {
        assert.ok(typeof u.text === "string" && u.text.length > 0);
        assert.ok(["zh", "en", "punct"].includes(u.language));
      }
    }
  }

  const badRun = spawnSync(process.execPath, [BATCH_SCRIPT], {
    input: '{"id":"bad", "text": broken_json}\n',
    encoding: "utf8",
    timeout: 15000,
    windowsHide: true,
  });
  assert.notEqual(badRun.status, 0, "malformed JSON must exit non-zero");
  assert.ok(badRun.stderr.trim().length > 0, "malformed JSON must write error to stderr");
});

test("v3.1 punctuation hierarchy maps 、 to SP and ：/: to ; while preserving time normalization", () => {
  const res = textToPhones("三点改进：停顿自然、衔接流畅，上午 9:30 发布。");
  assertAlignmentInvariants(res, "v3.1 punct hierarchy");
  const raw = stripBlanksAndSentinels(res.phones);
  assert.ok(raw.includes("SP"), `expected SP for 、 in ${JSON.stringify(raw)}`);
  assert.ok(raw.includes(";"), `expected ; for ： in ${JSON.stringify(raw)}`);
  assert.ok(raw.includes(","), `expected , for ， in ${JSON.stringify(raw)}`);
  assert.ok(raw.includes("."), `expected . for 。 in ${JSON.stringify(raw)}`);
  assert.ok(res.normText.includes("九点三十分"), `time should remain intact: ${res.normText}`);
});

test("planSpeechChunks merges short multi-sentence groups and preserves paragraph pauses", () => {
  assert.deepEqual(planSpeechChunks("   "), []);

  // Ultra-short opener ("好的。") merges with next short sentence into one natural breath
  const quick = planSpeechChunks("好的。我马上帮你处理。");
  assert.equal(quick.length, 1);
  assert.equal(quick[0].text, "好的。我马上帮你处理。");
  assert.equal(quick[0].boundary, "end");
  assert.equal(quick[0].pauseAfterMs, 0);

  // Paragraph breaks (\n\n) carry 480 ms pause; single line breaks (\n) carry 340 ms pause
  const para = planSpeechChunks("第一段第一句。第一段第二句。\n\n第二段第一行\n第二段第二行");
  assert.equal(para.length, 3);
  assert.equal(para[0].boundary, "paragraph");
  assert.equal(para[0].pauseAfterMs, 480);
  assert.equal(para[1].boundary, "newline");
  assert.equal(para[1].pauseAfterMs, 340);
  assert.equal(para[2].boundary, "end");
  assert.equal(para[2].pauseAfterMs, 0);

  // pauseScale=0 zeroes all pauses; boundary pause helper differentiates tiers
  assert.equal(computeBoundaryPauseMs("你好。", { pauseScale: 1.0 }), 320);
  assert.equal(computeBoundaryPauseMs("例如：", { pauseScale: 1.0 }), 200);
  assert.equal(computeBoundaryPauseMs("你好，", { pauseScale: 1.0 }), 140);
  assert.equal(computeBoundaryPauseMs("小标题", { isNewlineEnd: true, pauseScale: 1.0 }), 340);
  assert.equal(computeBoundaryPauseMs("你好。", { isParagraphEnd: true, pauseScale: 1.0 }), 480);
  assert.equal(computeBoundaryPauseMs("你好。", { pauseScale: 0 }), 0);
});

test("Mixed ZH/EN disambiguates letter A (EY1) vs English article a (AH0)", () => {
  // Standalone A/a in Chinese context -> letter EY1 (never schwa AH0)
  for (const phrase of [
    "亦庄信创园A区11号楼",
    "今天A股大涨",
    "去3号楼A单元5G体验区",
    "a区和b区怎么走",
    "一楼A102会议室",
    "这是A级景区",
  ]) {
    const res = textToPhones(phrase);
    assertAlignmentInvariants(res, phrase);
    const raw = stripBlanksAndSentinels(res.phones);
    assert.ok(raw.includes("EY1"), `${phrase}: expected EY1 in ${JSON.stringify(raw)}`);
    assert.ok(!raw.includes("AH0"), `${phrase}: must not emit AH0 in ${JSON.stringify(raw)}`);
  }

  // English label contexts ("Plan A", "A and B", "A to Z", "Zone A") -> EY1
  const planA = stripBlanksAndSentinels(textToPhones("Plan A is better than Plan B.").phones);
  assert.ok(planA.includes("EY1"), `Plan A should use EY1: ${JSON.stringify(planA)}`);
  assert.ok(!planA.includes("AH0"), `Plan A should not use AH0: ${JSON.stringify(planA)}`);

  const aToZ = stripBlanksAndSentinels(textToPhones("Compare A and B from A to Z.").phones);
  assert.equal(aToZ.filter((p) => p === "EY1").length, 2, `A and B / A to Z: ${JSON.stringify(aToZ)}`);

  // True English indefinite articles MUST stay AH0 ("student" also contains AH0 -> 4 total)
  const articleEn = stripBlanksAndSentinels(textToPhones("I am a student. A cat sat on a mat.").phones);
  assert.ok(!articleEn.includes("EY1"), `English articles must stay AH0: ${JSON.stringify(articleEn)}`);
  assert.equal(articleEn.filter((p) => p === "AH0").length, 4);

  const mixedBoth = stripBlanksAndSentinels(textToPhones("这是a book，A级景区").phones);
  assert.ok(mixedBoth.includes("AH0"), `expected AH0 for 'a book': ${JSON.stringify(mixedBoth)}`);
  assert.ok(mixedBoth.includes("EY1"), `expected EY1 for 'A级': ${JSON.stringify(mixedBoth)}`);

  const bMovie = stripBlanksAndSentinels(textToPhones("I saw a B movie in Zone A.").phones);
  assert.ok(bMovie.includes("AH0"), `lowercase 'a' before B movie stays AH0: ${JSON.stringify(bMovie)}`);
  assert.ok(bMovie.includes("EY1"), `'Zone A' uses EY1: ${JSON.stringify(bMovie)}`);
});

test("Mixed ZH/EN handles 3-tier acronyms, OOV ALL-CAPS, plural acronyms, and ALL-CAPS English safety", () => {
  // Collision acronyms + OOV ALL-CAPS acronyms spell letter-by-letter
  const zhBiz = textToPhones("IT部门的CTO和CEO在讨论KPI、OKR、ROI、SOP、AIGC、OTA、DIY、GUI和UDP");
  assertAlignmentInvariants(zhBiz, "zhBiz");
  assert.ok(!zhBiz.phoneIds.includes(SYMBOL_TO_ID.unk));
  const rawBiz = stripBlanksAndSentinels(zhBiz.phones);
  assert.ok(rawBiz.slice(0, 3).join(" ") === "AY1 T IY1", `IT in ZH context: ${rawBiz.slice(0, 4).join(" ")}`);
  assert.ok(rawBiz.join(" ").includes("S IY1 T IY1 OW1"), "CTO spelled cleanly");
  assert.ok(rawBiz.join(" ").includes("K EY1 P IY1 AY1"), "KPI spelled cleanly");
  assert.ok(rawBiz.join(" ").includes("EY1 AY1 JH IY1 S IY1"), "AIGC OOV ALL-CAPS spelled cleanly");

  // GDP / GPS use soft JH (not CMUdict hard G)
  const gdpGps = stripBlanksAndSentinels(textToPhones("用GPS看GDP数据").phones).join(" ");
  assert.ok(gdpGps.includes("JH IY1 P IY1 EH1 S"), `GPS must use JH: ${gdpGps}`);
  assert.ok(gdpGps.includes("JH IY1 D IY1 P IY1"), `GDP must use JH: ${gdpGps}`);

  // Plural acronyms (APIs, GPUs, PDFs)
  const plurals = stripBlanksAndSentinels(textToPhones("检查APIs、GPUs和PDFs").phones).join(" ");
  assert.ok(plurals.includes("EY1 P IY1 AY1 Z"), `APIs: ${plurals}`);
  assert.ok(plurals.includes("JH IY1 P IY1 Y UW1 Z"), `GPUs: ${plurals}`);
  assert.ok(plurals.includes("P IY1 D IY1 EH1 F S"), `PDFs: ${plurals}`);

  // Pure English ALL-CAPS sentence must NOT spell common words like IT / US / BE
  const enCaps = stripBlanksAndSentinels(textToPhones("IT IS FOR US, TO BE OR NOT TO BE.").phones).join(" ");
  assert.ok(enCaps.startsWith("IH1 T IH1 Z F AO1 R AH1 S"), `pure EN caps preserved: ${enCaps}`);
  assert.ok(enCaps.includes("T UW1 B IY1 AO1 R N AA1 T T UW1 B IY1"), `TO BE preserved: ${enCaps}`);
});

test("Mixed ZH/EN TN fixes Wi-Fi, C++/C#, A+/B-, 1080P digit backtracking, room codes, and custom lexicon", () => {
  const wifi = textToPhones("打开Wi-Fi，在macOS和iOS上跑DeepSeek");
  assertAlignmentInvariants(wifi, "wifi");
  const rawWifi = stripBlanksAndSentinels(wifi.phones).join(" ");
  assert.ok(rawWifi.includes("W AY1 F AY2"), `Wi-Fi should map to wifi: ${rawWifi}`);
  assert.ok(!rawWifi.includes("-"), `Wi-Fi must not emit dash pause: ${rawWifi}`);
  assert.ok(rawWifi.includes("AY1 OW1 EH1 S"), `iOS should be AY1 OW1 EH1 S: ${rawWifi}`);

  // 1080P must not backtrack 108 + 0 -> "一百零八零"
  const video = textToPhones("看1080P视频，住在B座302室，共302人");
  assertAlignmentInvariants(video, "1080P and room code");
  assert.ok(video.normText.includes("一零八零 P"), `1080P normText: ${video.normText}`);
  assert.ok(video.normText.includes("三零二室"), `302室 normText: ${video.normText}`);
  assert.ok(video.normText.includes("三百零二人"), `302人 cardinal preserved: ${video.normText}`);

  // C++ / C# / A+ / B- without breaking A-level
  const symbols = textToPhones("用C++和C#开发，这是A+评级和B-评级，参加A-level考试");
  assertAlignmentInvariants(symbols, "tech symbols");
  assert.ok(symbols.normText.includes("C 加加"), `C++: ${symbols.normText}`);
  assert.ok(symbols.normText.includes("C sharp"), `C#: ${symbols.normText}`);
  assert.ok(symbols.normText.includes("A 加"), `A+: ${symbols.normText}`);
  assert.ok(symbols.normText.includes("B 减"), `B-: ${symbols.normText}`);
  assert.ok(symbols.normText.includes("A-level"), `A-level preserved: ${symbols.normText}`);

  // Custom lexicon supports both string replacement and phone array override
  const lexRes = textToPhones("测试KodaX引擎和SU7", {
    lexicon: {
      KodaX: ["K", "OW1", "D", "AH0", "EH1", "K", "S"],
      SU7: "S U 七",
    },
  });
  assertAlignmentInvariants(lexRes, "custom lexicon");
  const rawLex = stripBlanksAndSentinels(lexRes.phones).join(" ");
  assert.ok(rawLex.includes("K OW1 D AH0 EH1 K S"), `phone lexicon override: ${rawLex}`);
  assert.ok(rawLex.includes("EH1 S Y UW1 q i1"), `text lexicon override: ${rawLex}`);
});
