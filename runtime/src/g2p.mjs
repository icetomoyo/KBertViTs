// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Single-source pure-ESM Chinese/English G2P, text normalization, and clause splitting.
 *
 * Shared between zero-Python desktop inference (`runtime/`) and offline dataset
 * preprocessing (`g2p-batch.mjs`) to guarantee 100% train/inference phoneme parity.
 */

import { pinyin } from "pinyin-pro";
import { dictionary as cmuDict } from "cmu-pronouncing-dictionary";

import {
  G2P_SPEC_VERSION,
  SYMBOLS,
  SYMBOL_TO_ID,
  VOCAB_SIZE,
} from "./symbols.mjs";

export { G2P_SPEC_VERSION, SYMBOLS, SYMBOL_TO_ID, VOCAB_SIZE };

const CJK_RE = /[\u4e00-\u9fff]/;

const ZH_DIGITS = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];
const ZH_SERIAL_DIGIT_CHARS = new Set([
  "零",
  "一",
  "二",
  "三",
  "四",
  "五",
  "六",
  "七",
  "八",
  "九",
]);
const ZH_ORDINAL_PREFIX_CHARS = new Set([
  "第",
  "初",
  "零",
  "一",
  "二",
  "三",
  "四",
  "五",
  "六",
  "七",
  "八",
  "九",
  "十",
]);

const EN_ONES = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
  "eleven",
  "twelve",
  "thirteen",
  "fourteen",
  "fifteen",
  "sixteen",
  "seventeen",
  "eighteen",
  "nineteen",
];

const EN_TENS = [
  "",
  "",
  "twenty",
  "thirty",
  "forty",
  "fifty",
  "sixty",
  "seventy",
  "eighty",
  "ninety",
];

const LETTER_PHONES = Object.freeze({
  A: ["EY1"],
  B: ["B", "IY1"],
  C: ["S", "IY1"],
  D: ["D", "IY1"],
  E: ["IY1"],
  F: ["EH1", "F"],
  G: ["JH", "IY1"],
  H: ["EY1", "CH"],
  I: ["AY1"],
  J: ["JH", "EY1"],
  K: ["K", "EY1"],
  L: ["EH1", "L"],
  M: ["EH1", "M"],
  N: ["EH1", "N"],
  O: ["OW1"],
  P: ["P", "IY1"],
  Q: ["K", "Y", "UW1"],
  R: ["AA1", "R"],
  S: ["EH1", "S"],
  T: ["T", "IY1"],
  U: ["Y", "UW1"],
  V: ["V", "IY1"],
  W: ["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
  X: ["EH1", "K", "S"],
  Y: ["W", "AY1"],
  Z: ["Z", "IY1"],
});

// Tech words with standard spoken pronunciations not in CMUdict (or overridden).
const TECH_WORD_PHONES = Object.freeze({
  onnx: ["AA1", "N", "IH0", "K", "S"],
  json: ["JH", "EY1", "S", "AH0", "N"],
  jsonl: ["JH", "EY1", "S", "AH0", "N", "EH1", "L"],
  wav: ["W", "EY1", "V"],
  vits: ["V", "IH1", "T", "S"],
  kbot: ["K", "EY1", "B", "AA1", "T"],
  wifi: ["W", "AY1", "F", "AY2"],
  github: ["G", "IH1", "T", "HH", "AH2", "B"],
  pytorch: ["P", "AY1", "T", "AO2", "R", "CH"],
  numpy: ["N", "AH1", "M", "P", "AY2"],
  numba: ["N", "AH1", "M", "B", "AH0"],
  directml: ["D", "ER0", "EH1", "K", "T", "EH1", "M", "EH1", "L"],
});

// Acronyms always spelled letter-by-letter.
const LETTER_ACRONYMS = new Set([
  "API",
  "PR",
  "TTS",
  "CPU",
  "GPU",
  "NPU",
  "CLI",
  "SDK",
  "URL",
  "URI",
  "HTTP",
  "HTTPS",
  "SSH",
  "SQL",
  "PCM",
  "RTF",
  "MAS",
  "ESM",
  "CJS",
  "UTF",
  "AI",
  "UI",
  "UX",
  "OS",
  "IO",
  "IP",
  "ID",
  "RAM",
  "SSD",
  "USB",
  "PDF",
  "CSV",
  "HTML",
  "CSS",
  "JS",
  "TS",
  "PY",
  "QA",
  "CI",
  "CD",
  "OK",
  "ML",
  "LLM",
  "ASR",
  "NLP",
  "VAD",
  "DML",
  "FP",
  "INT",
]);

const VOICELESS_CONSONANTS = new Set(["P", "T", "K", "F", "TH", "S", "SH", "CH"]);

const PUNCT_MAP = Object.freeze({
  "，": ",",
  ",": ",",
  "、": "SP",
  "：": ";",
  ":": ";",
  "。": ".",
  ".": ".",
  "？": "?",
  "?": "?",
  "！": "!",
  "!": "!",
  "；": ";",
  ";": ";",
  "—": "-",
  "–": "-",
  "-": "-",
  "…": "-",
  "~": "-",
  "～": "-",
});

const TWO_CHAR_ZH_INITIALS = new Set(["zh", "ch", "sh"]);
const ONE_CHAR_ZH_INITIALS = new Set([
  "b",
  "p",
  "m",
  "f",
  "d",
  "t",
  "n",
  "l",
  "g",
  "k",
  "h",
  "j",
  "q",
  "x",
  "r",
  "z",
  "c",
  "s",
  "y",
  "w",
]);
const JQXY_INITIALS = new Set(["j", "q", "x", "y"]);
const RETROFLEX_INITIALS = new Set(["zh", "ch", "sh", "r"]);
const ALVEOLAR_INITIALS = new Set(["z", "c", "s"]);

function digitsToChinese(digitStr) {
  let out = "";
  for (const ch of digitStr) {
    const idx = ch.charCodeAt(0) - 48;
    out += idx >= 0 && idx <= 9 ? ZH_DIGITS[idx] : ch;
  }
  return out;
}

function sectionToChinese(num) {
  const units = ["", "十", "百", "千"];
  let str = "";
  let needZero = false;
  let n = num;
  let pos = 0;

  while (n > 0) {
    const d = n % 10;
    if (d === 0) {
      if (str && !needZero) needZero = true;
    } else {
      if (needZero) {
        str = "零" + str;
        needZero = false;
      }
      str = ZH_DIGITS[d] + units[pos] + str;
    }
    n = Math.floor(n / 10);
    pos += 1;
  }
  return str;
}

function intToChinese(rawStr) {
  let s = String(rawStr);
  let prefix = "";
  if (s.startsWith("-")) {
    prefix = "负";
    s = s.slice(1);
  }
  if (!/^\d+$/.test(s)) return rawStr;
  if (s.length > 1 && s.startsWith("0")) {
    return prefix + digitsToChinese(s);
  }
  if (s.length > 12) {
    return prefix + digitsToChinese(s);
  }
  const n = Number(s);
  if (!Number.isSafeInteger(n)) return prefix + digitsToChinese(s);
  if (n === 0) return "零";
  if (n >= 10 && n < 20) {
    return prefix + "十" + (n % 10 === 0 ? "" : ZH_DIGITS[n % 10]);
  }

  const bigUnits = ["", "万", "亿"];
  let rem = n;
  let result = "";
  let unitIdx = 0;
  let needZeroBetweenSections = false;

  while (rem > 0) {
    const sec = rem % 10000;
    if (sec === 0) {
      if (result) needZeroBetweenSections = true;
    } else {
      let secStr = sectionToChinese(sec);
      if (needZeroBetweenSections && !secStr.endsWith("零")) {
        secStr += "零";
        needZeroBetweenSections = false;
      }
      result = secStr + bigUnits[unitIdx] + result;
      if (sec < 1000 && Math.floor(rem / 10000) > 0) {
        needZeroBetweenSections = true;
      }
    }
    rem = Math.floor(rem / 10000);
    unitIdx += 1;
  }

  return prefix + result;
}

function decimalOrIntToChinese(numStr) {
  const parts = numStr.split(".");
  if (parts.length === 1) return intToChinese(parts[0]);
  return `${intToChinese(parts[0])}点${digitsToChinese(parts[1])}`;
}

function digitsToEnglish(digitStr) {
  return [...digitStr]
    .map((ch) => {
      const idx = ch.charCodeAt(0) - 48;
      return idx >= 0 && idx <= 9 ? EN_ONES[idx] : ch;
    })
    .join(" ");
}

function underThousandToEnglish(n) {
  const words = [];
  const hundreds = Math.floor(n / 100);
  const rem = n % 100;
  if (hundreds > 0) {
    words.push(EN_ONES[hundreds], "hundred");
  }
  if (rem >= 20) {
    words.push(EN_TENS[Math.floor(rem / 10)]);
    if (rem % 10 > 0) words.push(EN_ONES[rem % 10]);
  } else if (rem > 0) {
    words.push(EN_ONES[rem]);
  }
  return words.join(" ");
}

function intToEnglish(rawStr) {
  let s = String(rawStr);
  let prefix = "";
  if (s.startsWith("-")) {
    prefix = "minus ";
    s = s.slice(1);
  }
  if (!/^\d+$/.test(s)) return rawStr;
  if (s.length > 1 && s.startsWith("0")) {
    return prefix + digitsToEnglish(s);
  }
  const n = Number(s);
  if (!Number.isSafeInteger(n) || n > 999_999_999_999) {
    return prefix + digitsToEnglish(s);
  }
  if (n === 0) return "zero";

  const scales = ["", "thousand", "million", "billion"];
  const parts = [];
  let rem = n;
  let idx = 0;
  while (rem > 0) {
    const chunk = rem % 1000;
    if (chunk > 0) {
      const chunkWords = underThousandToEnglish(chunk);
      parts.unshift(scales[idx] ? `${chunkWords} ${scales[idx]}` : chunkWords);
    }
    rem = Math.floor(rem / 1000);
    idx += 1;
  }
  return prefix + parts.join(" ");
}

function decimalOrIntToEnglish(numStr) {
  const parts = numStr.split(".");
  if (parts.length === 1) return intToEnglish(parts[0]);
  return `${intToEnglish(parts[0])} point ${digitsToEnglish(parts[1])}`;
}

function toHalfwidthAscii(text) {
  let out = "";
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code === 0x3000) {
      out += " ";
    } else if (
      (code >= 0xff10 && code <= 0xff19) ||
      (code >= 0xff21 && code <= 0xff3a) ||
      (code >= 0xff41 && code <= 0xff5a) ||
      code === 0xff05 ||
      code === 0xff0e
    ) {
      out += String.fromCharCode(code - 0xfee0);
    } else {
      out += text[i];
    }
  }
  return out;
}

/**
 * Normalize mixed Chinese/English text into pronounceable canonical form.
 */
export function normalizeText(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return "";

  let s = toHalfwidthAscii(raw);
  // Normalize fullwidth colon between digits (e.g. "9：30" -> "9:30").
  s = s.replace(/(\d)：(\d)/g, "$1:$2");
  // Normalize fancy apostrophes inside English contractions.
  s = s.replace(/([A-Za-z])[’‘]([A-Za-z])/g, "$1'$2");
  // Replace enclosing quotes/brackets with spaces (preserve intra-word apostrophes like don't).
  s = s.replace(/["“”‘’「」『』【】()（）[\]《》<>]/g, " ");
  s = s.replace(/(?<![A-Za-z])'|'(?![A-Za-z])/g, " ");

  const isZhContext = CJK_RE.test(s);

  // 1. Version numbers: v0.1.39 / V2.3.1
  s = s.replace(/\b([vV])(\d+(?:\.\d+)+)\b/g, (_m, _v, ver) => {
    const parts = ver.split(".");
    if (isZhContext) {
      return ` V ${parts.map(digitsToChinese).join("点")} `;
    }
    return ` V ${parts.map(digitsToEnglish).join(" point ")} `;
  });

  // 2. Time expressions: 9:30 or 09:05:15
  s = s.replace(/\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b/g, (match, hStr, mStr, sStr) => {
    const h = Number(hStr);
    const m = Number(mStr);
    const sec = sStr !== undefined ? Number(sStr) : null;
    if (h > 23 || m > 59 || (sec !== null && sec > 59)) {
      return match;
    }
    if (isZhContext) {
      const hZh = intToChinese(String(h));
      let out = `${hZh}点`;
      if (m > 0 || sec !== null) {
        const mZh = m === 0 ? "零" : m < 10 ? `零${intToChinese(String(m))}` : intToChinese(String(m));
        out += m === 0 ? "零分" : `${mZh}分`;
      }
      if (sec !== null && sec > 0) {
        const secZh = sec < 10 ? `零${intToChinese(String(sec))}` : intToChinese(String(sec));
        out += `${secZh}秒`;
      }
      return ` ${out} `;
    }
    const hEn = intToEnglish(String(h));
    if (m === 0 && !sec) return ` ${hEn} o clock `;
    const mEn = m < 10 ? `oh ${intToEnglish(String(m))}` : intToEnglish(String(m));
    if (sec !== null && sec > 0) {
      return ` ${hEn} ${mEn} and ${intToEnglish(String(sec))} seconds `;
    }
    return ` ${hEn} ${mEn} `;
  });

  // 3. Percentages: 24.5% / 50%
  s = s.replace(/(-?\d+(?:\.\d+)?)%/g, (_m, num) => {
    if (isZhContext) {
      return ` 百分之${decimalOrIntToChinese(num)} `;
    }
    return ` ${decimalOrIntToEnglish(num)} percent `;
  });

  // 4. Chinese 4-digit years: 2026年 -> 二零二六年
  if (isZhContext) {
    s = s.replace(/(\d{4})年/g, (_m, year) => `${digitsToChinese(year)}年`);
  }

  // 5. Decimals: 3.14 / -2.5
  s = s.replace(/(-?\d+)\.(\d+)/g, (_m, intPart, fracPart) => {
    if (isZhContext) {
      return ` ${intToChinese(intPart)}点${digitsToChinese(fracPart)} `;
    }
    return ` ${intToEnglish(intPart)} point ${digitsToEnglish(fracPart)} `;
  });

  // 6. Remaining integers: 2026 / 300 / -5
  s = s.replace(/(?<![A-Za-z])(-?\d+)(?![A-Za-z])/g, (_m, num) => {
    if (isZhContext) {
      return ` ${intToChinese(num)} `;
    }
    return ` ${intToEnglish(num)} `;
  });

  // Fallback for digits glued to English letters (e.g. G2P -> G two P / G二P)
  s = s.replace(/\d+/g, (digits) => {
    if (isZhContext) return ` ${digitsToChinese(digits)} `;
    return ` ${digitsToEnglish(digits)} `;
  });

  // Collapse whitespace; remove spaces between adjacent Hanzi characters.
  s = s.replace(/\s+/g, " ").trim();
  s = s.replace(/([\u4e00-\u9fff])\s+([\u4e00-\u9fff])/g, "$1$2");
  // Repeat once for 3+ single Hanzi separated by spaces.
  s = s.replace(/([\u4e00-\u9fff])\s+([\u4e00-\u9fff])/g, "$1$2");

  return s;
}

function parsePinyinWithTone(rawPy) {
  const cleaned = String(rawPy ?? "")
    .toLowerCase()
    .replace(/ü/g, "v")
    .trim();
  const match = /^([a-z]+)([0-5])?$/.exec(cleaned);
  if (!match) return null;
  const base = match[1];
  const rawTone = match[2] ? Number(match[2]) : 5;
  const tone = rawTone === 0 ? 5 : rawTone;
  return { base, tone };
}

function applyMandarinToneSandhi(chars, items) {
  const n = items.length;

  // 1. "一" (yi) tone sandhi
  for (let i = 0; i < n; i += 1) {
    if (chars[i] !== "一" || !items[i]) continue;
    const prevChar = i > 0 ? chars[i - 1] : "";
    const nextChar = i + 1 < n ? chars[i + 1] : "";
    // Keep neutral tone in V一V reduplications (e.g. 看一看), but not version digits like 点一点.
    if (items[i].tone === 5 && prevChar !== "点" && nextChar !== "点") continue;
    const isFinalOrOrdinal =
      i === n - 1 ||
      prevChar === "点" ||
      nextChar === "点" ||
      ZH_ORDINAL_PREFIX_CHARS.has(prevChar) ||
      ZH_SERIAL_DIGIT_CHARS.has(nextChar);
    if (isFinalOrOrdinal) {
      items[i].tone = 1;
      continue;
    }
    const nextTone = items[i + 1]?.tone;
    if (nextTone === 4) {
      items[i].tone = 2;
    } else if (nextTone === 1 || nextTone === 2 || nextTone === 3) {
      items[i].tone = 4;
    }
  }

  // 2. "不" (bu) tone sandhi
  for (let i = 0; i < n; i += 1) {
    if (chars[i] !== "不" || !items[i]) continue;
    if (items[i].tone === 5) continue; // Keep neutral tone (e.g. 是不是)
    const nextTone = i + 1 < n ? items[i + 1]?.tone : null;
    items[i].tone = nextTone === 4 ? 2 : 4;
  }

  // 3. Consecutive 3rd-tone sandhi (e.g. 你好 ni2 hao3; 展览馆 zhan2 lan2 guan3)
  let runStart = -1;
  for (let i = 0; i <= n; i += 1) {
    const isThird = i < n && items[i]?.tone === 3;
    if (isThird) {
      if (runStart === -1) runStart = i;
    } else if (runStart !== -1) {
      const runLen = i - runStart;
      if (runLen >= 2) {
        for (let k = runStart; k < i - 1; k += 1) {
          items[k].tone = 2;
        }
      }
      runStart = -1;
    }
  }
}

function splitMandarinSyllable(base, tone) {
  if (!base) return ["unk"];
  const t = tone >= 1 && tone <= 5 ? tone : 5;

  // Syllabic nasals / rare interjections
  if (base === "m" || base === "hm") return [`m${t}`];
  if (base === "n" || base === "ng" || base === "hng") return [`ng${t}`];

  let initial = "";
  let finalBase = base;

  if (base.length >= 2 && TWO_CHAR_ZH_INITIALS.has(base.slice(0, 2))) {
    initial = base.slice(0, 2);
    finalBase = base.slice(2);
  } else if (ONE_CHAR_ZH_INITIALS.has(base[0])) {
    initial = base[0];
    finalBase = base.slice(1);
  }

  // Remap orthographic u -> v after j, q, x, y
  if (JQXY_INITIALS.has(initial)) {
    if (finalBase === "u") finalBase = "v";
    else if (finalBase === "uan") finalBase = "van";
    else if (finalBase === "ue") finalBase = "ve";
    else if (finalBase === "un") finalBase = "vn";
  }

  // Apical vowels after zh/ch/sh/r and z/c/s
  if (finalBase === "i") {
    if (RETROFLEX_INITIALS.has(initial)) finalBase = "ir";
    else if (ALVEOLAR_INITIALS.has(initial)) finalBase = "i0";
  }

  const tonedFinal = `${finalBase}${t}`;
  if (initial) {
    if (SYMBOL_TO_ID[initial] !== undefined && SYMBOL_TO_ID[tonedFinal] !== undefined) {
      return [initial, tonedFinal];
    }
  } else if (SYMBOL_TO_ID[tonedFinal] !== undefined) {
    return [tonedFinal];
  }

  return ["unk"];
}

function zhSegmentToPhones(zhText) {
  const chars = [...zhText];
  const rawPinyins = pinyin(zhText, {
    toneType: "num",
    type: "array",
    v: true,
  });

  const parsed = chars.map((_ch, idx) => parsePinyinWithTone(rawPinyins[idx]));
  applyMandarinToneSandhi(chars, parsed);

  const phones = [];
  const phoneCounts = [];
  for (let i = 0; i < chars.length; i += 1) {
    const item = parsed[i];
    const syllablePhones = item ? splitMandarinSyllable(item.base, item.tone) : ["unk"];
    phones.push(...syllablePhones);
    phoneCounts.push(syllablePhones.length);
  }
  return { phones, phoneCounts };
}

function lookupCmuDict(lowerWord) {
  const entry = cmuDict[lowerWord];
  if (typeof entry !== "string") return null;
  const clean = entry.split("#")[0].trim();
  if (!clean) return null;
  const phones = clean.split(/\s+/).filter((p) => SYMBOL_TO_ID[p] !== undefined);
  return phones.length > 0 ? phones : null;
}

function spellLettersToPhones(word) {
  const out = [];
  for (const ch of word.toUpperCase()) {
    const lp = LETTER_PHONES[ch];
    if (lp) out.push(...lp);
  }
  return out.length > 0 ? out : ["unk"];
}

function fallbackEnglishG2P(word) {
  const s = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!s) return ["unk"];

  const raw = [];
  let hasPrimaryStress = false;

  const pushVowel = (base) => {
    const stress = hasPrimaryStress ? "0" : "1";
    hasPrimaryStress = true;
    raw.push(`${base}${stress}`);
  };

  let i = 0;
  while (i < s.length) {
    const rest = s.slice(i);
    if (rest.startsWith("tion")) {
      raw.push("SH", "AH0", "N");
      i += 4;
    } else if (rest.startsWith("sion")) {
      raw.push("ZH", "AH0", "N");
      i += 4;
    } else if (rest.startsWith("tch")) {
      raw.push("CH");
      i += 3;
    } else if (rest.startsWith("igh")) {
      pushVowel("AY");
      i += 3;
    } else if (rest.startsWith("ch")) {
      raw.push("CH");
      i += 2;
    } else if (rest.startsWith("sh")) {
      raw.push("SH");
      i += 2;
    } else if (rest.startsWith("th")) {
      raw.push("TH");
      i += 2;
    } else if (rest.startsWith("ph")) {
      raw.push("F");
      i += 2;
    } else if (rest.startsWith("wh")) {
      raw.push("W");
      i += 2;
    } else if (rest.startsWith("ng")) {
      raw.push("NG");
      i += 2;
    } else if (rest.startsWith("ck")) {
      raw.push("K");
      i += 2;
    } else if (rest.startsWith("qu")) {
      raw.push("K", "W");
      i += 2;
    } else if (rest.startsWith("ee") || rest.startsWith("ea")) {
      pushVowel("IY");
      i += 2;
    } else if (rest.startsWith("oo")) {
      pushVowel("UW");
      i += 2;
    } else if (rest.startsWith("ai") || rest.startsWith("ay")) {
      pushVowel("EY");
      i += 2;
    } else if (rest.startsWith("oi") || rest.startsWith("oy")) {
      pushVowel("OY");
      i += 2;
    } else if (rest.startsWith("ou") || rest.startsWith("ow")) {
      pushVowel("AW");
      i += 2;
    } else if (rest.startsWith("au") || rest.startsWith("aw")) {
      pushVowel("AO");
      i += 2;
    } else if (rest.startsWith("ar")) {
      pushVowel("AA");
      raw.push("R");
      i += 2;
    } else if (rest.startsWith("er") || rest.startsWith("ir") || rest.startsWith("ur")) {
      pushVowel("ER");
      i += 2;
    } else if (rest.startsWith("or")) {
      pushVowel("AO");
      raw.push("R");
      i += 2;
    } else {
      const ch = s[i];
      // Skip duplicate adjacent consonant letters (e.g. "ll" -> single "L")
      if (i + 1 < s.length && s[i + 1] === ch && !"aeiou".includes(ch)) {
        i += 1;
        continue;
      }
      switch (ch) {
        case "a":
          pushVowel("AE");
          break;
        case "e":
          if (i === s.length - 1 && s.length > 2 && hasPrimaryStress) {
            // Silent trailing 'e'
          } else {
            pushVowel("EH");
          }
          break;
        case "i":
          pushVowel("IH");
          break;
        case "o":
          pushVowel("AA");
          break;
        case "u":
          pushVowel("AH");
          break;
        case "y":
          if (i === 0) raw.push("Y");
          else pushVowel("IY");
          break;
        case "b":
          raw.push("B");
          break;
        case "c":
          raw.push(i + 1 < s.length && "eiy".includes(s[i + 1]) ? "S" : "K");
          break;
        case "d":
          raw.push("D");
          break;
        case "f":
          raw.push("F");
          break;
        case "g":
          raw.push("G");
          break;
        case "h":
          raw.push("HH");
          break;
        case "j":
          raw.push("JH");
          break;
        case "k":
          raw.push("K");
          break;
        case "l":
          raw.push("L");
          break;
        case "m":
          raw.push("M");
          break;
        case "n":
          raw.push("N");
          break;
        case "p":
          raw.push("P");
          break;
        case "q":
          raw.push("K");
          break;
        case "r":
          raw.push("R");
          break;
        case "s":
          raw.push("S");
          break;
        case "t":
          raw.push("T");
          break;
        case "v":
          raw.push("V");
          break;
        case "w":
          raw.push("W");
          break;
        case "x":
          raw.push("K", "S");
          break;
        case "z":
          raw.push("Z");
          break;
        default:
          break;
      }
      i += 1;
    }
  }

  return raw.length > 0 ? raw : ["unk"];
}

function enWordToPhones(word) {
  const upper = word.toUpperCase();
  const lower = word.toLowerCase();

  // 1. Explicit tech spoken words (e.g. ONNX, JSON, VITS)
  if (TECH_WORD_PHONES[lower]) {
    return [...TECH_WORD_PHONES[lower]];
  }

  // 2. Explicit letter-spelled acronyms (e.g. API, PR, TTS, CPU, GPU, CLI)
  if (LETTER_ACRONYMS.has(upper)) {
    return spellLettersToPhones(upper);
  }

  // 3. Single uppercase letter other than "A"/"I" (e.g. "V" from "v0.1.39")
  if (/^[A-Z]$/.test(word) && word !== "A" && word !== "I") {
    return spellLettersToPhones(word);
  }

  // 4. Short ALL-CAPS consonant-only / unknown acronyms (e.g. "XYZ", "KVM")
  if (/^[A-Z]{2,4}$/.test(word) && !/[AEIOUY]/.test(word)) {
    return spellLettersToPhones(word);
  }

  // 5. Direct CMUdict lookup
  const direct = lookupCmuDict(lower);
  if (direct) return direct;

  // 6. Simple possessive / plural / inflectional fallback against CMUdict
  if (lower.endsWith("'s") && lower.length > 2) {
    const stem = lookupCmuDict(lower.slice(0, -2));
    if (stem) {
      const last = stem[stem.length - 1];
      return [...stem, VOICELESS_CONSONANTS.has(last) ? "S" : "Z"];
    }
  }
  if (lower.endsWith("s") && lower.length > 3) {
    const stem = lookupCmuDict(lower.slice(0, -1));
    if (stem) {
      const last = stem[stem.length - 1];
      return [...stem, VOICELESS_CONSONANTS.has(last) ? "S" : "Z"];
    }
  }
  if (lower.endsWith("ing") && lower.length > 5) {
    const stem = lookupCmuDict(lower.slice(0, -3)) ?? lookupCmuDict(lower.slice(0, -3) + "e");
    if (stem) return [...stem, "IH0", "NG"];
  }
  if (lower.endsWith("ed") && lower.length > 4) {
    const stem = lookupCmuDict(lower.slice(0, -2)) ?? lookupCmuDict(lower.slice(0, -1));
    if (stem) {
      const last = stem[stem.length - 1];
      return [...stem, VOICELESS_CONSONANTS.has(last) ? "T" : "D"];
    }
  }

  // 7. Split camelCase / PascalCase compounds (e.g. ModernBERT, OobleckDecoder)
  const camelParts = word.match(/[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+/g);
  if (camelParts && camelParts.length > 1) {
    const combined = [];
    for (const part of camelParts) {
      combined.push(...enWordToPhones(part));
    }
    if (combined.length > 0) return combined;
  }

  // 8. Deterministic letter-to-ARPAbet fallback for OOV words
  return fallbackEnglishG2P(word);
}

function segmentNormalizedText(normText) {
  const rawTokens = [];
  const tokenRe = /([\u4e00-\u9fff]+)|([A-Za-z]+(?:'[A-Za-z]+)?)|([，,、：:。.？?！!；;—–\-…~～])/gu;

  for (const match of normText.matchAll(tokenRe)) {
    if (match[1]) {
      rawTokens.push({ language: "zh", text: match[1] });
    } else if (match[2]) {
      rawTokens.push({ language: "en", text: match[2] });
    } else if (match[3]) {
      const mapped = PUNCT_MAP[match[3]];
      if (mapped) {
        rawTokens.push({ language: "punct", text: mapped });
      }
    }
  }

  // Merge adjacent same-language segments (and deduplicate consecutive identical punctuation).
  const merged = [];
  for (const tok of rawTokens) {
    const prev = merged[merged.length - 1];
    if (prev && prev.language === "zh" && tok.language === "zh") {
      prev.text += tok.text;
    } else if (prev && prev.language === "en" && tok.language === "en") {
      prev.text += ` ${tok.text}`;
    } else if (prev && prev.language === "punct" && tok.language === "punct") {
      if (prev.text !== tok.text) {
        merged.push(tok);
      }
    } else {
      merged.push(tok);
    }
  }

  return merged;
}

/**
 * Convert mixed Chinese/English text into phoneme IDs, interleaved phones,
 * BertVITS2pp-compatible `word2ph` counts, and per-language segments.
 *
 * Invariants (for non-empty output):
 * - `phoneIds.length === 2 * rawPhones.length + 1`
 * - `phoneIds[0] === SYMBOL_TO_ID.sop`, `phoneIds.at(-1) === SYMBOL_TO_ID.eop`
 * - `word2ph.reduce((a, b) => a + b, 0) === phoneIds.length`
 */
export function textToPhones(text) {
  const normText = normalizeText(text);
  if (!normText) {
    return {
      normText: "",
      phoneIds: [],
      phones: [],
      word2ph: [],
      segments: [],
    };
  }

  const rawSegments = segmentNormalizedText(normText);
  const rawPhones = [];
  const segments = [];

  for (const seg of rawSegments) {
    if (seg.language === "zh") {
      const { phones, phoneCounts } = zhSegmentToPhones(seg.text);
      rawPhones.push(...phones);
      segments.push({ language: "zh", text: seg.text, phoneCounts });
    } else if (seg.language === "en") {
      const words = seg.text.split(/\s+/).filter(Boolean);
      const phoneCounts = [];
      for (const word of words) {
        const wPhones = enWordToPhones(word);
        rawPhones.push(...wPhones);
        phoneCounts.push(wPhones.length);
      }
      segments.push({ language: "en", text: words.join(" "), phoneCounts });
    } else if (seg.language === "punct") {
      rawPhones.push(seg.text);
      segments.push({ language: "punct", text: seg.text, phoneCounts: [1] });
    }
  }

  if (rawPhones.length === 0) {
    return {
      normText,
      phoneIds: [],
      phones: [],
      word2ph: [],
      segments: [],
    };
  }

  // Interleave `blank` between consecutive raw phones and wrap with `sop`/`eop`.
  const phones = ["sop"];
  for (let i = 0; i < rawPhones.length; i += 1) {
    if (i > 0) phones.push("blank");
    phones.push(rawPhones[i]);
  }
  phones.push("eop");

  const phoneIds = phones.map((p) => SYMBOL_TO_ID[p] ?? SYMBOL_TO_ID.unk);

  // BertVITS2pp word2ph alignment: [1, ...2*count with last non-zero decremented by 1, 1]
  const doubled = segments.flatMap((s) => s.phoneCounts).map((c) => c * 2);
  let lastNonZero = -1;
  for (let i = doubled.length - 1; i >= 0; i -= 1) {
    if (doubled[i] > 0) {
      lastNonZero = i;
      break;
    }
  }
  if (lastNonZero >= 0) {
    doubled[lastNonZero] -= 1;
  }
  const word2ph = [1, ...doubled, 1];

  return {
    normText,
    phoneIds,
    phones,
    word2ph,
    segments,
  };
}

/**
 * Split Chinese/English text into natural streaming TTS clauses.
 * Aligned with KBot's `splitChineseTtsChunks` semantics: splits on sentence-ending
 * punctuation first, then breaks overly long clauses on secondary pause punctuation
 * without splitting decimals/version strings (`v0.1.39`) or time tokens (`9:30`).
 */
export function splitClauses(text, { maxChars = 36 } = {}) {
  const clean = String(text ?? "").trim();
  if (!clean) return [];

  const primaryParts = clean
    .split(/(?<=[。！？!?；;\n])|(?<=\.)(?=\s|$)/u)
    .map((s) => s.trim())
    .filter(Boolean);

  const clauses = [];
  for (const part of primaryParts) {
    if (part.length <= maxChars) {
      clauses.push(part);
      continue;
    }
    const subParts = part
      .split(/(?<=[，,、：])|(?<=:)(?!\d)/u)
      .map((s) => s.trim())
      .filter(Boolean);
    let buf = "";
    for (const sub of subParts) {
      if (buf && buf.length + sub.length > maxChars) {
        clauses.push(buf);
        buf = sub;
      } else {
        buf += sub;
      }
    }
    if (buf) clauses.push(buf);
  }

  return clauses.length > 0 ? clauses : [clean];
}

const STRONG_END_RE = /[。！？!?]|\.(?=$)/u;
const MEDIUM_END_RE = /[；;：:—–\-…~～]$/u;
const WEAK_END_RE = /[，,、]$/u;

/**
 * Estimate a natural acoustic pause (in milliseconds) after a synthesized chunk
 * based on its trailing boundary type.
 */
export function computeBoundaryPauseMs(
  clauseText,
  { isParagraphEnd = false, isNewlineEnd = false, pauseScale = 1.0 } = {},
) {
  const scale = Number.isFinite(pauseScale) && pauseScale >= 0 ? pauseScale : 1.0;
  if (scale === 0) return 0;
  if (isParagraphEnd) return Math.round(480 * scale);
  if (isNewlineEnd) return Math.round(340 * scale);
  const s = String(clauseText ?? "").trim();
  if (!s) return 0;
  if (STRONG_END_RE.test(s)) return Math.round(320 * scale);
  if (MEDIUM_END_RE.test(s)) return Math.round(200 * scale);
  if (WEAK_END_RE.test(s)) return Math.round(140 * scale);
  return Math.round(120 * scale);
}

/**
 * Split text into non-empty lines while recording whether the break after each
 * line is a blank-line paragraph break (`"paragraph"`), a single line break
 * (`"newline"`), or the end of text (`"end"`).
 */
export function splitLinesWithBreaks(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const blocks = [];
  const rawLines = raw.split(/\r?\n/);
  let i = 0;
  while (i < rawLines.length) {
    const trimmed = rawLines[i].trim();
    if (!trimmed) {
      i += 1;
      continue;
    }
    let blankCount = 0;
    let j = i + 1;
    while (j < rawLines.length && rawLines[j].trim() === "") {
      blankCount += 1;
      j += 1;
    }
    const breakType = j >= rawLines.length ? "end" : blankCount > 0 ? "paragraph" : "newline";
    blocks.push({ text: trimmed, breakType });
    i = j;
  }
  return blocks;
}

/**
 * Plan natural speech chunks for streaming / multi-sentence synthesis.
 *
 * Strategy:
 * - Preserves blank-line paragraph breaks (`\n\n` -> 480 ms) and single line breaks
 *   (`\n` -> 340 ms) without ever merging across line breaks.
 * - Keeps the very first chunk short (`firstMaxChars`) for low time-to-first-audio,
 *   while merging ultra-short openers (e.g. "好的。") with the next short clause so
 *   conversational rhythm stays connected.
 * - Merges subsequent adjacent sentences within the same line/paragraph up to `maxChars`
 *   (~44 chars ≈ 5–6s, fitting inside DirectML's 320-frame bucket) so the acoustic
 *   model natively synthesizes cross-sentence intonation and natural breath.
 * - Attaches recommended `pauseAfterMs` for cross-chunk boundaries (`0` on the final chunk).
 *
 * @param {string} text
 * @param {{
 *   firstMaxChars?: number,
 *   maxChars?: number,
 *   minMergeChars?: number,
 *   mergeSentences?: boolean,
 *   pauseScale?: number,
 * }} [options]
 * @returns {Array<{ text: string, boundary: "paragraph" | "newline" | "sentence" | "clause" | "end", pauseAfterMs: number }>}
 */
export function planSpeechChunks(
  text,
  {
    firstMaxChars = 24,
    maxChars = 44,
    minMergeChars = 10,
    mergeSentences = true,
    pauseScale = 1.0,
  } = {},
) {
  const blocks = splitLinesWithBreaks(text);
  if (blocks.length === 0) return [];

  const planned = [];
  for (let bIdx = 0; bIdx < blocks.length; bIdx += 1) {
    const { text: blockText, breakType } = blocks[bIdx];
    const isLastBlock = bIdx === blocks.length - 1;
    const atomic = splitClauses(blockText, { maxChars });

    let grouped;
    if (!mergeSentences) {
      grouped = atomic;
    } else {
      grouped = [];
      for (const clause of atomic) {
        if (grouped.length === 0) {
          grouped.push(clause);
          continue;
        }
        const isFirstChunk = planned.length === 0 && grouped.length === 1;
        const limit = isFirstChunk ? firstMaxChars : maxChars;
        const prev = grouped[grouped.length - 1];
        const joiner = /[A-Za-z0-9.,!?;:]$/.test(prev) && /^[A-Za-z0-9]/.test(clause) ? " " : "";
        const combinedLen = prev.length + joiner.length + clause.length;

        const shouldMerge = isFirstChunk
          ? prev.length <= minMergeChars && combinedLen <= limit
          : combinedLen <= limit;

        if (shouldMerge) {
          grouped[grouped.length - 1] = `${prev}${joiner}${clause}`;
        } else {
          grouped.push(clause);
        }
      }
    }

    for (let cIdx = 0; cIdx < grouped.length; cIdx += 1) {
      const chunkText = grouped[cIdx];
      const isLastInBlock = cIdx === grouped.length - 1;
      const isVeryLast = isLastBlock && isLastInBlock;
      let boundary = "end";
      if (!isVeryLast) {
        if (isLastInBlock) {
          boundary = breakType === "paragraph" ? "paragraph" : "newline";
        } else if (STRONG_END_RE.test(chunkText)) {
          boundary = "sentence";
        } else {
          boundary = "clause";
        }
      }
      const pauseAfterMs = isVeryLast
        ? 0
        : computeBoundaryPauseMs(chunkText, {
            isParagraphEnd: boundary === "paragraph",
            isNewlineEnd: boundary === "newline",
            pauseScale,
          });
      planned.push({ text: chunkText, boundary, pauseAfterMs });
    }
  }

  return planned;
}
