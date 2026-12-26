// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Pure-JS HuggingFace `tokenizer.json` loader (BPE / ByteLevel / Metaspace & WordPiece)
 * and BertVITS2pp-compatible `word2ph` BERT feature alignment.
 */

import { readFile } from "node:fs/promises";

const TEXT_ENCODER = new TextEncoder();

// Standard GPT-2 / RoBERTa / ModernBERT reversible byte-to-unicode table.
const BYTE_TO_UNICODE = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i += 1) bs.push(i);
  for (let i = 161; i <= 172; i += 1) bs.push(i);
  for (let i = 174; i <= 255; i += 1) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b += 1) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const table = new Array(256);
  for (let i = 0; i < bs.length; i += 1) {
    table[bs[i]] = String.fromCodePoint(cs[i]);
  }
  return table;
})();

const GPT2_SPLIT_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function isCjkCodePoint(cp) {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isAsciiOrUnicodePunct(ch) {
  const cp = ch.codePointAt(0);
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

function isWhitespaceChar(ch) {
  return /\s/u.test(ch);
}

function isControlChar(ch) {
  if (ch === "\t" || ch === "\n" || ch === "\r") return false;
  return /\p{C}/u.test(ch);
}

/**
 * Represent a string with per-UTF-16-unit source offsets `[start, end)` into original `text`.
 */
function makeTrackedString(text, baseOffset = 0) {
  const starts = new Int32Array(text.length);
  const ends = new Int32Array(text.length);
  let i = 0;
  while (i < text.length) {
    const cp = text.codePointAt(i);
    const len = cp > 0xffff ? 2 : 1;
    for (let k = 0; k < len; k += 1) {
      starts[i + k] = baseOffset + i;
      ends[i + k] = baseOffset + i + len;
    }
    i += len;
  }
  return { text, starts, ends };
}

function sliceTracked(tracked, start, end) {
  return {
    text: tracked.text.slice(start, end),
    starts: tracked.starts.subarray(start, end),
    ends: tracked.ends.subarray(start, end),
  };
}

function findMatchingParen(pattern, openIdx) {
  let depth = 0;
  let inCharClass = false;
  for (let i = openIdx; i < pattern.length; i += 1) {
    const ch = pattern[i];
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (inCharClass) {
      if (ch === "]") inCharClass = false;
      continue;
    }
    if (ch === "[") {
      inCharClass = true;
      if (pattern[i + 1] === "^") i += 1;
      if (pattern[i + 1] === "]") i += 1;
      continue;
    }
    if (ch === "(") {
      depth += 1;
    } else if (ch === ")") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function consumeRegexEscape(pattern, idx) {
  if (idx + 1 >= pattern.length) return pattern.length;
  const next = pattern[idx + 1];
  if ((next === "p" || next === "P" || next === "u") && pattern[idx + 2] === "{") {
    const close = pattern.indexOf("}", idx + 3);
    if (close !== -1) return close + 1;
  }
  if (next === "x") return Math.min(pattern.length, idx + 4);
  if (next === "u") return Math.min(pattern.length, idx + 6);
  return idx + 2;
}

function makeAsciiCaseInsensitive(body) {
  let out = "";
  let inCharClass = false;
  let i = 0;

  while (i < body.length) {
    const ch = body[i];
    if (ch === "\\") {
      const nextIdx = consumeRegexEscape(body, i);
      out += body.slice(i, nextIdx);
      i = nextIdx;
      continue;
    }

    if (!inCharClass) {
      if (ch === "[") {
        inCharClass = true;
        out += "[";
        i += 1;
        if (i < body.length && body[i] === "^") {
          out += "^";
          i += 1;
        }
        if (i < body.length && body[i] === "]") {
          out += "]";
          i += 1;
        }
        continue;
      }
      if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z")) {
        out += `[${ch.toLowerCase()}${ch.toUpperCase()}]`;
        i += 1;
        continue;
      }
      out += ch;
      i += 1;
      continue;
    }

    // Inside character class [...]
    if (ch === "]") {
      inCharClass = false;
      out += "]";
      i += 1;
      continue;
    }
    if (i + 2 < body.length && body[i + 1] === "-" && body[i + 2] !== "]") {
      const endCh = body[i + 2];
      if (ch >= "a" && ch <= "z" && endCh >= "a" && endCh <= "z") {
        out += `${ch}-${endCh}${ch.toUpperCase()}-${endCh.toUpperCase()}`;
        i += 3;
        continue;
      }
      if (ch >= "A" && ch <= "Z" && endCh >= "A" && endCh <= "Z") {
        out += `${ch}-${endCh}${ch.toLowerCase()}-${endCh.toLowerCase()}`;
        i += 3;
        continue;
      }
    }
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z")) {
      out += `${ch.toLowerCase()}${ch.toUpperCase()}`;
      i += 1;
      continue;
    }
    out += ch;
    i += 1;
  }

  return out;
}

function translateInlineModifiers(pattern) {
  let out = "";
  let inCharClass = false;
  let i = 0;

  while (i < pattern.length) {
    const ch = pattern[i];
    if (ch === "\\") {
      const nextIdx = consumeRegexEscape(pattern, i);
      out += pattern.slice(i, nextIdx);
      i = nextIdx;
      continue;
    }

    if (inCharClass) {
      if (ch === "]") inCharClass = false;
      out += ch;
      i += 1;
      continue;
    }

    if (ch === "[") {
      inCharClass = true;
      out += "[";
      i += 1;
      if (i < pattern.length && pattern[i] === "^") {
        out += "^";
        i += 1;
      }
      if (i < pattern.length && pattern[i] === "]") {
        out += "]";
        i += 1;
      }
      continue;
    }

    if (pattern.startsWith("(?i:", i)) {
      const closeIdx = findMatchingParen(pattern, i);
      if (closeIdx === -1) {
        // Leave unmatched group intact so RegExp compilation throws a clear error.
        out += pattern.slice(i);
        break;
      }
      const inner = translateInlineModifiers(pattern.slice(i + 4, closeIdx));
      out += `(?:${makeAsciiCaseInsensitive(inner)})`;
      i = closeIdx + 1;
      continue;
    }

    if (pattern.startsWith("(?-i:", i)) {
      out += "(?:";
      i += 5;
      continue;
    }

    out += ch;
    i += 1;
  }

  return out;
}

function compileTokenizerRegex(rawPattern, contextLabel) {
  let pattern = rawPattern;
  let flags = "gu";

  const leadingFlags = /^\(\?([ims]+)\)/.exec(pattern);
  if (leadingFlags) {
    for (const flag of leadingFlags[1]) {
      if (!flags.includes(flag)) flags += flag;
    }
    pattern = pattern.slice(leadingFlags[0].length);
  }

  const translated = translateInlineModifiers(pattern);
  try {
    return new RegExp(translated, flags);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Failed to compile ${contextLabel} regex pattern ${JSON.stringify(rawPattern)}: ${detail}`,
      { cause: err },
    );
  }
}

function getCompiledPatternRegex(pat, contextLabel, cache) {
  if (!pat || typeof pat !== "object") return null;
  if (cache?.has(pat)) return cache.get(pat);

  let re = null;
  if (typeof pat.String === "string" && pat.String.length > 0) {
    const escaped = pat.String.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    re = new RegExp(escaped, "g");
  } else if (typeof pat.Regex === "string") {
    re = compileTokenizerRegex(pat.Regex, contextLabel);
  }

  if (re && cache) cache.set(pat, re);
  return re;
}

function splitTrackedPiece(piece, re, behavior, invert) {
  const spans = [];
  let last = 0;

  for (const match of piece.text.matchAll(re)) {
    const mStart = match.index;
    const mEnd = mStart + match[0].length;
    if (mStart > last) {
      spans.push({ start: last, end: mStart, isDelim: invert });
    }
    if (mEnd > mStart) {
      spans.push({ start: mStart, end: mEnd, isDelim: !invert });
    }
    last = mEnd;
  }
  if (last < piece.text.length) {
    spans.push({ start: last, end: piece.text.length, isDelim: invert });
  }

  let ranges;
  if (behavior === "Removed") {
    ranges = spans.filter((s) => !s.isDelim);
  } else if (behavior === "Isolated") {
    ranges = spans;
  } else if (behavior === "MergedWithPrevious") {
    ranges = [];
    let prevWasDelim = false;
    for (const span of spans) {
      if (span.isDelim && !prevWasDelim && ranges.length > 0) {
        ranges[ranges.length - 1].end = span.end;
      } else {
        ranges.push({ start: span.start, end: span.end });
      }
      prevWasDelim = span.isDelim;
    }
  } else if (behavior === "MergedWithNext") {
    ranges = [];
    let i = 0;
    while (i < spans.length) {
      const cur = spans[i];
      if (cur.isDelim && i + 1 < spans.length && !spans[i + 1].isDelim) {
        ranges.push({ start: cur.start, end: spans[i + 1].end });
        i += 2;
      } else {
        ranges.push({ start: cur.start, end: cur.end });
        i += 1;
      }
    }
  } else if (behavior === "Contiguous") {
    ranges = [];
    let prevWasDelim = false;
    for (const span of spans) {
      if (span.isDelim && prevWasDelim && ranges.length > 0) {
        ranges[ranges.length - 1].end = span.end;
      } else {
        ranges.push({ start: span.start, end: span.end });
      }
      prevWasDelim = span.isDelim;
    }
  } else {
    throw new Error(`Unsupported Split pre-tokenizer behavior: '${behavior}'`);
  }

  return ranges.map((r) => sliceTracked(piece, r.start, r.end));
}

function precompileTokenizerPatterns(node, kind, cache) {
  if (!node || typeof node !== "object") return;
  if (kind === "normalizer") {
    if (node.type === "Sequence") {
      for (const sub of node.normalizers ?? []) {
        precompileTokenizerPatterns(sub, "normalizer", cache);
      }
    } else if (node.type === "Replace") {
      getCompiledPatternRegex(node.pattern, "Replace normalizer", cache);
    }
  } else if (kind === "pre_tokenizer") {
    if (node.type === "Sequence") {
      for (const sub of node.pretokenizers ?? []) {
        precompileTokenizerPatterns(sub, "pre_tokenizer", cache);
      }
    } else if (node.type === "Split") {
      getCompiledPatternRegex(node.pattern, "Split pre-tokenizer", cache);
    }
  }
}

function applySingleNormalizer(tracked, norm, regexCache) {
  if (!norm || typeof norm !== "object") return tracked;
  const type = norm.type;

  if (type === "Sequence") {
    let cur = tracked;
    for (const sub of norm.normalizers ?? []) {
      cur = applySingleNormalizer(cur, sub, regexCache);
    }
    return cur;
  }

  if (type === "NFC" || type === "NFKC" || type === "NFD" || type === "NFKD") {
    let out = "";
    const outStarts = [];
    const outEnds = [];
    let i = 0;
    while (i < tracked.text.length) {
      const cp = tracked.text.codePointAt(i);
      const len = cp > 0xffff ? 2 : 1;
      const ch = tracked.text.slice(i, i + len);
      const normCh = ch.normalize(type);
      const s = tracked.starts[i];
      const e = tracked.ends[i];
      out += normCh;
      for (let k = 0; k < normCh.length; k += 1) {
        outStarts.push(s);
        outEnds.push(e);
      }
      i += len;
    }
    return {
      text: out,
      starts: Int32Array.from(outStarts),
      ends: Int32Array.from(outEnds),
    };
  }

  if (type === "Lowercase") {
    let out = "";
    const outStarts = [];
    const outEnds = [];
    let i = 0;
    while (i < tracked.text.length) {
      const cp = tracked.text.codePointAt(i);
      const len = cp > 0xffff ? 2 : 1;
      const lower = tracked.text.slice(i, i + len).toLowerCase();
      const s = tracked.starts[i];
      const e = tracked.ends[i];
      out += lower;
      for (let k = 0; k < lower.length; k += 1) {
        outStarts.push(s);
        outEnds.push(e);
      }
      i += len;
    }
    return {
      text: out,
      starts: Int32Array.from(outStarts),
      ends: Int32Array.from(outEnds),
    };
  }

  if (type === "Strip") {
    let left = 0;
    let right = tracked.text.length;
    if (norm.strip_left !== false) {
      while (left < right && isWhitespaceChar(tracked.text[left])) left += 1;
    }
    if (norm.strip_right !== false) {
      while (right > left && isWhitespaceChar(tracked.text[right - 1])) right -= 1;
    }
    return sliceTracked(tracked, left, right);
  }

  if (type === "StripAccents") {
    let out = "";
    const outStarts = [];
    const outEnds = [];
    let i = 0;
    while (i < tracked.text.length) {
      const cp = tracked.text.codePointAt(i);
      const len = cp > 0xffff ? 2 : 1;
      const decomposed = tracked.text
        .slice(i, i + len)
        .normalize("NFD")
        .replace(/[\u0300-\u036f]/g, "");
      const s = tracked.starts[i];
      const e = tracked.ends[i];
      out += decomposed;
      for (let k = 0; k < decomposed.length; k += 1) {
        outStarts.push(s);
        outEnds.push(e);
      }
      i += len;
    }
    return {
      text: out,
      starts: Int32Array.from(outStarts),
      ends: Int32Array.from(outEnds),
    };
  }

  if (type === "BertNormalizer") {
    const cleanText = norm.clean_text !== false;
    const handleCjk = norm.handle_chinese_chars !== false;
    const lowercase = norm.lowercase !== false;
    const stripAccents = norm.strip_accents === true;

    let out = "";
    const outStarts = [];
    const outEnds = [];
    const pushPiece = (str, s, e) => {
      out += str;
      for (let k = 0; k < str.length; k += 1) {
        outStarts.push(s);
        outEnds.push(e);
      }
    };

    let i = 0;
    while (i < tracked.text.length) {
      const cp = tracked.text.codePointAt(i);
      const len = cp > 0xffff ? 2 : 1;
      let ch = tracked.text.slice(i, i + len);
      const s = tracked.starts[i];
      const e = tracked.ends[i];
      i += len;

      if (cleanText) {
        if (cp === 0 || cp === 0xfffd || isControlChar(ch)) continue;
        if (isWhitespaceChar(ch)) {
          pushPiece(" ", s, e);
          continue;
        }
      }

      if (lowercase) ch = ch.toLowerCase();
      if (stripAccents) {
        ch = ch.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
      }

      if (handleCjk && isCjkCodePoint(cp)) {
        pushPiece(" ", s, s);
        pushPiece(ch, s, e);
        pushPiece(" ", e, e);
      } else {
        pushPiece(ch, s, e);
      }
    }

    return {
      text: out,
      starts: Int32Array.from(outStarts),
      ends: Int32Array.from(outEnds),
    };
  }

  if (type === "Replace") {
    const replacement = String(norm.content ?? "");
    const re = getCompiledPatternRegex(norm.pattern, "Replace normalizer", regexCache);
    if (!re) return tracked;

    let out = "";
    const outStarts = [];
    const outEnds = [];
    let last = 0;
    for (const match of tracked.text.matchAll(re)) {
      const mStart = match.index;
      const mEnd = mStart + match[0].length;
      if (mStart > last) {
        out += tracked.text.slice(last, mStart);
        for (let k = last; k < mStart; k += 1) {
          outStarts.push(tracked.starts[k]);
          outEnds.push(tracked.ends[k]);
        }
      }
      if (replacement.length > 0) {
        const s = mStart < tracked.starts.length ? tracked.starts[mStart] : tracked.ends[tracked.ends.length - 1] ?? 0;
        const e = mEnd > 0 ? tracked.ends[mEnd - 1] : s;
        out += replacement;
        for (let k = 0; k < replacement.length; k += 1) {
          outStarts.push(s);
          outEnds.push(e);
        }
      }
      last = mEnd;
    }
    if (last < tracked.text.length) {
      out += tracked.text.slice(last);
      for (let k = last; k < tracked.text.length; k += 1) {
        outStarts.push(tracked.starts[k]);
        outEnds.push(tracked.ends[k]);
      }
    }
    return {
      text: out,
      starts: Int32Array.from(outStarts),
      ends: Int32Array.from(outEnds),
    };
  }

  return tracked;
}

function preTokenizeBert(tracked) {
  const pieces = [];
  const text = tracked.text;
  let i = 0;
  let wordStart = -1;

  const flushWord = (endIdx) => {
    if (wordStart !== -1 && endIdx > wordStart) {
      pieces.push(sliceTracked(tracked, wordStart, endIdx));
    }
    wordStart = -1;
  };

  while (i < text.length) {
    const cp = text.codePointAt(i);
    const len = cp > 0xffff ? 2 : 1;
    const ch = text.slice(i, i + len);
    if (isWhitespaceChar(ch)) {
      flushWord(i);
    } else if (isAsciiOrUnicodePunct(ch) || isCjkCodePoint(cp)) {
      flushWord(i);
      pieces.push(sliceTracked(tracked, i, i + len));
    } else if (wordStart === -1) {
      wordStart = i;
    }
    i += len;
  }
  flushWord(text.length);
  return pieces;
}

function preTokenizeRegex(tracked, regex) {
  const pieces = [];
  for (const match of tracked.text.matchAll(regex)) {
    if (match[0].length === 0) continue;
    pieces.push(sliceTracked(tracked, match.index, match.index + match[0].length));
  }
  return pieces;
}

function applyPreTokenizerList(pieces, preTok, context) {
  if (!preTok || typeof preTok !== "object") return pieces;
  const type = preTok.type;

  if (type === "Sequence") {
    let cur = pieces;
    for (const sub of preTok.pretokenizers ?? []) {
      cur = applyPreTokenizerList(cur, sub, context);
    }
    return cur;
  }

  if (type === "ByteLevel") {
    context.byteLevel = true;
    context.trimOffsets = preTok.trim_offsets !== false;
    const addPrefixSpace = preTok.add_prefix_space === true;
    const useRegex = preTok.use_regex !== false;
    const out = [];

    for (let idx = 0; idx < pieces.length; idx += 1) {
      let piece = pieces[idx];
      if (addPrefixSpace && idx === 0 && piece.text.length > 0 && !piece.text.startsWith(" ")) {
        const s0 = piece.starts[0] ?? 0;
        const starts = new Int32Array(piece.starts.length + 1);
        const ends = new Int32Array(piece.ends.length + 1);
        starts[0] = s0;
        ends[0] = s0;
        starts.set(piece.starts, 1);
        ends.set(piece.ends, 1);
        piece = { text: " " + piece.text, starts, ends };
      }
      if (useRegex) {
        out.push(...preTokenizeRegex(piece, GPT2_SPLIT_RE));
      } else if (piece.text.length > 0) {
        out.push(piece);
      }
    }
    return out;
  }

  if (type === "Metaspace") {
    const replacement = preTok.replacement ?? "▁";
    const prepend =
      preTok.prepend_scheme === "always" ||
      preTok.prepend_scheme === "first" ||
      preTok.add_prefix_space === true;
    const out = [];

    for (let idx = 0; idx < pieces.length; idx += 1) {
      const piece = pieces[idx];
      if (!piece.text) continue;
      let text = "";
      const starts = [];
      const ends = [];
      if (prepend && idx === 0 && !isWhitespaceChar(piece.text[0])) {
        const s0 = piece.starts[0] ?? 0;
        text += replacement;
        for (let k = 0; k < replacement.length; k += 1) {
          starts.push(s0);
          ends.push(s0);
        }
      }
      for (let i = 0; i < piece.text.length; i += 1) {
        const ch = piece.text[i];
        if (ch === " ") {
          text += replacement;
          for (let k = 0; k < replacement.length; k += 1) {
            starts.push(piece.starts[i]);
            ends.push(piece.ends[i]);
          }
        } else {
          text += ch;
          starts.push(piece.starts[i]);
          ends.push(piece.ends[i]);
        }
      }
      const mapped = { text, starts: Int32Array.from(starts), ends: Int32Array.from(ends) };
      if (preTok.split !== false) {
        let segStart = 0;
        for (let i = replacement.length; i < mapped.text.length; i += 1) {
          if (mapped.text.startsWith(replacement, i)) {
            out.push(sliceTracked(mapped, segStart, i));
            segStart = i;
          }
        }
        if (segStart < mapped.text.length) {
          out.push(sliceTracked(mapped, segStart, mapped.text.length));
        }
      } else {
        out.push(mapped);
      }
    }
    return out;
  }

  if (type === "BertPreTokenizer") {
    return pieces.flatMap((p) => preTokenizeBert(p));
  }

  if (type === "Whitespace") {
    return pieces.flatMap((p) => preTokenizeRegex(p, /[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]+/gu));
  }

  if (type === "WhitespaceSplit") {
    return pieces.flatMap((p) => preTokenizeRegex(p, /\S+/gu));
  }

  if (type === "Punctuation") {
    return pieces.flatMap((p) => preTokenizeRegex(p, /\p{P}|[^\p{P}]+/gu));
  }

  if (type === "Digits") {
    const re = preTok.individual_digits ? /\d|[^\d]+/gu : /\d+|[^\d]+/gu;
    return pieces.flatMap((p) => preTokenizeRegex(p, re));
  }

  if (type === "Split") {
    const re = getCompiledPatternRegex(preTok.pattern, "Split pre-tokenizer", context.regexCache);
    if (!re) return pieces;
    const behavior = preTok.behavior ?? "Removed";
    const invert = preTok.invert === true;
    const out = [];
    for (const p of pieces) {
      out.push(...splitTrackedPiece(p, re, behavior, invert));
    }
    return out;
  }

  return pieces;
}

function buildMergeRanks(merges) {
  const ranks = new Map();
  if (!Array.isArray(merges)) return ranks;
  for (let i = 0; i < merges.length; i += 1) {
    const entry = merges[i];
    if (Array.isArray(entry) && entry.length >= 2) {
      ranks.set(`${entry[0]}\u0000${entry[1]}`, i);
    } else if (typeof entry === "string") {
      const sep = entry.indexOf(" ");
      if (sep > 0 && sep < entry.length - 1) {
        ranks.set(`${entry.slice(0, sep)}\u0000${entry.slice(sep + 1)}`, i);
      }
    }
  }
  return ranks;
}

function runBpeMerges(symbols, spans, mergeRanks) {
  let syms = symbols;
  let sp = spans;

  while (syms.length > 1) {
    let bestRank = Infinity;
    let bestIdx = -1;
    for (let i = 0; i < syms.length - 1; i += 1) {
      const rank = mergeRanks.get(`${syms[i]}\u0000${syms[i + 1]}`);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;

    const targetA = syms[bestIdx];
    const targetB = syms[bestIdx + 1];
    const mergedSym = targetA + targetB;
    const nextSyms = [];
    const nextSp = [];

    let i = 0;
    while (i < syms.length) {
      if (i < syms.length - 1 && syms[i] === targetA && syms[i + 1] === targetB) {
        nextSyms.push(mergedSym);
        nextSp.push([sp[i][0], sp[i + 1][1]]);
        i += 2;
      } else {
        nextSyms.push(syms[i]);
        nextSp.push(sp[i]);
        i += 1;
      }
    }
    syms = nextSyms;
    sp = nextSp;
  }

  return { syms, spans: sp };
}

function encodePieceByteLevelBpe(piece, vocab, mergeRanks, unkId, trimOffsets) {
  const symbols = [];
  const byteOrigStart = [];
  const byteOrigEnd = [];
  const byteIsSpace = [];

  let i = 0;
  while (i < piece.text.length) {
    const cp = piece.text.codePointAt(i);
    const len = cp > 0xffff ? 2 : 1;
    const ch = piece.text.slice(i, i + len);
    const s = piece.starts[i];
    const e = piece.ends[i];
    const isSpace = s === e || isWhitespaceChar(ch);
    const utf8 = TEXT_ENCODER.encode(ch);
    for (let b = 0; b < utf8.length; b += 1) {
      symbols.push(BYTE_TO_UNICODE[utf8[b]]);
      byteOrigStart.push(s);
      byteOrigEnd.push(e);
      byteIsSpace.push(isSpace);
    }
    i += len;
  }

  if (symbols.length === 0) return [];
  const initialSpans = symbols.map((_sym, idx) => [idx, idx + 1]);
  const { syms, spans } = runBpeMerges(symbols, initialSpans, mergeRanks);

  const tokens = [];
  for (let t = 0; t < syms.length; t += 1) {
    const [bStart, bEnd] = spans[t];
    let effStart = bStart;
    let effEnd = bEnd;
    if (trimOffsets) {
      while (effStart < effEnd && byteIsSpace[effStart]) effStart += 1;
      while (effEnd > effStart && byteIsSpace[effEnd - 1]) effEnd -= 1;
    }
    const useStart = effStart < effEnd ? effStart : bStart;
    const useEnd = effStart < effEnd ? effEnd : bEnd;
    const origStart = byteOrigStart[useStart];
    const origEnd = byteOrigEnd[useEnd - 1];
    const id = vocab.get(syms[t]);
    tokens.push({
      id: id !== undefined ? id : unkId,
      offset: [origStart, origEnd],
      special: false,
    });
  }
  return tokens;
}

function encodePieceCharBpe(piece, vocab, mergeRanks, unkId) {
  const symbols = [];
  const charStart = [];
  const charEnd = [];

  let i = 0;
  while (i < piece.text.length) {
    const cp = piece.text.codePointAt(i);
    const len = cp > 0xffff ? 2 : 1;
    symbols.push(piece.text.slice(i, i + len));
    charStart.push(piece.starts[i]);
    charEnd.push(piece.ends[i]);
    i += len;
  }

  if (symbols.length === 0) return [];
  const initialSpans = symbols.map((_sym, idx) => [idx, idx + 1]);
  const { syms, spans } = runBpeMerges(symbols, initialSpans, mergeRanks);

  return syms.map((sym, idx) => {
    const [cStart, cEnd] = spans[idx];
    const id = vocab.get(sym);
    return {
      id: id !== undefined ? id : unkId,
      offset: [charStart[cStart], charEnd[cEnd - 1]],
      special: false,
    };
  });
}

function encodePieceWordPiece(piece, vocab, unkId, prefix, maxChars) {
  const chars = [...piece.text];
  if (chars.length === 0) return [];

  const fullOffset = [piece.starts[0], piece.ends[piece.ends.length - 1]];
  if (chars.length > maxChars) {
    return [{ id: unkId, offset: fullOffset, special: false }];
  }

  // Map code-point index -> UTF-16 offset inside `piece.text`
  const cpOffsets = [0];
  for (const ch of chars) {
    cpOffsets.push(cpOffsets[cpOffsets.length - 1] + ch.length);
  }

  const out = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let matchedId = undefined;
    while (start < end) {
      const rawSub = piece.text.slice(cpOffsets[start], cpOffsets[end]);
      const candidate = start > 0 ? prefix + rawSub : rawSub;
      const id = vocab.get(candidate);
      if (id !== undefined) {
        matchedId = id;
        break;
      }
      end -= 1;
    }
    if (matchedId === undefined) {
      return [{ id: unkId, offset: fullOffset, special: false }];
    }
    const uStart = cpOffsets[start];
    const uEnd = cpOffsets[end] - 1;
    out.push({
      id: matchedId,
      offset: [piece.starts[uStart], piece.ends[uEnd]],
      special: false,
    });
    start = end;
  }

  return out;
}

function extractPostProcessorSpecials(postProcessor, addedMap, vocab) {
  const prefixIds = [];
  const suffixIds = [];

  const inspect = (pp) => {
    if (!pp || typeof pp !== "object") return false;
    if (pp.type === "Sequence") {
      let handled = false;
      for (const sub of pp.processors ?? []) {
        if (inspect(sub)) handled = true;
      }
      return handled;
    }
    if (pp.type === "BertProcessing" || pp.type === "RobertaProcessing") {
      if (Array.isArray(pp.cls) && Number.isInteger(pp.cls[1])) {
        prefixIds.push(pp.cls[1]);
      }
      if (Array.isArray(pp.sep) && Number.isInteger(pp.sep[1])) {
        suffixIds.push(pp.sep[1]);
      }
      return true;
    }
    if (pp.type === "TemplateProcessing" && Array.isArray(pp.single)) {
      let seenSequence = false;
      const specialDefs = pp.special_tokens ?? {};
      for (const item of pp.single) {
        if (item.Sequence) {
          seenSequence = true;
        } else if (item.SpecialToken) {
          const key = item.SpecialToken.id;
          const ids = specialDefs[key]?.ids;
          const resolved =
            Array.isArray(ids) && ids.length > 0
              ? ids
              : addedMap.has(key)
                ? [addedMap.get(key).id]
                : vocab.has(key)
                  ? [vocab.get(key)]
                  : [];
          if (seenSequence) suffixIds.push(...resolved);
          else prefixIds.push(...resolved);
        }
      }
      return true;
    }
    return false;
  };

  const hasExplicitPostProcessor = inspect(postProcessor);
  return { hasExplicitPostProcessor, prefixIds, suffixIds };
}

function findFirstTokenId(candidates, addedMap, vocab) {
  for (const cand of candidates) {
    if (!cand) continue;
    if (addedMap.has(cand)) return addedMap.get(cand).id;
    if (vocab.has(cand)) return vocab.get(cand);
  }
  return null;
}

/**
 * Create a pure-JS tokenizer instance from a parsed HuggingFace `tokenizer.json` object.
 *
 * @param {object} data Parsed contents of `tokenizer.json`
 */
export function createTokenizerFromJson(data) {
  if (!data || typeof data !== "object" || !data.model || typeof data.model !== "object") {
    throw new Error("Invalid tokenizer.json: missing top-level 'model' object");
  }

  const model = data.model;
  const vocab = new Map();
  if (Array.isArray(model.vocab)) {
    for (let i = 0; i < model.vocab.length; i += 1) {
      const entry = model.vocab[i];
      if (Array.isArray(entry) && typeof entry[0] === "string") {
        vocab.set(entry[0], i);
      }
    }
  } else if (model.vocab && typeof model.vocab === "object") {
    for (const [tok, id] of Object.entries(model.vocab)) {
      if (Number.isInteger(id)) vocab.set(tok, id);
    }
  }

  const addedMap = new Map();
  const addedTokens = Array.isArray(data.added_tokens) ? data.added_tokens : [];
  for (const item of addedTokens) {
    if (!item || typeof item.content !== "string" || !Number.isInteger(item.id)) continue;
    addedMap.set(item.content, { id: item.id, special: Boolean(item.special) });
    vocab.set(item.content, item.id);
  }

  // Sort added tokens longest-first for greedy literal matching before pre-tokenization.
  const sortedAddedContents = [...addedMap.keys()].sort((a, b) => b.length - a.length);
  const addedRegex =
    sortedAddedContents.length > 0
      ? new RegExp(
          sortedAddedContents.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"),
          "g",
        )
      : null;

  const modelType =
    model.type ?? (Array.isArray(model.merges) ? "BPE" : "WordPiece");
  if (modelType !== "BPE" && modelType !== "WordPiece") {
    throw new Error(`Unsupported tokenizer model type: ${modelType}`);
  }

  const mergeRanks = modelType === "BPE" ? buildMergeRanks(model.merges) : null;
  const continuingPrefix = model.continuing_subword_prefix ?? "##";
  const maxInputChars = model.max_input_chars_per_word ?? 100;

  const { hasExplicitPostProcessor, prefixIds, suffixIds } = extractPostProcessorSpecials(
    data.post_processor,
    addedMap,
    vocab,
  );

  const clsId =
    prefixIds[0] ??
    findFirstTokenId(["[CLS]", "<s>", "<cls>"], addedMap, vocab);
  const sepId =
    suffixIds[0] ??
    findFirstTokenId(["[SEP]", "</s>", "<sep>"], addedMap, vocab);
  const unkId =
    findFirstTokenId([model.unk_token, "[UNK]", "<unk>"], addedMap, vocab) ?? 0;
  const padId = findFirstTokenId(["[PAD]", "<pad>"], addedMap, vocab);

  const effectivePrefix = hasExplicitPostProcessor
    ? prefixIds
    : clsId !== null
      ? [clsId]
      : [];
  const effectiveSuffix = hasExplicitPostProcessor
    ? suffixIds
    : sepId !== null
      ? [sepId]
      : [];

  const regexCache = new WeakMap();
  precompileTokenizerPatterns(data.normalizer, "normalizer", regexCache);
  precompileTokenizerPatterns(data.pre_tokenizer, "pre_tokenizer", regexCache);

  function encodeChunk(chunkText, baseOffset) {
    if (!chunkText) return [];
    const tracked = makeTrackedString(chunkText, baseOffset);
    const normalized = applySingleNormalizer(tracked, data.normalizer, regexCache);
    if (!normalized.text) return [];

    const preContext = { byteLevel: false, trimOffsets: true, regexCache };
    const pieces = applyPreTokenizerList([normalized], data.pre_tokenizer, preContext);

    const out = [];
    for (const piece of pieces) {
      if (!piece.text) continue;
      if (modelType === "BPE") {
        if (preContext.byteLevel) {
          out.push(
            ...encodePieceByteLevelBpe(
              piece,
              vocab,
              mergeRanks,
              unkId,
              preContext.trimOffsets,
            ),
          );
        } else {
          out.push(...encodePieceCharBpe(piece, vocab, mergeRanks, unkId));
        }
      } else {
        out.push(
          ...encodePieceWordPiece(piece, vocab, unkId, continuingPrefix, maxInputChars),
        );
      }
    }
    return out;
  }

  function encodeWithOffsets(rawText) {
    const text = String(rawText ?? "");
    const rawTokens = [];

    if (addedRegex && text.length > 0) {
      let last = 0;
      for (const match of text.matchAll(addedRegex)) {
        const mStart = match.index;
        const mEnd = mStart + match[0].length;
        if (mStart > last) {
          rawTokens.push(...encodeChunk(text.slice(last, mStart), last));
        }
        const entry = addedMap.get(match[0]);
        rawTokens.push({
          id: entry.id,
          offset: [mStart, mEnd],
          special: entry.special,
        });
        last = mEnd;
      }
      if (last < text.length) {
        rawTokens.push(...encodeChunk(text.slice(last), last));
      }
    } else if (text.length > 0) {
      rawTokens.push(...encodeChunk(text, 0));
    }

    const totalLen = effectivePrefix.length + rawTokens.length + effectiveSuffix.length;
    const inputIds = new BigInt64Array(totalLen);
    const attentionMask = new BigInt64Array(totalLen);
    const offsets = new Array(totalLen);
    const specials = new Array(totalLen);

    let cursor = 0;
    for (const id of effectivePrefix) {
      inputIds[cursor] = BigInt(id);
      attentionMask[cursor] = 1n;
      offsets[cursor] = [0, 0];
      specials[cursor] = true;
      cursor += 1;
    }
    for (const tok of rawTokens) {
      inputIds[cursor] = BigInt(tok.id);
      attentionMask[cursor] = 1n;
      offsets[cursor] = tok.offset;
      specials[cursor] = tok.special;
      cursor += 1;
    }
    for (const id of effectiveSuffix) {
      inputIds[cursor] = BigInt(id);
      attentionMask[cursor] = 1n;
      offsets[cursor] = [0, 0];
      specials[cursor] = true;
      cursor += 1;
    }

    return { inputIds, attentionMask, offsets, specials };
  }

  return {
    encodeWithOffsets,
    clsId,
    sepId,
    unkId,
    padId,
    vocabSize: vocab.size,
    modelType,
  };
}

/**
 * Load a HuggingFace `tokenizer.json` file from disk.
 *
 * @param {string | URL} tokenizerJsonPath
 */
export async function loadTokenizer(tokenizerJsonPath) {
  const raw = await readFile(tokenizerJsonPath, "utf8");
  const parsed = JSON.parse(raw);
  return createTokenizerFromJson(parsed);
}

/**
 * Pool BERT token hidden states per unit group (averaging multi-token spans) and
 * repeat each pooled unit vector by its `word2ph` count.
 *
 * Follows the `BertVITS2pp/wrappers/frontend.py` contract:
 * - When `groups.length === word2ph.length - 2`, wraps outer `[sop]` and `[eop]`
 *   sentinels with zero vectors (`[[], ...groups, []]`).
 * - Also accepts `groups.length === word2ph.length` directly (empty groups produce zeros).
 * - Output length is strictly `sum(word2ph) * hiddenSize`.
 *
 * @param {Float32Array | ArrayLike<number>} hiddenStates Row-major `[seqLen, hiddenSize]`
 * @param {number} seqLen
 * @param {number} hiddenSize
 * @param {number[][]} groups Token index arrays per unit
 * @param {number[]} word2ph Repeat counts summing to `phoneIds.length`
 * @returns {Float32Array}
 */
export function alignBertFeatures(hiddenStates, seqLen, hiddenSize, groups, word2ph) {
  if (!Number.isInteger(seqLen) || seqLen < 0) {
    throw new RangeError(`seqLen must be a non-negative integer, got ${seqLen}`);
  }
  if (!Number.isInteger(hiddenSize) || hiddenSize <= 0) {
    throw new RangeError(`hiddenSize must be a positive integer, got ${hiddenSize}`);
  }
  if (hiddenStates.length < seqLen * hiddenSize) {
    throw new RangeError(
      `hiddenStates length ${hiddenStates.length} < seqLen * hiddenSize (${seqLen * hiddenSize})`,
    );
  }
  if (!Array.isArray(groups) || !Array.isArray(word2ph)) {
    throw new TypeError("groups and word2ph must be arrays");
  }

  let fullGroups;
  if (groups.length === word2ph.length - 2) {
    fullGroups = [[], ...groups, []];
  } else if (groups.length === word2ph.length) {
    fullGroups = groups;
  } else {
    throw new RangeError(
      `groups length (${groups.length}) must match word2ph.length - 2 (${word2ph.length - 2}) or word2ph.length (${word2ph.length})`,
    );
  }

  let totalPhones = 0;
  for (let i = 0; i < word2ph.length; i += 1) {
    const count = word2ph[i];
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError(`word2ph[${i}] must be a non-negative integer, got ${count}`);
    }
    totalPhones += count;
  }

  const out = new Float32Array(totalPhones * hiddenSize);
  let phoneCursor = 0;

  for (let u = 0; u < word2ph.length; u += 1) {
    const repeat = word2ph[u];
    const tokenIndices = fullGroups[u];
    if (repeat > 0 && Array.isArray(tokenIndices) && tokenIndices.length > 0) {
      const valid = tokenIndices.filter(
        (idx) => Number.isInteger(idx) && idx >= 0 && idx < seqLen,
      );
      if (valid.length > 0) {
        const firstDest = phoneCursor * hiddenSize;
        if (valid.length === 1) {
          const srcBase = valid[0] * hiddenSize;
          for (let h = 0; h < hiddenSize; h += 1) {
            out[firstDest + h] = hiddenStates[srcBase + h];
          }
        } else {
          const invLen = 1 / valid.length;
          for (let k = 0; k < valid.length; k += 1) {
            const srcBase = valid[k] * hiddenSize;
            for (let h = 0; h < hiddenSize; h += 1) {
              out[firstDest + h] += hiddenStates[srcBase + h];
            }
          }
          for (let h = 0; h < hiddenSize; h += 1) {
            out[firstDest + h] *= invLen;
          }
        }

        for (let r = 1; r < repeat; r += 1) {
          const dstBase = (phoneCursor + r) * hiddenSize;
          out.copyWithin(dstBase, firstDest, firstDest + hiddenSize);
        }
      }
    }
    phoneCursor += repeat;
  }

  return out;
}

/**
 * Build a single BERT input string and per-unit character spans from `textToPhones` segments,
 * then map tokenizer offsets to unit-level `groups` (`groups.length === word2ph.length - 2`).
 *
 * @param {Array<{ language: string, text: string, phoneCounts: number[] }>} segments
 * @param {{ encodeWithOffsets: (text: string) => { inputIds: BigInt64Array, attentionMask: BigInt64Array, offsets: [number, number][], specials: boolean[] } }} tokenizer
 * @param {{ includePunct?: boolean }} [options]
 */
export function prepareSegmentBertEncoding(segments, tokenizer, { includePunct = false } = {}) {
  let bertText = "";
  const unitSpans = [];

  for (const seg of segments) {
    if (seg.language === "zh") {
      if (bertText.length > 0 && /[A-Za-z]$/.test(bertText)) {
        bertText += " ";
      }
      for (const ch of seg.text) {
        const start = bertText.length;
        bertText += ch;
        const end = bertText.length;
        unitSpans.push({ start, end, language: "zh" });
      }
    } else if (seg.language === "en") {
      const words = seg.text.split(/\s+/).filter(Boolean);
      for (const word of words) {
        if (bertText.length > 0) bertText += " ";
        const start = bertText.length;
        bertText += word;
        const end = bertText.length;
        unitSpans.push({ start, end, language: "en" });
      }
    } else {
      // Map internal pause symbol "SP" to Chinese enumeration comma "、" in BERT text
      // so ModernBERT sees natural punctuation context rather than ASCII letters "SP".
      const surface = seg.text === "SP" ? "、" : seg.text;
      const start = bertText.length;
      bertText += surface;
      const end = bertText.length;
      unitSpans.push({ start, end, language: seg.language });
    }
  }

  const encoded = tokenizer.encodeWithOffsets(bertText);
  const groups = unitSpans.map(() => []);

  for (let tokIdx = 0; tokIdx < encoded.offsets.length; tokIdx += 1) {
    if (encoded.specials[tokIdx]) continue;
    const [tStart, tEnd] = encoded.offsets[tokIdx];
    if (tEnd <= tStart) continue;

    // Collect units overlapping this token; for multi-unit spans (e.g. merged chars),
    // every overlapping ZH char gets the token, while EN words take best overlap.
    let bestEnUnit = -1;
    let bestEnOverlap = 0;

    for (let u = 0; u < unitSpans.length; u += 1) {
      const span = unitSpans[u];
      const overlap = Math.min(tEnd, span.end) - Math.max(tStart, span.start);
      if (overlap <= 0) continue;
      if (span.language === "zh") {
        groups[u].push(tokIdx);
      } else if (span.language === "en") {
        if (overlap > bestEnOverlap) {
          bestEnOverlap = overlap;
          bestEnUnit = u;
        }
      } else if (includePunct && span.language === "punct") {
        groups[u].push(tokIdx);
      }
      // Legacy models (includePunct=false) keep punctuation units zeroed, matching BertVITS2pp.
    }

    if (bestEnUnit >= 0) {
      groups[bestEnUnit].push(tokIdx);
    }
  }

  return { bertText, encoded, groups };
}
