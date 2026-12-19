// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Single-source ZH/EN phoneme symbol table (`zh_en_v1`).
 *
 * Compact vocabulary (`VOCAB_SIZE = 298 <= 512`) matching `tiny_24k_config(n_vocab=512)`:
 * - Special tokens: blank (0), sop (1), eop (2), unk (3)
 * - Punctuation pause tokens: , . ? ! ; - SP
 * - Mandarin initials (23) + toned opencpop-style finals (39 * 5 = 195)
 * - English CMUdict ARPAbet consonants (24) + stressed vowels (15 * 3 = 45)
 */

export const G2P_SPEC_VERSION = "zh_en_v1";

export const SPECIAL_SYMBOLS = Object.freeze(["blank", "sop", "eop", "unk"]);

export const PUNCT_SYMBOLS = Object.freeze([",", ".", "?", "!", ";", "-", "SP"]);

export const ZH_INITIALS = Object.freeze([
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
  "zh",
  "ch",
  "sh",
  "r",
  "z",
  "c",
  "s",
  "y",
  "w",
]);

export const ZH_BASE_FINALS = Object.freeze([
  "a",
  "ai",
  "an",
  "ang",
  "ao",
  "o",
  "ong",
  "ou",
  "e",
  "ei",
  "en",
  "eng",
  "er",
  "i",
  "ia",
  "ian",
  "iang",
  "iao",
  "ie",
  "in",
  "ing",
  "iong",
  "iu",
  "ir",
  "i0",
  "u",
  "ua",
  "uai",
  "uan",
  "uang",
  "ui",
  "un",
  "uo",
  "v",
  "van",
  "ve",
  "vn",
  "ng",
  "m",
]);

export const ZH_FINALS = Object.freeze(
  ZH_BASE_FINALS.flatMap((final) => [1, 2, 3, 4, 5].map((tone) => `${final}${tone}`)),
);

export const EN_CONSONANTS = Object.freeze([
  "B",
  "CH",
  "D",
  "DH",
  "F",
  "G",
  "HH",
  "JH",
  "K",
  "L",
  "M",
  "N",
  "NG",
  "P",
  "R",
  "S",
  "SH",
  "T",
  "TH",
  "V",
  "W",
  "Y",
  "Z",
  "ZH",
]);

export const EN_BASE_VOWELS = Object.freeze([
  "AA",
  "AE",
  "AH",
  "AO",
  "AW",
  "AY",
  "EH",
  "ER",
  "EY",
  "IH",
  "IY",
  "OW",
  "OY",
  "UH",
  "UW",
]);

export const EN_VOWELS = Object.freeze(
  EN_BASE_VOWELS.flatMap((vowel) => [0, 1, 2].map((stress) => `${vowel}${stress}`)),
);

export const EN_SYMBOLS = Object.freeze([...EN_CONSONANTS, ...EN_VOWELS]);

export const SYMBOLS = Object.freeze([
  ...SPECIAL_SYMBOLS,
  ...PUNCT_SYMBOLS,
  ...ZH_INITIALS,
  ...ZH_FINALS,
  ...EN_SYMBOLS,
]);

export const SYMBOL_TO_ID = Object.freeze(
  Object.fromEntries(SYMBOLS.map((symbol, index) => [symbol, index])),
);

export const VOCAB_SIZE = SYMBOLS.length;
