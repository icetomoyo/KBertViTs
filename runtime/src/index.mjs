// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Public entrypoint for `@kbertvits/runtime` — zero-Python pure-ESM
 * ZH/EN G2P, ModernBERT tokenizer alignment, ONNX Runtime synthesizer,
 * and 44-byte RIFF/WAVE PCM16 encoder.
 */

export {
  G2P_SPEC_VERSION,
  SYMBOLS,
  SYMBOL_TO_ID,
  VOCAB_SIZE,
  normalizeText,
  splitClauses,
  textToPhones,
} from "./g2p.mjs";
export {
  alignBertFeatures,
  createTokenizerFromJson,
  loadTokenizer,
  prepareSegmentBertEncoding,
} from "./tokenizer.mjs";
export { encodeWavPcm16 } from "./wav.mjs";
export {
  DEFAULT_DML_MEL_BUCKETS,
  SUPPORTED_PROVIDERS,
  createSynthesizer,
  pickMelBucket,
  resolveDefaultIntraOpThreads,
  resolveProviderCandidates,
} from "./synthesizer.mjs";
