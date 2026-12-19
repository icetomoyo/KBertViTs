// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Pure-JS minimal ONNX (Opset 18, IR v8) protobuf fixture builder for zero-Python
 * `onnxruntime-node` integration tests.
 */

import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

const TEXT_ENCODER = new TextEncoder();

const ONNX_FLOAT = 1;
const ONNX_INT64 = 7;

const ATTR_INT = 2;

function encodeVarint(value) {
  let v = typeof value === "bigint" ? value : BigInt(value);
  if (v < 0n) {
    v = BigInt.asUintN(64, v);
  }
  const bytes = [];
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v !== 0n) b |= 0x80;
    bytes.push(b);
  } while (v !== 0n);
  return Uint8Array.from(bytes);
}

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

function fieldVarint(fieldNum, value) {
  return concatBytes([encodeVarint((fieldNum << 3) | 0), encodeVarint(value)]);
}

function fieldBytes(fieldNum, bytes) {
  return concatBytes([
    encodeVarint((fieldNum << 3) | 2),
    encodeVarint(bytes.length),
    bytes,
  ]);
}

function fieldString(fieldNum, str) {
  return fieldBytes(fieldNum, TEXT_ENCODER.encode(str));
}

function attrInt(name, value) {
  return concatBytes([
    fieldString(1, name),
    fieldVarint(3, value),
    fieldVarint(20, ATTR_INT),
  ]);
}

function tensorProtoFloat(name, dims, values) {
  const parts = [];
  for (const d of dims) parts.push(fieldVarint(1, d));
  parts.push(fieldVarint(2, ONNX_FLOAT));
  parts.push(fieldString(8, name));
  const f32 = Float32Array.from(values);
  parts.push(fieldBytes(9, new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength)));
  return concatBytes(parts);
}

function tensorProtoInt64(name, dims, values) {
  const parts = [];
  for (const d of dims) parts.push(fieldVarint(1, d));
  parts.push(fieldVarint(2, ONNX_INT64));
  parts.push(fieldString(8, name));
  const i64 = BigInt64Array.from(values, (v) => BigInt(v));
  parts.push(fieldBytes(9, new Uint8Array(i64.buffer, i64.byteOffset, i64.byteLength)));
  return concatBytes(parts);
}

function valueInfoProto(name, elemType, dims) {
  const dimMsgs = dims.map((d) =>
    typeof d === "string" ? fieldString(2, d) : fieldVarint(1, d),
  );
  const shapeMsg = concatBytes(dimMsgs.map((m) => fieldBytes(1, m)));
  const tensorTypeMsg = concatBytes([
    fieldVarint(1, elemType),
    fieldBytes(2, shapeMsg),
  ]);
  const typeMsg = fieldBytes(1, tensorTypeMsg);
  return concatBytes([fieldString(1, name), fieldBytes(2, typeMsg)]);
}

function nodeProto(opType, inputs, outputs, name, attrs = []) {
  const parts = [];
  for (const inp of inputs) parts.push(fieldString(1, inp));
  for (const out of outputs) parts.push(fieldString(2, out));
  parts.push(fieldString(3, name));
  parts.push(fieldString(4, opType));
  for (const attr of attrs) parts.push(fieldBytes(5, attr));
  return concatBytes(parts);
}

function buildModelProto({ graphName, inputs, outputs, initializers, nodes, opset = 18 }) {
  const graphParts = [];
  for (const n of nodes) graphParts.push(fieldBytes(1, n));
  graphParts.push(fieldString(2, graphName));
  for (const init of initializers) graphParts.push(fieldBytes(5, init));
  for (const inp of inputs) graphParts.push(fieldBytes(11, inp));
  for (const out of outputs) graphParts.push(fieldBytes(12, out));
  const graphMsg = concatBytes(graphParts);

  const opsetMsg = fieldVarint(2, opset);
  return concatBytes([
    fieldVarint(1, 8), // ir_version = 8
    fieldBytes(7, graphMsg),
    fieldBytes(8, opsetMsg), // opset_import
  ]);
}

/**
 * Build a minimal valid Opset-18 `modernbert.onnx`:
 * `(input_ids[B, S], attention_mask[B, S]) -> last_hidden_state[B, S, H]`.
 *
 * Row `id` in the embedding table has deterministic values `[(id + 1) * 0.1 + h * 0.01]`,
 * masked by `attention_mask`, enabling exact numeric verification of BERT pooling.
 */
export function buildMiniBertOnnx({ vocabSize = 64, hiddenSize = 8 } = {}) {
  const table = new Float32Array(vocabSize * hiddenSize);
  for (let id = 0; id < vocabSize; id += 1) {
    for (let h = 0; h < hiddenSize; h += 1) {
      table[id * hiddenSize + h] = (id + 1) * 0.1 + h * 0.01;
    }
  }

  return buildModelProto({
    graphName: "mini_modernbert",
    inputs: [
      valueInfoProto("input_ids", ONNX_INT64, ["batch", "seq_len"]),
      valueInfoProto("attention_mask", ONNX_INT64, ["batch", "seq_len"]),
    ],
    outputs: [
      valueInfoProto("last_hidden_state", ONNX_FLOAT, ["batch", "seq_len", hiddenSize]),
    ],
    initializers: [
      tensorProtoFloat("emb_table", [vocabSize, hiddenSize], table),
      tensorProtoInt64("unsq_last_axis", [1], [-1]),
    ],
    nodes: [
      nodeProto("Gather", ["emb_table", "input_ids"], ["gathered"], "gather_emb", [
        attrInt("axis", 0),
      ]),
      nodeProto("Cast", ["attention_mask"], ["mask_f"], "cast_mask", [
        attrInt("to", ONNX_FLOAT),
      ]),
      nodeProto("Unsqueeze", ["mask_f", "unsq_last_axis"], ["mask_3d"], "unsq_mask"),
      nodeProto("Mul", ["gathered", "mask_3d"], ["last_hidden_state"], "apply_mask"),
    ],
  });
}

/**
 * Build a minimal valid Opset-18 `vits_infer.onnx` matching `kbertvits/export/vits_onnx.py`:
 * Inputs: `phone`, `phone_lengths`, `bert`, `speaker_embedding`,
 *         `noise_scale`, `length_scale`, `noise_scale_w`, `sdp_ratio`
 * Outputs: `audio[B, 1, sum(durations) * hop_length]`, `durations[B, 1, T_phone]`.
 */
export function buildMiniVitsOnnx({
  bertChannels = 8,
  speakerChannels = 16,
  hopLength = 16,
} = {}) {
  return buildModelProto({
    graphName: "mini_vits_infer",
    inputs: [
      valueInfoProto("phone", ONNX_INT64, ["batch", "phone_length"]),
      valueInfoProto("phone_lengths", ONNX_INT64, ["batch"]),
      valueInfoProto("bert", ONNX_FLOAT, ["batch", "phone_length", bertChannels]),
      valueInfoProto("speaker_embedding", ONNX_FLOAT, ["batch", speakerChannels, 1]),
      valueInfoProto("noise_scale", ONNX_FLOAT, [1]),
      valueInfoProto("length_scale", ONNX_FLOAT, [1]),
      valueInfoProto("noise_scale_w", ONNX_FLOAT, [1]),
      valueInfoProto("sdp_ratio", ONNX_FLOAT, [1]),
    ],
    outputs: [
      valueInfoProto("audio", ONNX_FLOAT, ["batch", 1, "audio_length"]),
      valueInfoProto("durations", ONNX_FLOAT, ["batch", 1, "phone_length"]),
    ],
    initializers: [
      tensorProtoFloat("zero_f", [1], [0.0]),
      tensorProtoFloat("two_f", [1], [2.0]),
      tensorProtoFloat("phone_scale", [1], [0.001]),
      tensorProtoFloat("bert_scale", [1], [0.1]),
      tensorProtoFloat("ctrl_scale", [1], [0.01]),
      tensorProtoInt64("axis_1", [1], [1]),
      tensorProtoInt64("axis_2", [1], [2]),
      tensorProtoInt64("axes_12", [2], [1, 2]),
      tensorProtoInt64("idx_0", [], [0]),
      tensorProtoInt64("ones_2", [2], [1, 1]),
      tensorProtoInt64("hop_i64", [1], [hopLength]),
      tensorProtoInt64("axis_0", [1], [0]),
    ],
    nodes: [
      // durations[B, 1, T] = ceil(2.0 * length_scale) per phone
      nodeProto("Cast", ["phone"], ["phone_f"], "cast_phone", [attrInt("to", ONNX_FLOAT)]),
      nodeProto("Cast", ["phone_lengths"], ["pl_f"], "cast_pl", [attrInt("to", ONNX_FLOAT)]),
      nodeProto("Mul", ["phone_f", "zero_f"], ["zeros_bt"], "zeros_bt"),
      nodeProto("Add", ["zeros_bt", "two_f"], ["twos_bt"], "twos_bt"),
      nodeProto("Mul", ["twos_bt", "length_scale"], ["scaled_dur"], "scale_dur"),
      nodeProto("Ceil", ["scaled_dur"], ["dur_bt"], "ceil_dur"),
      nodeProto("Unsqueeze", ["dur_bt", "axis_1"], ["durations"], "unsq_dur"),

      // Combine phone, bert, speaker_embedding, and control scalars into bounded waveform values
      nodeProto("ReduceMean", ["bert", "axis_2"], ["bert_mean"], "mean_bert", [
        attrInt("keepdims", 0),
      ]),
      nodeProto("ReduceMean", ["speaker_embedding", "axes_12"], ["spk_mean"], "mean_spk", [
        attrInt("keepdims", 0),
      ]),
      nodeProto("Unsqueeze", ["spk_mean", "axis_1"], ["spk_b1"], "unsq_spk"),
      nodeProto("Mul", ["phone_f", "phone_scale"], ["p_term"], "scale_phone"),
      nodeProto("Mul", ["bert_mean", "bert_scale"], ["b_term"], "scale_bert"),
      nodeProto("Add", ["p_term", "b_term"], ["pb_sum"], "add_pb"),
      nodeProto("Add", ["pb_sum", "spk_b1"], ["pbs_sum"], "add_spk"),

      nodeProto("Add", ["noise_scale", "noise_scale_w"], ["ctrl_1"], "add_ctrl1"),
      nodeProto("Add", ["ctrl_1", "sdp_ratio"], ["ctrl_2"], "add_ctrl2"),
      nodeProto("Mul", ["pl_f", "zero_f"], ["pl_zero"], "zero_pl"),
      nodeProto("Add", ["ctrl_2", "pl_zero"], ["ctrl_3"], "add_pl_zero"),
      nodeProto("Mul", ["ctrl_3", "ctrl_scale"], ["ctrl_term"], "scale_ctrl"),
      nodeProto("Unsqueeze", ["ctrl_term", "axis_1"], ["ctrl_b1"], "unsq_ctrl"),
      nodeProto("Add", ["pbs_sum", "ctrl_b1"], ["raw_sig"], "add_ctrl"),
      nodeProto("Tanh", ["raw_sig"], ["bounded_bt"], "tanh_sig"),
      nodeProto("Unsqueeze", ["bounded_bt", "axis_1"], ["bounded_b1t"], "unsq_sig"),

      // Repeat along time by dur_per_phone * hop_length -> [B, 1, sum(durations) * hop_length]
      nodeProto("Cast", ["dur_bt"], ["dur_i64"], "cast_dur", [attrInt("to", ONNX_INT64)]),
      nodeProto("Gather", ["dur_i64", "idx_0"], ["dur_row0"], "gather_row0", [
        attrInt("axis", 0),
      ]),
      nodeProto("Gather", ["dur_row0", "idx_0"], ["dur_scalar"], "gather_d0", [
        attrInt("axis", 0),
      ]),
      nodeProto("Unsqueeze", ["dur_scalar", "axis_0"], ["dur_1d"], "unsq_d0"),
      nodeProto("Mul", ["dur_1d", "hop_i64"], ["samples_per_phone"], "mul_hop"),
      nodeProto("Concat", ["ones_2", "samples_per_phone"], ["tile_repeats"], "concat_rep", [
        attrInt("axis", 0),
      ]),
      nodeProto("Tile", ["bounded_b1t", "tile_repeats"], ["audio"], "tile_audio"),
    ],
  });
}

/**
 * Build a minimal HuggingFace WordPiece `tokenizer.json` covering basic ZH/EN test characters.
 */
export function buildMiniWordPieceTokenizerJson() {
  const vocab = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 2,
    "[SEP]": 3,
    "你": 4,
    "好": 5,
    "世": 6,
    "界": 7,
    "帮": 8,
    "我": 9,
    "把": 10,
    "的": 11,
    "合": 12,
    "并": 13,
    "一": 14,
    "下": 15,
    "api": 16,
    "pr": 17,
    "hel": 18,
    "##lo": 19,
    "world": 20,
    ",": 21,
    ".": 22,
    "!": 23,
    "?": 24,
  };

  return {
    version: "1.0",
    added_tokens: [
      { id: 0, content: "[PAD]", special: true },
      { id: 1, content: "[UNK]", special: true },
      { id: 2, content: "[CLS]", special: true },
      { id: 3, content: "[SEP]", special: true },
    ],
    normalizer: {
      type: "BertNormalizer",
      clean_text: true,
      handle_chinese_chars: true,
      strip_accents: false,
      lowercase: true,
    },
    pre_tokenizer: {
      type: "BertPreTokenizer",
    },
    post_processor: {
      type: "BertProcessing",
      sep: ["[SEP]", 3],
      cls: ["[CLS]", 2],
    },
    model: {
      type: "WordPiece",
      unk_token: "[UNK]",
      continuing_subword_prefix: "##",
      max_input_chars_per_word: 100,
      vocab,
    },
  };
}

/**
 * Write a complete flat KBertViTs model directory fixture to `dir`.
 */
export async function writeMiniModelDir(
  dir,
  {
    includeBert = true,
    sampleRate = 24000,
    hopLength = 16,
    bertChannels = 8,
    speakerChannels = 16,
    nVocab = 512,
  } = {},
) {
  await mkdir(dir, { recursive: true });

  const config = {
    sample_rate: sampleRate,
    hop_length: hopLength,
    bert_channels: bertChannels,
    speaker_channels: speakerChannels,
    n_vocab: nVocab,
    fp16: false,
    opset: 18,
    g2p_spec_version: "zh_en_v1",
  };
  await writeFile(join(dir, "config.json"), JSON.stringify(config, null, 2) + "\n", "utf8");

  const speakers = {
    default: Array.from({ length: speakerChannels }, (_v, i) => Number((0.05 * (i + 1)).toFixed(4))),
    narrator: Array.from({ length: speakerChannels }, (_v, i) => Number((-0.05 * (i + 1)).toFixed(4))),
  };
  await writeFile(join(dir, "speakers.json"), JSON.stringify(speakers, null, 2) + "\n", "utf8");

  const vitsBytes = buildMiniVitsOnnx({ bertChannels, speakerChannels, hopLength });
  await writeFile(join(dir, "vits_infer.onnx"), vitsBytes);

  if (includeBert) {
    const tokJson = buildMiniWordPieceTokenizerJson();
    const vocabSize = Object.keys(tokJson.model.vocab).length;
    const bertBytes = buildMiniBertOnnx({ vocabSize, hiddenSize: bertChannels });
    await writeFile(join(dir, "modernbert.onnx"), bertBytes);
    await writeFile(join(dir, "tokenizer.json"), JSON.stringify(tokJson, null, 2) + "\n", "utf8");
  }

  return { config, speakers };
}
