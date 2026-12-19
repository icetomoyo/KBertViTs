// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Pure-JS 44-byte RIFF/WAVE PCM16 mono encoder (zero FFmpeg, zero native deps).
 */

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i += 1) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

/**
 * Encode floating-point mono PCM samples in `[-1, 1]` into a 44-byte header
 * RIFF/WAVE signed 16-bit little-endian buffer (`byteLength === 44 + pcm.length * 2`).
 *
 * @param {Float32Array | ArrayLike<number>} pcm
 * @param {number} sampleRate
 * @returns {Uint8Array}
 */
export function encodeWavPcm16(pcm, sampleRate) {
  if (!pcm || typeof pcm.length !== "number") {
    throw new TypeError("pcm must be a Float32Array or array-like of samples");
  }
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`sampleRate must be a positive integer, got ${sampleRate}`);
  }

  const numSamples = pcm.length;
  const dataSize = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  // RIFF header
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");

  // fmt chunk (PCM16 mono)
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, sampleRate, true); // SampleRate
  view.setUint32(28, sampleRate * 2, true); // ByteRate = SampleRate * 1 * 16/8
  view.setUint16(32, 2, true); // BlockAlign = 1 * 16/8
  view.setUint16(34, 16, true); // BitsPerSample = 16

  // data chunk
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  for (let i = 0; i < numSamples; i += 1) {
    const raw = pcm[i];
    if (!Number.isFinite(raw)) {
      view.setInt16(44 + i * 2, 0, true);
      continue;
    }
    const clamped = raw < -1 ? -1 : raw > 1 ? 1 : raw;
    const scaled = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    const int16 = scaled < -32768 ? -32768 : scaled > 32767 ? 32767 : scaled;
    view.setInt16(44 + i * 2, int16, true);
  }

  return new Uint8Array(buffer);
}
