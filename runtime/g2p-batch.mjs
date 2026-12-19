#!/usr/bin/env node
// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/**
 * Batch JSONL G2P CLI for offline training preprocessing & golden parity checks.
 *
 * Reads UTF-8 JSONL lines from stdin (`{"id": "...", "text": "..."}`) and writes
 * JSONL lines to stdout (`{"id": "...", "normText": "...", "phoneIds": [...],
 * "word2ph": [...], "units": [...], "segments": [...]}`). Exits 0 on EOF and
 * non-zero with a clear stderr diagnostic on malformed input.
 */

import { createInterface } from "node:readline";
import { textToPhones } from "./src/g2p.mjs";

function buildUnits(segments, word2ph) {
  const units = [];
  let unitIdx = 0;

  for (const seg of segments) {
    if (seg.language === "zh") {
      const chars = [...seg.text];
      for (let i = 0; i < chars.length; i += 1) {
        units.push({
          text: chars[i],
          language: "zh",
          phoneCount: seg.phoneCounts[i] ?? 0,
          word2ph: word2ph[unitIdx + 1] ?? 0,
        });
        unitIdx += 1;
      }
    } else if (seg.language === "en") {
      const words = seg.text.split(/\s+/).filter(Boolean);
      for (let i = 0; i < words.length; i += 1) {
        units.push({
          text: words[i],
          language: "en",
          phoneCount: seg.phoneCounts[i] ?? 0,
          word2ph: word2ph[unitIdx + 1] ?? 0,
        });
        unitIdx += 1;
      }
    } else {
      units.push({
        text: seg.text,
        language: seg.language,
        phoneCount: seg.phoneCounts[0] ?? 0,
        word2ph: word2ph[unitIdx + 1] ?? 0,
      });
      unitIdx += 1;
    }
  }

  return units;
}

async function main() {
  process.stdin.setEncoding("utf8");
  const rl = createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  let lineNumber = 0;
  try {
    for await (const rawLine of rl) {
      lineNumber += 1;
      const line = rawLine.trim();
      if (!line) continue;

      let record;
      try {
        record = JSON.parse(line);
      } catch (err) {
        process.stderr.write(
          `[g2p-batch] Invalid JSON on line ${lineNumber}: ${err instanceof Error ? err.message : String(err)}\n`,
        );
        process.exitCode = 1;
        rl.close();
        return;
      }

      if (!record || typeof record !== "object" || Array.isArray(record)) {
        process.stderr.write(
          `[g2p-batch] Expected a JSON object on line ${lineNumber}.\n`,
        );
        process.exitCode = 1;
        rl.close();
        return;
      }

      if (typeof record.text !== "string") {
        process.stderr.write(
          `[g2p-batch] Missing string field "text" on line ${lineNumber}.\n`,
        );
        process.exitCode = 1;
        rl.close();
        return;
      }

      const { normText, phoneIds, word2ph, segments } = textToPhones(record.text);
      const units = buildUnits(segments, word2ph);
      const output = {
        id: record.id ?? null,
        normText,
        phoneIds,
        word2ph,
        units,
        segments,
      };
      process.stdout.write(`${JSON.stringify(output)}\n`);
    }
  } finally {
    rl.close();
  }
}

await main();
