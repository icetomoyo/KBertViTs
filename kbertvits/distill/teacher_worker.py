# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Self-contained isolated teacher worker for open-licensed Zero-Shot augmentation.

Designed to run inside an isolated virtual environment (e.g. ``.venv-teacher``)
where ``qwen-tts`` (Apache-2.0) is installed, keeping the main ``.venv`` strictly
free of heavy teacher dependencies. Only Python stdlib is imported at module scope.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

LANG_MAP = {
    "zh": "Chinese",
    "en": "English",
    "mix": "Auto",
    "auto": "Auto",
}


def _write_wav_mono_pcm16(path: Path, audio: Any, sample_rate: int) -> None:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(arr * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def _extract_speaker_embedding(model: Any, wav: Any, sr: int) -> Any | None:
    """Best-effort speaker embedding extraction using Qwen3-TTS built-in speaker encoder."""
    import numpy as np

    inner = getattr(model, "model", None)
    fn = getattr(inner, "extract_speaker_embedding", None)
    if not callable(fn):
        return None
    try:
        emb = fn(audio=np.asarray(wav, dtype=np.float32), sr=int(sr))
        if hasattr(emb, "detach"):
            emb = emb.detach().float().cpu().numpy()
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else None
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return None


def _read_wav_float32(path: Path) -> tuple[Any, int]:
    import numpy as np

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=-1)
        return np.asarray(data, dtype=np.float32), int(sr)
    except (ImportError, OSError, RuntimeError):
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            raise ValueError(f"Fallback wave reader expects 16-bit PCM, got {sw * 8}-bit")
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, int(sr)


def run_worker(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel

    jobs_path = Path(args.jobs)
    out_results = Path(args.out_results)
    ref_audio_path = Path(args.ref_audio)
    if not jobs_path.is_file():
        raise FileNotFoundError(f"Jobs JSONL not found: {jobs_path}")
    if not ref_audio_path.is_file():
        raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

    ref_text = args.ref_text
    if args.ref_text_file:
        ref_text = Path(args.ref_text_file).read_text(encoding="utf-8-sig").strip()
    if not ref_text:
        raise ValueError("Non-empty --ref-text or --ref-text-file is required")

    jobs: list[dict[str, Any]] = []
    with jobs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                jobs.append(json.loads(s))

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map.get(args.dtype.lower(), torch.bfloat16)
    if device == "cpu" and dtype != torch.float32:
        dtype = torch.float32

    print(
        f"[teacher_worker] Loading {args.model} on {device} (dtype={dtype})...",
        file=sys.stderr,
        flush=True,
    )
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=device,
        dtype=dtype,
    )

    ref_wav, ref_sr = _read_wav_float32(ref_audio_path)
    prompt_items = model.create_voice_clone_prompt(
        ref_audio=(ref_wav, ref_sr),
        ref_text=ref_text,
    )
    ref_spk_emb = _extract_speaker_embedding(model, ref_wav, ref_sr)

    out_results.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    skipped = 0
    failed = 0
    total = len(jobs)

    with out_results.open("w", encoding="utf-8", newline="\n") as out_fh:
        for idx, job in enumerate(jobs, start=1):
            wav_path = Path(job["audio_path"])
            text = str(job["text"])
            lang_key = str(job.get("language", "mix")).lower()
            qwen_lang = LANG_MAP.get(lang_key, "Auto")
            seed = int(job.get("seed", 1234 + idx))

            reused = wav_path.is_file() and wav_path.stat().st_size > 1024 and not args.overwrite
            spk_sim: float | None = None

            if reused:
                skipped += 1
                if ref_spk_emb is not None:
                    try:
                        cand_wav, cand_sr = _read_wav_float32(wav_path)
                        cand_emb = _extract_speaker_embedding(model, cand_wav, cand_sr)
                        if cand_emb is not None:
                            spk_sim = float(np.dot(ref_spk_emb, cand_emb))
                    except (OSError, RuntimeError, ValueError):
                        spk_sim = None
            else:
                try:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    wavs, out_sr = model.generate_voice_clone(
                        text=text,
                        language=qwen_lang,
                        voice_clone_prompt=prompt_items,
                        non_streaming_mode=True,
                    )
                    wav_arr = wavs[0]
                    _write_wav_mono_pcm16(wav_path, wav_arr, out_sr)
                    completed += 1
                    if ref_spk_emb is not None:
                        cand_emb = _extract_speaker_embedding(model, wav_arr, out_sr)
                        if cand_emb is not None:
                            spk_sim = float(np.dot(ref_spk_emb, cand_emb))
                except (RuntimeError, ValueError, OSError) as exc:
                    failed += 1
                    print(
                        f"[teacher_worker] Failed job {job.get('id')} ({idx}/{total}): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

            row = dict(job)
            if spk_sim is not None:
                row["speaker_sim"] = round(spk_sim, 6)
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_fh.flush()

            if idx % 10 == 0 or idx == total:
                print(
                    f"[teacher_worker] Progress {idx}/{total} "
                    f"(synthesized={completed}, reused={skipped}, failed={failed})",
                    file=sys.stderr,
                    flush=True,
                )

    print(
        json.dumps(
            {
                "ok": True,
                "total": total,
                "synthesized": completed,
                "reused": skipped,
                "failed": failed,
                "out_results": str(out_results),
            },
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="teacher_worker.py",
        description="Isolated Qwen3-TTS zero-shot voice cloning synthesis worker.",
    )
    p.add_argument("--jobs", required=True, help="Input synthesis jobs JSONL.")
    p.add_argument("--ref-audio", required=True, help="Clean reference WAV path.")
    p.add_argument("--ref-text", default="", help="Exact transcript of reference WAV.")
    p.add_argument("--ref-text-file", default=None, help="Optional UTF-8 file containing ref text.")
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        help="Open-licensed HuggingFace/local Qwen3-TTS Base model ID.",
    )
    p.add_argument("--device", default="auto", help="Device (auto / cuda:0 / cpu).")
    p.add_argument("--dtype", default="bfloat16", help="Torch dtype (bfloat16 / float16 / float32).")
    p.add_argument("--out-results", required=True, help="Output candidates JSONL.")
    p.add_argument("--overwrite", action="store_true", help="Re-synthesize existing WAV files.")
    return p


if __name__ == "__main__":
    sys.exit(run_worker(build_parser().parse_args()))
