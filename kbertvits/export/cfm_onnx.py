# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ONNX export and parity verification for KBertViTs v3 (OT-CFM + CosyVoice3 HiFTNet)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn

from kbertvits.model.cfm import (
    CFMAcousticModel,
    TransformerProsodyDurationPredictor,
    cfm_config_from_dict,
)
from kbertvits.model.hift import export_hift_onnx, load_cosyvoice3_hift
from kbertvits.model.prior import alignment_from_durations, expand_prior

from ._onnx_utils import export_torch_to_onnx, replace_export_ops
from .bundle import G2P_SPEC_VERSION
from .modernbert_onnx import export_modernbert_onnx
from .vits_onnx import strip_weight_norm

CFM_ENCODER_INPUT_NAMES: tuple[str, ...] = (
    "phone",
    "phone_lengths",
    "bert",
    "speaker_embedding",
    "length_scale",
)
CFM_ENCODER_PROSODY_INPUT_NAMES: tuple[str, ...] = (
    "phone",
    "phone_lengths",
    "bert",
    "speaker_embedding",
    "length_scale",
    "sdp_ratio",
    "noise_scale_w",
    "dp_noise",
)
CFM_ENCODER_OUTPUT_NAMES: tuple[str, ...] = (
    "mu_exp",
    "cond_exp",
    "mel_mask",
    "durations",
)

CFM_ESTIMATOR_INPUT_NAMES: tuple[str, ...] = (
    "x_t",
    "t",
    "mu",
    "cond",
    "speaker_embedding",
    "mel_mask",
)
CFM_ESTIMATOR_OUTPUT_NAMES: tuple[str, ...] = ("velocity",)


@dataclass(frozen=True)
class CFMParityResult:
    """Numerical parity summary between PyTorch CFMAcousticModel and ONNX Runtime."""

    passed: bool
    mel_l1: float
    mel_max_abs_diff: float
    duration_max_diff: float
    mel_frames_pt: int
    mel_frames_ort: int


class CFMEncoderExportWrapper(nn.Module):
    """ONNX wrapper for legacy v3.0 Conv1d TextEncoder + DurationPredictor + expansion."""

    def __init__(self, model: CFMAcousticModel) -> None:
        super().__init__()
        self.enc_p = strip_weight_norm(model.enc_p)
        self.dp = strip_weight_norm(model.dp)
        replace_export_ops(self)
        self.eval()

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_embedding: Tensor,
        length_scale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h_x, mu_x, _, x_mask = self.enc_p(
            phone, phone_lengths, bert, speaker_embedding=speaker_embedding
        )
        log_w = self.dp(h_x, x_mask, speaker_embedding)
        w = torch.round(torch.exp(log_w) * length_scale.view(1, 1, 1)).clamp_min(1.0) * x_mask
        attn, mel_mask = alignment_from_durations(w, x_mask)
        mu_exp = expand_prior(attn, mu_x) * mel_mask
        cond_exp = expand_prior(attn, h_x) * mel_mask
        return mu_exp, cond_exp, mel_mask, w


class CFMProsodyEncoderExportWrapper(nn.Module):
    """ONNX wrapper for v3.1 Transformer prosody DP with deterministic external dp_noise."""

    def __init__(self, model: CFMAcousticModel) -> None:
        super().__init__()
        self.enc_p = strip_weight_norm(model.enc_p)
        self.dp = strip_weight_norm(model.dp)
        replace_export_ops(self)
        self.eval()

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_embedding: Tensor,
        length_scale: Tensor,
        sdp_ratio: Tensor,
        noise_scale_w: Tensor,
        dp_noise: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h_x, mu_x, _, x_mask = self.enc_p(
            phone, phone_lengths, bert, speaker_embedding=speaker_embedding
        )
        log_w = self.dp.predict_log_durations(
            h_x,
            x_mask,
            speaker_embedding,
            sdp_ratio=sdp_ratio,
            noise_scale_w=noise_scale_w,
            dp_noise=dp_noise,
        )
        w = torch.round(torch.exp(log_w) * length_scale.view(1, 1, 1)).clamp_min(1.0) * x_mask
        attn, mel_mask = alignment_from_durations(w, x_mask)
        mu_exp = expand_prior(attn, mu_x) * mel_mask
        cond_exp = expand_prior(attn, h_x) * mel_mask
        return mu_exp, cond_exp, mel_mask, w


class CFMEstimatorExportWrapper(nn.Module):
    """ONNX wrapper for the OT-CFM DiT velocity estimator (supports B=1 and B=2 CFG)."""

    def __init__(self, model: CFMAcousticModel) -> None:
        super().__init__()
        self.estimator = strip_weight_norm(model.estimator)
        replace_export_ops(self)
        self.eval()

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        mu: Tensor,
        cond: Tensor,
        speaker_embedding: Tensor,
        mel_mask: Tensor,
    ) -> Tensor:
        return self.estimator(x_t, t, mu, cond, speaker_embedding, mel_mask)


def load_cfm_checkpoint_for_export(
    checkpoint_path: str | Path,
    *,
    speaker_filter: Sequence[str] | None = None,
    use_ema: bool = True,
) -> tuple[CFMAcousticModel, dict[str, list[float]]]:
    """Load a v3 CFM checkpoint and extract (optionally filtered) speaker embeddings."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"CFM checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model_config" not in ckpt:
        raise ValueError(f"Not a valid KBertViTs v3 CFM checkpoint: {ckpt_path}")

    cfg = cfm_config_from_dict(ckpt["model_config"])
    model = CFMAcousticModel(cfg)
    state = (ckpt.get("ema_model") if use_ema else None) or ckpt["model"]
    model.load_state_dict(state, strict=True)
    model.eval()

    spk_map: dict[str, int] = {str(k): int(v) for k, v in ckpt["speaker_to_id"].items()}
    emb_weight = model.speaker_emb.weight.detach().cpu().float()

    if speaker_filter is not None:
        names = [str(n).strip() for n in speaker_filter if str(n).strip()]
        if not names:
            raise ValueError("speaker_filter must contain at least one speaker name")
        missing = [n for n in names if n not in spk_map]
        if missing:
            raise KeyError(
                f"Speakers not found in checkpoint {ckpt_path}: {missing} "
                f"(available: {sorted(spk_map)})"
            )
    else:
        names = [name for name, _ in sorted(spk_map.items(), key=lambda kv: kv[1])]

    speakers: dict[str, list[float]] = {
        name: [float(v) for v in emb_weight[spk_map[name]].tolist()] for name in names
    }
    return model, speakers


def export_cfm_encoder_onnx(
    model: CFMAcousticModel,
    output_path: str | Path,
    *,
    opset: int = 18,
    quant: str = "int8-hybrid",
) -> Path:
    """Export ``CFMEncoderExportWrapper`` (v3.0) or ``CFMProsodyEncoderExportWrapper`` (v3.1)."""
    uses_prosody_dp = isinstance(model.dp, TransformerProsodyDurationPredictor)
    wrapper: nn.Module = (
        CFMProsodyEncoderExportWrapper(model)
        if uses_prosody_dp
        else CFMEncoderExportWrapper(model)
    )
    wrapper = wrapper.to(device="cpu").eval()
    cfg = model.config
    t_ph = 16
    gen = torch.Generator().manual_seed(0)
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, t_ph), dtype=torch.int64, generator=gen)
    phone_lengths = torch.tensor([t_ph], dtype=torch.int64)
    bert = torch.randn((1, t_ph, cfg.text_encoder.bert_channels), dtype=torch.float32, generator=gen)
    speaker_embedding = torch.randn(
        (1, cfg.speaker_channels, 1), dtype=torch.float32, generator=gen
    )
    length_scale = torch.tensor([1.0], dtype=torch.float32)

    dynamic_axes = {
        "phone": {0: "batch", 1: "t_phone"},
        "phone_lengths": {0: "batch"},
        "bert": {0: "batch", 1: "t_phone"},
        "speaker_embedding": {0: "batch"},
        "mu_exp": {0: "batch", 2: "t_mel"},
        "cond_exp": {0: "batch", 2: "t_mel"},
        "mel_mask": {0: "batch", 2: "t_mel"},
        "durations": {0: "batch", 2: "t_phone"},
    }
    if uses_prosody_dp:
        sdp_ratio = torch.tensor([0.35], dtype=torch.float32)
        noise_scale_w = torch.tensor([0.8], dtype=torch.float32)
        dp_noise = torch.randn((1, 1, t_ph), dtype=torch.float32, generator=gen)
        dynamic_axes["dp_noise"] = {0: "batch", 2: "t_phone"}
        args: tuple[Tensor, ...] = (
            phone,
            phone_lengths,
            bert,
            speaker_embedding,
            length_scale,
            sdp_ratio,
            noise_scale_w,
            dp_noise,
        )
        in_names = CFM_ENCODER_PROSODY_INPUT_NAMES
    else:
        args = (phone, phone_lengths, bert, speaker_embedding, length_scale)
        in_names = CFM_ENCODER_INPUT_NAMES

    return export_torch_to_onnx(
        wrapper,
        args,
        Path(output_path),
        input_names=in_names,
        output_names=CFM_ENCODER_OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
        opset=opset,
        fp16=(quant == "fp16"),
        quant=quant,
    )


def export_cfm_estimator_onnx(
    model: CFMAcousticModel,
    output_path: str | Path,
    *,
    opset: int = 18,
    quant: str = "int8-hybrid",
) -> Path:
    """Export ``CFMEstimatorExportWrapper`` to ONNX (dynamic batch for CFG B=2 and B=1)."""
    wrapper = CFMEstimatorExportWrapper(model).to(device="cpu").eval()
    cfg = model.config
    bsz, t_mel = 2, 48
    gen = torch.Generator().manual_seed(1)
    x_t = torch.randn((bsz, cfg.n_mels, t_mel), dtype=torch.float32, generator=gen)
    t = torch.tensor([0.25, 0.25], dtype=torch.float32)
    mu = torch.randn((bsz, cfg.n_mels, t_mel), dtype=torch.float32, generator=gen)
    cond = torch.randn(
        (bsz, cfg.text_encoder.hidden_channels, t_mel), dtype=torch.float32, generator=gen
    )
    speaker_embedding = torch.randn(
        (bsz, cfg.speaker_channels, 1), dtype=torch.float32, generator=gen
    )
    mel_mask = torch.ones((bsz, 1, t_mel), dtype=torch.float32)

    dynamic_axes = {
        "x_t": {0: "batch", 2: "t_mel"},
        "t": {0: "batch"},
        "mu": {0: "batch", 2: "t_mel"},
        "cond": {0: "batch", 2: "t_mel"},
        "speaker_embedding": {0: "batch"},
        "mel_mask": {0: "batch", 2: "t_mel"},
        "velocity": {0: "batch", 2: "t_mel"},
    }
    return export_torch_to_onnx(
        wrapper,
        (x_t, t, mu, cond, speaker_embedding, mel_mask),
        Path(output_path),
        input_names=CFM_ESTIMATOR_INPUT_NAMES,
        output_names=CFM_ESTIMATOR_OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
        opset=opset,
        fp16=(quant == "fp16"),
        quant=quant,
    )


def export_cfm_model_dir(
    model: CFMAcousticModel,
    output_dir: str | Path,
    *,
    hift_weights: str | Path | None = None,
    hift_model: nn.Module | None = None,
    bert_model_or_path: nn.Module | str | Path | None = None,
    speakers: dict[str, list[float]] | None = None,
    default_voice: str | None = None,
    opset: int = 18,
    quant: str = "int8-hybrid",
    encoder_quant: str | None = None,
    hift_fp16: bool | None = None,
    n_steps: int = 10,
    cfg_scale: float = 0.7,
    temperature: float = 0.667,
    tokenizer_json: str | Path | None = None,
) -> Path:
    """Export a complete zero-Python KBertViTs v3 / v3.1 desktop ONNX bundle.

    Writes:
      - ``cfm_encoder.onnx`` (FP16 for v3.1 Transformer DP under ``int8-hybrid`` to avoid 1-frame rounding drift)
      - ``cfm_estimator.onnx``
      - ``hift_vocoder.onnx`` (FP16 with F0 predictor kept in FP32 by default)
      - ``modernbert.onnx`` + ``tokenizer.json`` (when ``bert_model_or_path`` is provided)
      - ``speakers.json``
      - ``config.json`` (``architecture: "cfm_hift_v3"``)
    """
    if hift_model is None and hift_weights is None:
        raise ValueError("Either hift_weights or hift_model must be provided for v3 export")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = model.config
    expected_spk_dim = int(cfg.speaker_channels)
    if speakers is None:
        default_vec = model.speaker_emb.weight[0].detach().cpu().float().tolist()
        speaker_map = {"default": [float(v) for v in default_vec]}
    else:
        if not speakers:
            raise ValueError("speakers mapping must contain at least one voice")
        speaker_map = {}
        for name, vec in speakers.items():
            vals = [float(v) for v in vec]
            if len(vals) != expected_spk_dim:
                raise ValueError(
                    f"Speaker {name!r} embedding length {len(vals)} != {expected_spk_dim}"
                )
            speaker_map[str(name)] = vals

    resolved_default = default_voice if (default_voice and default_voice in speaker_map) else (
        "default" if "default" in speaker_map else next(iter(speaker_map))
    )

    uses_prosody_dp = isinstance(model.dp, TransformerProsodyDurationPredictor)
    resolved_enc_quant = (
        encoder_quant
        if encoder_quant is not None
        else ("fp16" if (quant == "int8-hybrid" and uses_prosody_dp) else quant)
    )
    export_cfm_encoder_onnx(model, out_dir / "cfm_encoder.onnx", opset=opset, quant=resolved_enc_quant)
    export_cfm_estimator_onnx(model, out_dir / "cfm_estimator.onnx", opset=opset, quant=quant)

    hift = (
        hift_model
        if hift_model is not None
        else load_cosyvoice3_hift(hift_weights, device="cpu", fuse=True)  # type: ignore[arg-type]
    )
    use_hift_fp16 = (quant != "fp32") if hift_fp16 is None else bool(hift_fp16)
    export_hift_onnx(
        hift,
        out_dir / "hift_vocoder.onnx",
        opset=opset,
        fp16=use_hift_fp16,
        keep_f0_fp32=True,
    )

    has_bert = False
    if bert_model_or_path is not None:
        export_modernbert_onnx(
            bert_model_or_path,
            out_dir,
            opset=opset,
            fp16=(quant == "fp16"),
            quant=quant,
            tokenizer_json=tokenizer_json,
        )
        has_bert = True

    mel_mean = [float(v) for v in model.mel_mean.detach().cpu().float().view(-1).tolist()]
    mel_std = [float(v) for v in model.mel_std.detach().cpu().float().view(-1).tolist()]

    uses_prosody_dp = isinstance(model.dp, TransformerProsodyDurationPredictor)
    config_payload = {
        "architecture": "cfm_hift_v3",
        "prosody_version": int(cfg.prosody_version),
        "dp_type": str(cfg.dp_type),
        "bert_punct_features": bool(cfg.bert_punct_features),
        "sample_rate": int(cfg.sample_rate),
        "hop_length": int(cfg.hop_length),
        "n_fft": int(cfg.n_fft),
        "n_mels": int(cfg.n_mels),
        "bert_channels": int(cfg.text_encoder.bert_channels),
        "speaker_channels": int(cfg.speaker_channels),
        "n_vocab": int(cfg.text_encoder.n_vocab),
        "default_voice": resolved_default,
        "mel_mean": mel_mean,
        "mel_std": mel_std,
        "cfm_defaults": {
            "n_steps": int(n_steps),
            "cfg_scale": float(cfg_scale),
            "temperature": float(temperature),
            "sdp_ratio": 0.35 if uses_prosody_dp else 0.0,
            "noise_scale_w": 0.8,
            "schedule": "cosine",
        },
        "files": {
            "modernbert": "modernbert.onnx" if has_bert else None,
            "cfm_encoder": "cfm_encoder.onnx",
            "cfm_estimator": "cfm_estimator.onnx",
            "hift_vocoder": "hift_vocoder.onnx",
        },
        "quant": quant,
        "hift_fp16": use_hift_fp16,
        "opset": int(opset),
        "g2p_spec_version": G2P_SPEC_VERSION,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "speakers.json").write_text(
        json.dumps(speaker_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def verify_cfm_onnx_parity(
    model: CFMAcousticModel,
    model_dir: str | Path,
    *,
    speaker_index: int = 0,
    t_phone: int = 24,
    n_steps: int = 10,
    cfg_scale: float = 0.7,
    temperature: float = 0.667,
    seed: int = 1234,
    max_mel_l1: float = 0.15,
) -> CFMParityResult:
    """Verify end-to-end Mel parity between PyTorch ``CFMAcousticModel`` and ONNX Runtime."""
    m_dir = Path(model_dir)
    cfg_json = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
    mel_mean = np.asarray(cfg_json["mel_mean"], dtype=np.float32).reshape(1, -1, 1)
    mel_std = np.asarray(cfg_json["mel_std"], dtype=np.float32).reshape(1, -1, 1)

    model_cpu = model.to(device="cpu").eval()
    cfg = model_cpu.config
    gen = torch.Generator().manual_seed(seed)
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, t_phone), dtype=torch.int64, generator=gen)
    phone_lengths = torch.tensor([t_phone], dtype=torch.int64)
    bert = torch.randn((1, t_phone, cfg.text_encoder.bert_channels), dtype=torch.float32, generator=gen)
    sid = torch.tensor([speaker_index], dtype=torch.int64)
    spk_vec = model_cpu.speaker_emb(sid).detach().unsqueeze(-1).numpy().astype(np.float32)

    uses_prosody_dp = isinstance(model_cpu.dp, TransformerProsodyDurationPredictor)
    sdp_ratio_val = 0.35 if uses_prosody_dp else 0.0
    noise_scale_w_val = 0.8

    with torch.no_grad():
        mel_pt, _, w_pt = model_cpu.infer_mel(
            phone,
            phone_lengths,
            bert,
            sid,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            length_scale=1.0,
            sdp_ratio=sdp_ratio_val,
            noise_scale_w=noise_scale_w_val,
            seed=seed,
        )
    mel_pt_np = mel_pt.numpy()
    w_pt_np = w_pt.numpy()

    enc_sess = ort.InferenceSession(
        str(m_dir / "cfm_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    est_sess = ort.InferenceSession(
        str(m_dir / "cfm_estimator.onnx"), providers=["CPUExecutionProvider"]
    )
    try:
        enc_feeds: dict[str, np.ndarray] = {
            "phone": phone.numpy(),
            "phone_lengths": phone_lengths.numpy(),
            "bert": bert.numpy(),
            "speaker_embedding": spk_vec,
            "length_scale": np.array([1.0], dtype=np.float32),
        }
        enc_in_names = {inp.name for inp in enc_sess.get_inputs()}
        if "dp_noise" in enc_in_names:
            dp_gen = torch.Generator(device="cpu").manual_seed(int(seed) ^ 0x5A17)
            dp_noise_np = torch.randn(
                (1, 1, t_phone), generator=dp_gen, dtype=torch.float32
            ).numpy()
            enc_feeds["sdp_ratio"] = np.array([sdp_ratio_val], dtype=np.float32)
            enc_feeds["noise_scale_w"] = np.array([noise_scale_w_val], dtype=np.float32)
            enc_feeds["dp_noise"] = dp_noise_np

        mu_exp, cond_exp, mel_mask, w_ort = enc_sess.run(
            list(CFM_ENCODER_OUTPUT_NAMES),
            enc_feeds,
        )
        t_mel = int(mu_exp.shape[-1])
        x0_gen = torch.Generator(device="cpu").manual_seed(seed)
        x = (
            torch.randn((1, cfg.n_mels, t_mel), generator=x0_gen, dtype=torch.float32).numpy()
            * float(temperature)
            * mel_mask
        ).astype(np.float32)

        u = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float32)
        t_grid = 1.0 - np.cos(0.5 * math.pi * u)

        use_cfg = float(cfg_scale) > 0.0
        if use_cfg:
            mu_cat = np.concatenate([mu_exp, np.zeros_like(mu_exp)], axis=0)
            cond_cat = np.concatenate([cond_exp, np.zeros_like(cond_exp)], axis=0)
            spk_cat = np.concatenate([spk_vec, np.zeros_like(spk_vec)], axis=0)
            mask_cat = np.concatenate([mel_mask, mel_mask], axis=0)

        for idx in range(n_steps):
            t_cur = float(t_grid[idx])
            dt = float(t_grid[idx + 1] - t_cur)
            if use_cfg:
                v_both = est_sess.run(
                    ["velocity"],
                    {
                        "x_t": np.concatenate([x, x], axis=0),
                        "t": np.array([t_cur, t_cur], dtype=np.float32),
                        "mu": mu_cat,
                        "cond": cond_cat,
                        "speaker_embedding": spk_cat,
                        "mel_mask": mask_cat,
                    },
                )[0]
                v_cond, v_uncond = v_both[:1], v_both[1:]
                v = (1.0 + float(cfg_scale)) * v_cond - float(cfg_scale) * v_uncond
            else:
                v = est_sess.run(
                    ["velocity"],
                    {
                        "x_t": x,
                        "t": np.array([t_cur], dtype=np.float32),
                        "mu": mu_exp,
                        "cond": cond_exp,
                        "speaker_embedding": spk_vec,
                        "mel_mask": mel_mask,
                    },
                )[0]
            x = (x + dt * v) * mel_mask

        mel_ort = (x * mel_std + mel_mean) * mel_mask
    finally:
        del enc_sess
        del est_sess

    n_fr = min(int(mel_pt_np.shape[-1]), int(mel_ort.shape[-1]))
    diff = np.abs(mel_pt_np[..., :n_fr] - mel_ort[..., :n_fr])
    mel_l1 = float(diff.mean())
    mel_max = float(diff.max())
    dur_max = float(np.abs(w_pt_np - w_ort).max())
    passed = (
        math.isfinite(mel_l1)
        and mel_l1 <= max_mel_l1
        and abs(int(mel_pt_np.shape[-1]) - int(mel_ort.shape[-1])) <= 2
    )
    return CFMParityResult(
        passed=passed,
        mel_l1=mel_l1,
        mel_max_abs_diff=mel_max,
        duration_max_diff=dur_max,
        mel_frames_pt=int(mel_pt_np.shape[-1]),
        mel_frames_ort=int(mel_ort.shape[-1]),
    )
