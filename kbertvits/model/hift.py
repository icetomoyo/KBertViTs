# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# Adapted from FunAudioLLM/CosyVoice (Apache-2.0 License):
#   Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)
#   Licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0)
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""ONNX-exportable Apache-2.0 Fun-CosyVoice3 CausalHiFTGenerator vocoder (24 kHz, 50 Hz 80-Mel)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import get_window
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations

from .spectral import MelConfig


def cosyvoice3_mel_config() -> MelConfig:
    """Exact 24 kHz 50 Hz 80-bin Slaney Log-Mel config matching Fun-CosyVoice3 ``hift.pt``."""
    return MelConfig(
        sample_rate=24000,
        n_fft=1920,
        win_length=1920,
        hop_length=480,
        n_mels=80,
        f_min=0.0,
        f_max=12000.0,
    )


class _HiFTSnake(nn.Module):
    """Channel-wise Snake periodic activation matching CosyVoice3 ``hift.pt`` weights."""

    def __init__(self, in_features: int, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((in_features,), float(alpha)))

    def forward(self, x: Tensor) -> Tensor:
        a = self.alpha.unsqueeze(0).unsqueeze(-1)
        return x + (1.0 / (a + 1e-9)) * torch.sin(a * x).pow(2)


class _CausalConv1d(nn.Conv1d):
    """Causal left- or right-padded 1D convolution matching CosyVoice3."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        causal_type: str = "left",
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
        )
        if stride != 1:
            raise ValueError(f"_CausalConv1d expects stride=1, got {stride}")
        if causal_type not in ("left", "right"):
            raise ValueError(f"Unsupported causal_type: {causal_type!r}")
        self.causal_padding = int((kernel_size * dilation - dilation) / 2) * 2 + (
            kernel_size + 1
        ) % 2
        self.causal_type = causal_type

    def forward(self, x: Tensor) -> Tensor:
        if self.causal_type == "left":
            x = F.pad(x, (self.causal_padding, 0))
        else:
            x = F.pad(x, (0, self.causal_padding))
        return super().forward(x)


class _CausalConv1dDownSample(nn.Conv1d):
    """Causal strided downsampling 1D convolution."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0)
        self.causal_padding = stride - 1

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, (self.causal_padding, 0)))


class _CausalConv1dUpsample(nn.Conv1d):
    """Nearest-neighbor upsample followed by causal 1D convolution."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0)
        self.causal_padding = kernel_size - 1
        self.upsample = nn.Upsample(scale_factor=stride, mode="nearest")

    def forward(self, x: Tensor) -> Tensor:
        x = self.upsample(x)
        return super().forward(F.pad(x, (self.causal_padding, 0)))


class _HiFTResBlock(nn.Module):
    """Causal Snake-activated multi-dilation residual block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    _CausalConv1d(channels, channels, kernel_size, 1, dilation=d, causal_type="left")
                )
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    _CausalConv1d(channels, channels, kernel_size, 1, dilation=1, causal_type="left")
                )
                for _ in dilations
            ]
        )
        self.activations1 = nn.ModuleList([_HiFTSnake(channels) for _ in dilations])
        self.activations2 = nn.ModuleList([_HiFTSnake(channels) for _ in dilations])

    def forward(self, x: Tensor) -> Tensor:
        for c1, c2, a1, a2 in zip(
            self.convs1, self.convs2, self.activations1, self.activations2, strict=True
        ):
            x = x + c2(a2(c1(a1(x))))
        return x


class _OnnxSineGen2(nn.Module):
    """ONNX-friendly continuous-phase multi-harmonic sine + noise excitation generator."""

    harmonics: Tensor
    rand_ini: Tensor

    def __init__(
        self,
        sampling_rate: int = 24000,
        upsample_scale: int = 480,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sampling_rate = float(sampling_rate)
        self.upsample_scale = int(upsample_scale)
        self.harmonic_num = int(harmonic_num)
        self.sine_amp = float(sine_amp)
        self.noise_std = float(noise_std)
        self.voiced_threshold = float(voiced_threshold)

        self.register_buffer(
            "harmonics",
            torch.arange(1, harmonic_num + 2, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )
        gen = torch.Generator().manual_seed(1986)
        rand_ini = torch.rand(1, 1, harmonic_num + 1, generator=gen, dtype=torch.float32)
        rand_ini[:, :, 0] = 0.0
        self.register_buffer("rand_ini", rand_ini, persistent=False)

    def forward(self, f0_frame: Tensor, source_noise: Tensor) -> Tensor:
        """Synthesize harmonic + noise excitation ``(B, T_mel * 480, 9)`` from ``f0_frame (B, T_mel, 1)``."""
        fn_frame = f0_frame * self.harmonics.to(device=f0_frame.device, dtype=f0_frame.dtype)
        rad = fn_frame / self.sampling_rate
        rad = rad - torch.floor(rad)

        batch_size, t_len, _ = rad.shape
        zeros_tail = torch.zeros(
            (batch_size, t_len - 1, self.harmonic_num + 1),
            device=rad.device,
            dtype=rad.dtype,
        )
        ini_head = self.rand_ini.to(device=rad.device, dtype=rad.dtype).expand(batch_size, 1, -1)
        rad = rad + torch.cat([ini_head, zeros_tail], dim=1)

        phase = torch.cumsum(rad, dim=1) * (2.0 * math.pi * float(self.upsample_scale))
        phase_up = F.interpolate(
            phase.transpose(1, 2),
            scale_factor=float(self.upsample_scale),
            mode="nearest",
        ).transpose(1, 2)
        sine_waves = torch.sin(phase_up) * self.sine_amp

        f0_up = F.interpolate(
            f0_frame.transpose(1, 2),
            scale_factor=float(self.upsample_scale),
            mode="nearest",
        ).transpose(1, 2)
        uv = (f0_up > self.voiced_threshold).to(dtype=f0_up.dtype)
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        return sine_waves * uv + noise_amp * source_noise.to(dtype=sine_waves.dtype)


class _SourceModuleHnNSF(nn.Module):
    """Harmonic-plus-Noise Neural Source-Filter (HnNSF) excitation module."""

    def __init__(
        self,
        sampling_rate: int = 24000,
        upsample_scale: int = 480,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.l_sin_gen = _OnnxSineGen2(
            sampling_rate=sampling_rate,
            upsample_scale=upsample_scale,
            harmonic_num=harmonic_num,
            sine_amp=sine_amp,
            noise_std=add_noise_std,
            voiced_threshold=voiced_threshold,
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, f0_frame: Tensor, source_noise: Tensor) -> Tensor:
        sine_wavs = self.l_sin_gen(f0_frame, source_noise)
        return self.l_tanh(self.l_linear(sine_wavs))


class CausalConvRNNF0Predictor(nn.Module):
    """Causal 5-layer Conv1d+ELU pitch predictor mapping 80-Mel frames to F0 (Hz)."""

    def __init__(
        self,
        num_class: int = 1,
        in_channels: int = 80,
        cond_channels: int = 512,
    ) -> None:
        super().__init__()
        self.condnet = nn.Sequential(
            weight_norm(_CausalConv1d(in_channels, cond_channels, 4, causal_type="right")),
            nn.ELU(),
            weight_norm(_CausalConv1d(cond_channels, cond_channels, 3, causal_type="left")),
            nn.ELU(),
            weight_norm(_CausalConv1d(cond_channels, cond_channels, 3, causal_type="left")),
            nn.ELU(),
            weight_norm(_CausalConv1d(cond_channels, cond_channels, 3, causal_type="left")),
            nn.ELU(),
            weight_norm(_CausalConv1d(cond_channels, cond_channels, 3, causal_type="left")),
            nn.ELU(),
        )
        self.classifier = nn.Linear(cond_channels, num_class)

    def forward(self, x: Tensor) -> Tensor:
        h = self.condnet(x).transpose(1, 2)
        return torch.abs(self.classifier(h))


class CausalHiFTGenerator(nn.Module):
    """ONNX-exportable Fun-CosyVoice3 CausalHiFTGenerator (50 Hz 80-Mel -> 24 kHz mono audio).

    Uses pure ``Conv1d`` / ``ConvTranspose1d`` exact 16-point micro-STFT/iSTFT so the
    exported Opset-18 ONNX graph requires zero custom operators and runs cleanly on
    CPU, DirectML, and ``onnxruntime-node``.
    """

    dft_basis: Tensor
    idft_basis: Tensor
    win_sq: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.sample_rate = 24000
        self.hop_length = 480
        self.n_mels = 80
        self.n_fft = 16
        self.hop_len = 4
        self.lrelu_slope = 0.1
        self.audio_limit = 0.99

        upsample_rates = (8, 5, 3)
        upsample_kernels = (16, 11, 7)
        base_ch = 512
        self.num_upsamples = len(upsample_rates)
        self.num_kernels = 3

        self.m_source = _SourceModuleHnNSF(
            sampling_rate=self.sample_rate,
            upsample_scale=self.hop_length,
            harmonic_num=8,
            sine_amp=0.1,
            add_noise_std=0.003,
            voiced_threshold=10.0,
        )
        self.conv_pre = weight_norm(_CausalConv1d(80, base_ch, 5, 1, causal_type="right"))
        self.ups = nn.ModuleList(
            [
                weight_norm(
                    _CausalConv1dUpsample(
                        base_ch // (2**i),
                        base_ch // (2 ** (i + 1)),
                        k,
                        u,
                    )
                )
                for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels, strict=True))
            ]
        )
        self.source_downs = nn.ModuleList(
            [
                _CausalConv1dDownSample(18, 256, 30, 15),
                _CausalConv1dDownSample(18, 128, 6, 3),
                _CausalConv1d(18, 64, 1, 1, causal_type="left"),
            ]
        )
        self.source_resblocks = nn.ModuleList(
            [
                _HiFTResBlock(256, 7, (1, 3, 5)),
                _HiFTResBlock(128, 7, (1, 3, 5)),
                _HiFTResBlock(64, 11, (1, 3, 5)),
            ]
        )
        self.resblocks = nn.ModuleList()
        for i in range(self.num_upsamples):
            ch = base_ch // (2 ** (i + 1))
            for k in (3, 7, 11):
                self.resblocks.append(_HiFTResBlock(ch, k, (1, 3, 5)))

        self.conv_post = weight_norm(_CausalConv1d(64, 18, 7, 1, causal_type="left"))
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.f0_predictor = CausalConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512)

        win = torch.from_numpy(get_window("hann", self.n_fft, fftbins=True).astype(np.float64))
        n_freqs = self.n_fft // 2 + 1
        k_idx = torch.arange(n_freqs, dtype=torch.float64).unsqueeze(1)
        n_idx = torch.arange(self.n_fft, dtype=torch.float64).unsqueeze(0)
        angle = 2.0 * math.pi * k_idx * n_idx / float(self.n_fft)

        dft_cos = torch.cos(angle) * win.unsqueeze(0)
        dft_sin = -torch.sin(angle) * win.unsqueeze(0)
        dft_basis = torch.cat([dft_cos, dft_sin], dim=0).unsqueeze(1).to(dtype=torch.float32)

        scale = torch.full((n_freqs, 1), 2.0 / float(self.n_fft), dtype=torch.float64)
        scale[0, 0] = 1.0 / float(self.n_fft)
        scale[-1, 0] = 1.0 / float(self.n_fft)
        idft_cos = scale * torch.cos(angle) * win.unsqueeze(0)
        idft_sin = -scale * torch.sin(angle) * win.unsqueeze(0)
        idft_basis = torch.cat([idft_cos, idft_sin], dim=0).unsqueeze(1).to(dtype=torch.float32)
        win_sq = (win * win).view(1, 1, self.n_fft).to(dtype=torch.float32)

        self.register_buffer("dft_basis", dft_basis, persistent=False)
        self.register_buffer("idft_basis", idft_basis, persistent=False)
        self.register_buffer("win_sq", win_sq, persistent=False)

    def fuse_weight_norm(self) -> CausalHiFTGenerator:
        """Fuse all ``weight_norm`` parametrizations in-place for fast ONNX/CPU inference."""
        for module in self.modules():
            if hasattr(module, "parametrizations") and "weight" in module.parametrizations:
                remove_parametrizations(module, "weight", leave_parametrized=True)
        return self

    def _stft_conv(self, s: Tensor) -> Tensor:
        pad = self.n_fft // 2
        s_pad = F.pad(s, (pad, pad), mode="reflect")
        return F.conv1d(
            s_pad,
            self.dft_basis.to(device=s.device, dtype=s.dtype),
            stride=self.hop_len,
            padding=0,
        )

    def _istft_conv(self, mag: Tensor, phase: Tensor) -> Tensor:
        pad = self.n_fft // 2
        mag_c = torch.clamp(mag, max=1e2)
        spec_ri = torch.cat([mag_c * torch.cos(phase), mag_c * torch.sin(phase)], dim=1)
        audio = F.conv_transpose1d(
            spec_ri,
            self.idft_basis.to(device=mag.device, dtype=mag.dtype),
            stride=self.hop_len,
            padding=pad,
        )
        ones = torch.ones_like(mag_c[:1, :1, :])
        env = F.conv_transpose1d(
            ones,
            self.win_sq.to(device=mag.device, dtype=mag.dtype),
            stride=self.hop_len,
            padding=pad,
        )
        return audio / env.clamp_min(1e-8)

    def forward(self, mel: Tensor, source_noise: Tensor | None = None) -> Tensor:
        """Synthesize 24 kHz mono audio ``(B, 1, T_mel * 480)`` from 80-Mel ``(B, 80, T_mel)``."""
        mel_f = mel.float()
        if source_noise is None:
            gen = torch.Generator(device="cpu").manual_seed(1986)
            source_noise = torch.rand(
                (mel_f.shape[0], mel_f.shape[-1] * self.hop_length, 9),
                generator=gen,
                dtype=torch.float32,
            ).to(device=mel_f.device)
        with torch.amp.autocast(device_type=mel_f.device.type, enabled=False):
            f0 = self.f0_predictor(mel_f)  # (B, T_mel, 1)
            s = self.m_source(f0, source_noise.float()).transpose(1, 2)  # (B, 1, T_mel * 480)
            s_stft = self._stft_conv(s)

            x = self.conv_pre(mel_f)
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, self.lrelu_slope)
                x = self.ups[i](x)
                if i == self.num_upsamples - 1:
                    x = self.reflection_pad(x)
                x = x + self.source_resblocks[i](self.source_downs[i](s_stft))
                xs = (
                    self.resblocks[i * 3](x)
                    + self.resblocks[i * 3 + 1](x)
                    + self.resblocks[i * 3 + 2](x)
                )
                x = xs / 3.0

            x = F.leaky_relu(x)
            x = self.conv_post(x)
            mag = torch.exp(x[:, : self.n_fft // 2 + 1, :])
            phase = torch.sin(x[:, self.n_fft // 2 + 1 :, :])
            wav = self._istft_conv(mag, phase)
            return torch.clamp(wav, -self.audio_limit, self.audio_limit)


def load_cosyvoice3_hift(
    weights_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    fuse: bool = False,
) -> CausalHiFTGenerator:
    """Load Apache-2.0 Fun-CosyVoice3 ``hift.pt`` weights with strict key verification."""
    model = CausalHiFTGenerator()
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"HiFTNet weight mismatch for {weights_path}: missing={missing}, unexpected={unexpected}"
        )
    if fuse:
        model.fuse_weight_norm()
    return model.eval().to(device)


def export_hift_onnx(
    hift_model: CausalHiFTGenerator,
    output_path: str | Path,
    *,
    opset: int = 18,
    fp16: bool = True,
    keep_f0_fp32: bool = True,
) -> Path:
    """Export ``CausalHiFTGenerator`` to standard Opset-18 ONNX (optionally FP16 with FP32 F0)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from kbertvits.export._onnx_utils import topological_sort_graph

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_copy = copy.deepcopy(hift_model).cpu().eval().fuse_weight_norm()

    dummy_mel = torch.randn(1, 80, 40, dtype=torch.float32)
    dummy_noise = torch.rand(1, 40 * 480, 9, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            export_copy,
            (dummy_mel, dummy_noise),
            str(out_path),
            input_names=["mel", "source_noise"],
            output_names=["audio"],
            dynamic_axes={
                "mel": {0: "batch", 2: "mel_frames"},
                "source_noise": {0: "batch", 1: "samples"},
                "audio": {0: "batch", 2: "audio_samples"},
            },
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )

    if fp16:
        model_proto = onnx.load(str(out_path))
        graph = model_proto.graph
        existing_names = {init.name for init in graph.initializer}
        existing_names.update(out for node in graph.node for out in node.output if out)
        cast_nodes: list[onnx.NodeProto] = []
        for init in graph.initializer:
            if init.data_type != TensorProto.FLOAT:
                continue
            if any(tok in init.name for tok in ("dft_basis", "idft_basis", "win_sq")):
                continue
            if keep_f0_fp32 and "f0_predictor" in init.name:
                continue
            arr = numpy_helper.to_array(init)
            if arr.size < 256:
                continue
            if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > 65000.0:
                continue
            orig_name = init.name
            fp16_name = f"{orig_name}__fp16"
            while fp16_name in existing_names:
                fp16_name += "_"
            existing_names.add(fp16_name)
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
            )
        if cast_nodes:
            existing_nodes = list(graph.node)
            del graph.node[:]
            graph.node.extend(cast_nodes)
            graph.node.extend(existing_nodes)
        topological_sort_graph(graph)
        onnx.save(model_proto, str(out_path))

    onnx.checker.check_model(str(out_path))
    return out_path
