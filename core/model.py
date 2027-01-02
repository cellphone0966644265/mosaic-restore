"""Unified multi-task chunk model for spherical mosaic restore.

One checkpoint contains:
  * temporal gated/partial-convolution encoder-decoder for chunk restoration
  * multi-region mask segmentation head (foreground + boundary)
  * spectral (FFT) detail refiner
  * a tangent-patch restorer used on spherical ROI patches

Modes: ``fast_restorer`` (light, default for gfx1103) and ``hq_inpaint``
(wider/deeper, still memory-safe for an iGPU with shared RAM).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    mode: str = "fast_restorer"
    base_channels: int | None = None
    temporal: bool = True
    max_freq: int = 32
    mask_channels: int = 2
    patch_channels: int | None = None

    def resolved(self) -> "ModelConfig":
        base = self.base_channels
        patch = self.patch_channels
        if base is None:
            base = 24 if self.mode == "fast_restorer" else 40
        if patch is None:
            patch = 16 if self.mode == "fast_restorer" else 24
        return ModelConfig(
            mode=self.mode,
            base_channels=int(base),
            temporal=bool(self.temporal),
            max_freq=int(self.max_freq),
            mask_channels=int(self.mask_channels),
            patch_channels=int(patch),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known}).resolved()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.resolved())


def _groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class PartialGatedConv2d(nn.Module):
    """Gated convolution with partial-convolution mask normalisation."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, padding: int | None = None):
        super().__init__()
        if padding is None:
            padding = kernel // 2
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.gate = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(_groups(out_ch), out_ch)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            xm = x * mask
            y = self.conv(xm)
            gate = torch.sigmoid(self.gate(xm))
            with torch.no_grad():
                ones = torch.ones(1, 1, self.kernel, self.kernel, dtype=x.dtype, device=x.device)
                cover = F.conv2d(mask, ones, stride=self.stride, padding=self.padding)
            y = y / cover.clamp_min(1e-3)
        else:
            y = self.conv(x)
            gate = torch.sigmoid(self.gate(x))
        y = self.norm(y * gate)
        return F.silu(y)


class TemporalGateMix(nn.Module):
    """Lightweight temporal gated mixing across a chunk [B,T,C,H,W].

    Uses explicit previous/current/next frame taps plus a 1×1 spatial gate.
    ``TemporalGateMix`` keeps the parameter layout ``temporal_w`` [C,3] softmax
    logits + ``gate`` so existing checkpoints load with ``strict=True``.

    Conv3d note (ROCm 10.2 / PyTorch 2.15 native gfx1103): the old claim that
    Conv3d/grouped kernels are missing is obsolete — depthwise temporal
    ``F.conv3d`` (kernel 3×1×1, ``groups=C``, fp32/bf16, forward/backward)
    ran cleanly in exhaustive tests.  Even so, interleaved benchmarks showed
    this explicit tap blend is as fast or faster on gfx1103 (bf16 full model
    ~1% faster, fp32 ~4–5% faster) because it avoids permute/pad copies to
    [B,C,T,H,W], so taps remain the default path.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.temporal_w = nn.Parameter(torch.zeros(ch, 3))
        self.gate = nn.Conv2d(ch, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        if t <= 1:
            return x
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        nxt = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
        tw = torch.softmax(self.temporal_w, dim=-1)
        mixed = (
            prev * tw[:, 0].view(1, 1, c, 1, 1)
            + x * tw[:, 1].view(1, 1, c, 1, 1)
            + nxt * tw[:, 2].view(1, 1, c, 1, 1)
        )
        gate = torch.sigmoid(self.gate(mixed.reshape(b * t, c, h, w))).view(b, t, c, h, w)
        return x + mixed * gate


class SpectralDetailRefiner(nn.Module):
    """Learned radial FFT amplitude filter for high-frequency detail."""

    def __init__(self, ch: int, max_freq: int = 32):
        super().__init__()
        self.ch = ch
        self.max_freq = max(2, int(max_freq))
        self.amp = nn.Parameter(torch.full((ch, self.max_freq), 0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        freq = torch.fft.rfft2(x, norm="ortho")
        fy = torch.fft.fftfreq(h, device=x.device, dtype=x.dtype).abs() * 2.0
        fx = torch.fft.rfftfreq(w, device=x.device, dtype=x.dtype) * 2.0
        ry, rx = torch.meshgrid(fy, fx, indexing="ij")
        radius = torch.sqrt(ry * ry + rx * rx) / math.sqrt(2.0)
        pos = radius * (self.max_freq - 1)
        lo = pos.floor().long().clamp(0, self.max_freq - 1)
        hi = (lo + 1).clamp(0, self.max_freq - 1)
        frac = pos - lo.to(pos.dtype)
        amp = self.amp[:, lo] * (1.0 - frac) + self.amp[:, hi] * frac  # [C,Hf,Wf]
        out = torch.fft.irfft2(freq * amp.unsqueeze(0), s=(h, w), norm="ortho")
        return x + out


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = PartialGatedConv2d(ch, ch)
        self.c2 = PartialGatedConv2d(ch, ch)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return x + self.c2(self.c1(x, mask), mask)


class PatchRestorer(nn.Module):
    """Restorer for tangent ROI patches; included in the unified checkpoint."""

    def __init__(self, channels: int = 16, max_freq: int = 32):
        super().__init__()
        c = int(channels)
        self.inp = PartialGatedConv2d(4, c)
        self.down1 = PartialGatedConv2d(c, c * 2, stride=2)
        self.down2 = PartialGatedConv2d(c * 2, c * 2, stride=2)
        self.mid = ResidualBlock(c * 2)
        self.freq = SpectralDetailRefiner(c * 2, max_freq)
        self.up1 = PartialGatedConv2d(c * 4, c * 2)
        self.up2 = PartialGatedConv2d(c * 3, c)
        self.out = nn.Conv2d(c, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, patch: torch.Tensor, mask: torch.Tensor | None = None,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        # patch [N,3,P,P] in [0,1]
        if patch.ndim == 3:
            patch = patch.unsqueeze(0)
        n, _, h, w = patch.shape
        if mask is None:
            mask = torch.zeros(n, 1, h, w, device=patch.device, dtype=patch.dtype)
        else:
            mask = mask.to(dtype=patch.dtype, device=patch.device)
            if mask.ndim == 2:
                mask = mask.view(1, 1, h, w)
            elif mask.ndim == 3:
                if mask.shape[-2:] != (h, w):
                    raise ValueError(f"mask spatial shape must be {(h, w)}, got {tuple(mask.shape)}")
                mask = mask.unsqueeze(1) if mask.shape[0] == n else mask.view(1, 1, h, w)
            elif mask.ndim != 4:
                raise ValueError(f"unsupported mask shape {tuple(mask.shape)}")
            if mask.shape[0] == 1 and n > 1:
                mask = mask.expand(n, -1, -1, -1)
        if valid is None:
            valid = torch.ones(n, 1, h, w, device=patch.device, dtype=patch.dtype)
        else:
            valid = valid.to(dtype=patch.dtype, device=patch.device)
            if valid.ndim == 2:
                valid = valid.view(1, 1, h, w)
            elif valid.ndim == 3:
                valid = valid.unsqueeze(1) if valid.shape[0] == n else valid.view(1, 1, h, w)
            elif valid.ndim == 4 and valid.shape[1] != 1:
                valid = valid[:, :1]
            if valid.shape[0] == 1 and n > 1:
                valid = valid.expand(n, -1, -1, -1)
        # pad to multiple of 4
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        x = patch
        m = mask
        v = valid
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            m = F.pad(m, (0, pad_w, 0, pad_h), mode="replicate")
            v = F.pad(v, (0, pad_w, 0, pad_h), mode="replicate")
        inp = torch.cat([x, m], dim=1)
        e0 = self.inp(inp, v)
        e1 = self.down1(e0, v)
        v1 = F.interpolate(v, size=e1.shape[-2:], mode="nearest")
        e2 = self.down2(e1, v1)
        v2 = F.interpolate(v1, size=e2.shape[-2:], mode="nearest")
        m2 = self.freq(self.mid(e2, v2))
        u1 = F.interpolate(m2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, e1], dim=1), v1)
        u2 = F.interpolate(u1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, e0], dim=1), v)
        res = self.out(u2)
        if pad_h or pad_w:
            res = res[..., :h, :w]
        return torch.clamp(patch + res, 0.0, 1.0)


class UnifiedChunkModel(nn.Module):
    """One unified model for chunk restoration + mask segmentation + patch ROI."""

    def __init__(self, config: ModelConfig | dict[str, Any] | None = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        elif isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        else:
            config = config.resolved()
        self.config = config
        c = int(config.base_channels or 24)
        self.base = c
        self.stem = PartialGatedConv2d(3, c)
        self.down1 = PartialGatedConv2d(c, c * 2, stride=2)
        self.down2 = PartialGatedConv2d(c * 2, c * 4, stride=2)
        self.mid1 = ResidualBlock(c * 4)
        self.mid2 = ResidualBlock(c * 4) if config.mode == "hq_inpaint" else nn.Identity()
        self.freq = SpectralDetailRefiner(c * 4, config.max_freq)
        self.temporal1 = TemporalGateMix(c) if config.temporal else nn.Identity()
        self.temporal2 = TemporalGateMix(c * 2) if config.temporal else nn.Identity()
        self.temporal3 = TemporalGateMix(c * 4) if config.temporal else nn.Identity()
        self.up1 = PartialGatedConv2d(c * 6, c * 2)
        self.up2 = PartialGatedConv2d(c * 3, c)
        self.dec = PartialGatedConv2d(c, c)
        self.restore_head = nn.Conv2d(c, 3, 1)
        self.mask_head = nn.Conv2d(c, config.mask_channels, 1)  # foreground + boundary
        nn.init.zeros_(self.restore_head.weight)
        nn.init.zeros_(self.restore_head.bias)
        self.patch_restorer = PatchRestorer(int(config.patch_channels or 16), config.max_freq)

    def _encode_temporal(self, x: torch.Tensor, b: int, t: int, mask: torch.Tensor | None, temporal: nn.Module) -> torch.Tensor:
        # x [B*T,C,H,W] -> temporal mixing -> back
        n, c, h, w = x.shape
        if not self.config.temporal:
            return x
        seq = x.view(b, t, c, h, w)
        seq = temporal(seq)
        return seq.reshape(n, c, h, w)

    def forward(
        self,
        rgb: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward a chunk.

        rgb: [B,T,3,H,W] float in [0,1] (or [T,3,H,W]).
        valid_mask: optional [B,T,1,H,W] or [B,1,H,W] or [1,H,W] spherical validity.
        Returns dict with restored [B,T,3,H,W], mask_logits [B,T,2,H,W].
        """
        if rgb.ndim == 4:
            rgb = rgb.unsqueeze(0)
        if rgb.ndim != 5:
            raise ValueError(f"expected [B,T,3,H,W], got {tuple(rgb.shape)}")
        b, t, ch, h, w = rgb.shape
        if ch != 3:
            raise ValueError("expected 3 RGB channels")
        if valid_mask is not None:
            v = valid_mask.to(dtype=rgb.dtype, device=rgb.device)
            if v.ndim == 3:
                v = v.view(1, 1, 1, h, w)
            elif v.ndim == 4:
                v = v.unsqueeze(1) if v.shape[0] == b and v.shape[1] == 1 else v
                if v.shape[1] == 1:
                    v = v.expand(b, t, 1, h, w)
            elif v.ndim == 5:
                if v.shape[1] == 1 and t > 1:
                    v = v.expand(b, t, 1, h, w)
            else:
                v = v.view(1, 1, 1, 1, 1).expand(b, t, 1, h, w)
            v = v.reshape(b * t, 1, h, w)
        else:
            v = torch.ones(b * t, 1, h, w, dtype=rgb.dtype, device=rgb.device)

        n = b * t
        x0 = rgb.reshape(n, 3, h, w)
        # pad to multiple of 4 for two downsamples
        ph = (4 - h % 4) % 4
        pw = (4 - w % 4) % 4
        if ph or pw:
            x0 = F.pad(x0, (0, pw, 0, ph), mode="replicate")
            v = F.pad(v, (0, pw, 0, ph), mode="replicate")
        hp, wp = x0.shape[-2:]

        e0 = self.stem(x0, v)
        e0 = self._encode_temporal(e0, b, t, None, self.temporal1)
        e0 = e0.view(n, -1, hp, wp)

        e1 = self.down1(e0, v)
        v1 = F.interpolate(v, size=e1.shape[-2:], mode="nearest")
        e1 = self._encode_temporal(e1, b, t, v1, self.temporal2)
        e1 = e1.view(n, -1, e1.shape[-2], e1.shape[-1])

        e2 = self.down2(e1, v1)
        v2 = F.interpolate(v1, size=e2.shape[-2:], mode="nearest")
        e2 = self._encode_temporal(e2, b, t, v2, self.temporal3)
        e2 = e2.view(n, -1, e2.shape[-2], e2.shape[-1])

        m = self.mid1(e2, v2)
        if not isinstance(self.mid2, nn.Identity):
            m = self.mid2(m, v2)
        m = self.freq(m)

        u1 = F.interpolate(m, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, e1], dim=1), v1)
        u2 = F.interpolate(u1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, e0], dim=1), v)
        d = self.dec(u2, v)

        logits_p = self.mask_head(d)
        # Mask-conditioned residual: the restoration head is explicitly gated
        # by the foreground mask probability so pixels outside the detected
        # mosaic receive (near) zero residual.  The small floor keeps gradient
        # flowing to the mask head early in training.
        fg_logits = logits_p[:, 0:1]
        gate = 0.05 + 0.95 * torch.sigmoid(fg_logits)
        residual_p = self.restore_head(d) * gate
        restored_p = torch.clamp(x0 + residual_p, 0.0, 1.0)
        if ph or pw:
            restored_p = restored_p[..., :h, :w]
            residual_p = residual_p[..., :h, :w]
            logits_p = logits_p[..., :h, :w]

        restored = restored_p.view(b, t, 3, h, w)
        logits = logits_p.view(b, t, logits_p.shape[1], h, w)
        out = {
            "restored": restored,
            "mask_logits": logits,
            "masks": torch.sigmoid(logits),
            "residual": residual_p.view(b, t, 3, h, w),
        }
        if return_aux:
            out["features"] = d.view(b, t, -1, h, w)
        return out

    def restore_patch(self, patch: torch.Tensor, mask: torch.Tensor | None = None,
                      valid: torch.Tensor | None = None) -> torch.Tensor:
        squeeze = patch.ndim == 3
        out = self.patch_restorer(patch, mask, valid)
        return out.squeeze(0) if squeeze else out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
