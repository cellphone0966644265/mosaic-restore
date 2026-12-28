"""Training losses for spherical mosaic restoration."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_weight(weight_map: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Broadcast a spatial seam weight map to [B,T,1,H,W] like target."""
    if weight_map is None:
        return torch.ones(
            target.shape[0], target.shape[1], 1, target.shape[-2], target.shape[-1],
            dtype=target.dtype, device=target.device,
        )
    w = weight_map.to(dtype=target.dtype, device=target.device)
    while w.ndim < 5:
        w = w.unsqueeze(0) if w.ndim == 3 else w.unsqueeze(0)
    if w.shape[-2:] != target.shape[-2:]:
        w = F.interpolate(w.reshape(-1, 1, w.shape[-2], w.shape[-1]), size=target.shape[-2:], mode="bilinear", align_corners=False)
        w = w.reshape(*target.shape[:2], -1, target.shape[-2], target.shape[-1])[:, :, :1]
    elif w.ndim == 5 and w.shape[1] == 1 and target.shape[1] > 1:
        w = w.expand(-1, target.shape[1], -1, -1, -1)
    return w


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        diff = torch.sqrt((pred - target) ** 2 + self.eps * self.eps)
        if weight is not None:
            w = _prepare_weight(weight, target)
            return (diff * w).sum() / w.sum().clamp_min(1e-6)
        return diff.mean()


class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = kx.t()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _grad(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t * c, 1, h, w)
        flat = F.pad(flat, (1, 1, 1, 1), mode="reflect")
        kx = self.kx.to(device=x.device, dtype=x.dtype)
        ky = self.ky.to(device=x.device, dtype=x.dtype)
        gx = F.conv2d(flat, kx)
        gy = F.conv2d(flat, ky)
        return gx.view(b, t, c, h, w), gy.view(b, t, c, h, w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        px, py = self._grad(pred)
        tx, ty = self._grad(target)
        loss = torch.sqrt((px - tx) ** 2 + 1e-6) + torch.sqrt((py - ty) ** 2 + 1e-6)
        if weight is not None:
            w = _prepare_weight(weight, target)
            return (loss * w).sum() / w.sum().clamp_min(1e-6)
        return loss.mean()


class PerceptualDetailLoss(nn.Module):
    """Multi-scale Laplacian + high-frequency spectral magnitude loss."""

    def __init__(self, scales: int = 3):
        super().__init__()
        self.scales = scales
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])
        self.register_buffer("lap", lap.view(1, 1, 3, 3))

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t * c, 1, h, w)
        out = F.conv2d(F.pad(flat, (1, 1, 1, 1), mode="reflect"), self.lap.to(device=x.device, dtype=x.dtype))
        return out.view(b, t, c, h, w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        loss = torch.zeros((), dtype=pred.dtype, device=pred.device)
        p = pred
        q = target
        for s in range(self.scales):
            lp = self._laplacian(p)
            lq = self._laplacian(q)
            term = torch.sqrt((lp - lq) ** 2 + 1e-6).mean()
            # high-frequency spectral magnitude difference on luminance
            p_l = p.mean(dim=2)
            q_l = q.mean(dim=2)
            fp = torch.fft.rfft2(p_l, norm="ortho").abs()
            fq = torch.fft.rfft2(q_l, norm="ortho").abs()
            hf = torch.sqrt((fp - fq) ** 2 + 1e-6)
            # emphasise upper half frequencies
            fh, fw = hf.shape[-2:]
            wfreq = torch.linspace(0.0, 1.0, fw, device=pred.device, dtype=pred.dtype)[None, None, None, :]
            term = term + (hf * wfreq).mean()
            loss = loss + term
            if s < self.scales - 1 and min(p.shape[-2:]) > 8:
                b, t, c, h, w = p.shape
                p = F.avg_pool2d(p.reshape(b * t, c, h, w), 2).view(b, t, c, h // 2, w // 2)
                q = F.avg_pool2d(q.reshape(b * t, c, h, w), 2).view(b, t, c, h // 2, w // 2)
        return loss / self.scales


class TemporalConsistencyLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        if pred.shape[1] < 2:
            return torch.zeros((), dtype=pred.dtype, device=pred.device)
        dp = pred[:, 1:] - pred[:, :-1]
        dt = target[:, 1:] - target[:, :-1]
        loss = torch.sqrt((dp - dt) ** 2 + 1e-6)
        if weight is not None:
            w = _prepare_weight(weight, target[:, 1:])
            return (loss * w).sum() / w.sum().clamp_min(1e-6)
        return loss.mean()


class MaskLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        target_mask: torch.Tensor,
        target_boundary: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # logits [B,T,2,H,W], target_mask [B,T,1,H,W]
        fg_logits = logits[:, :, 0:1]
        if target_boundary is None:
            # derive cheap boundary target from mask gradients
            gx = torch.zeros_like(target_mask)
            gy = torch.zeros_like(target_mask)
            gx[..., :, 1:-1] = 0.5 * (target_mask[..., :, 2:] - target_mask[..., :, :-2])
            gy[..., 1:-1, :] = 0.5 * (target_mask[..., 2:, :] - target_mask[..., :-2, :])
            target_boundary = ((gx.abs() + gy.abs()) > 0.1).to(target_mask.dtype)
        bd_logits = logits[:, :, 1:2]

        w = _prepare_weight(weight, target_mask) if weight is not None else None
        bce_fg = F.binary_cross_entropy_with_logits(fg_logits, target_mask, reduction="none")
        bce_bd = F.binary_cross_entropy_with_logits(bd_logits, target_boundary, reduction="none")
        if w is not None:
            bce_fg = (bce_fg * w).sum() / w.sum().clamp_min(1e-6)
            bce_bd = (bce_bd * w).sum() / w.sum().clamp_min(1e-6)
        else:
            bce_fg = bce_fg.mean()
            bce_bd = bce_bd.mean()

        probs = torch.sigmoid(fg_logits)
        dims = tuple(range(2, probs.ndim))
        inter = (probs * target_mask).sum(dim=dims)
        denom = probs.sum(dim=dims) + target_mask.sum(dim=dims)
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        dice_loss = 1.0 - dice.mean()
        return {
            "mask_bce": bce_fg,
            "boundary_bce": bce_bd,
            "mask_dice": dice_loss,
            "mask": bce_fg + 0.5 * bce_bd + dice_loss,
        }


class TotalLoss(nn.Module):
    def __init__(self, weights: dict[str, float] | None = None):
        super().__init__()
        default = {
            "charbonnier": 1.0,
            "edge": 0.25,
            "perceptual": 0.15,
            "temporal": 0.15,
            "mask": 0.5,
        }
        self.weights = {**default, **(weights or {})}
        self.charb = CharbonnierLoss()
        self.edge = EdgeLoss()
        self.perc = PerceptualDetailLoss()
        self.temp = TemporalConsistencyLoss()
        self.mask = MaskLoss()

    def forward(
        self,
        pred_restored: torch.Tensor,
        target: torch.Tensor,
        pred_logits: torch.Tensor,
        target_mask: torch.Tensor,
        target_boundary: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_char = self.charb(pred_restored, target, weight)
        l_edge = self.edge(pred_restored, target, weight)
        l_perc = self.perc(pred_restored, target)
        l_temp = self.temp(pred_restored, target, weight)
        m = self.mask(pred_logits, target_mask, target_boundary, weight)
        total = (
            self.weights["charbonnier"] * l_char
            + self.weights["edge"] * l_edge
            + self.weights["perceptual"] * l_perc
            + self.weights["temporal"] * l_temp
            + self.weights["mask"] * m["mask"]
        )
        return {
            "total": total,
            "charbonnier": l_char,
            "edge": l_edge,
            "perceptual": l_perc,
            "temporal": l_temp,
            "mask": m["mask"],
            "mask_bce": m["mask_bce"],
            "boundary_bce": m["boundary_bce"],
            "mask_dice": m["mask_dice"],
        }
