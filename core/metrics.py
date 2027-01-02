"""Validation metrics for restoration and spherical mask quality."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _prep_weight(weight: torch.Tensor | None, ref: torch.Tensor, ndim: int = 5) -> torch.Tensor:
    if weight is None:
        return torch.ones(
            (1,) * (ndim - 2) + tuple(ref.shape[-2:]), dtype=ref.dtype, device=ref.device
        )
    w = weight.to(device=ref.device, dtype=ref.dtype)
    while w.ndim < ndim:
        w = w.unsqueeze(0)
    if w.shape[-2:] != ref.shape[-2:]:
        w = F.interpolate(
            w.reshape(-1, 1, w.shape[-2], w.shape[-1]),
            size=ref.shape[-2:], mode="bilinear", align_corners=False,
        ).reshape(*((1,) * (ndim - 4)), 1, *ref.shape[-2:])
    return w


def area_weight_from_dirs(dirs: np.ndarray | None, height: int, width: int, device=None, dtype=torch.float32) -> torch.Tensor | None:
    """Cos(lat) solid-angle weight map for an ERP/tangent carrier."""
    if dirs is None:
        return None
    d = np.asarray(dirs, dtype=np.float64)
    if d.shape[0] != height or d.shape[1] != width:
        return None
    coslat = np.sqrt(np.clip(1.0 - d[..., 1] ** 2, 1e-4, 1.0))
    w = coslat / max(float(coslat.mean()), 1e-12)
    return torch.as_tensor(w, dtype=dtype, device=device)[None, None, None]


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0, weight: torch.Tensor | None = None) -> float:
    sq = (pred - target) ** 2
    if weight is not None:
        w = _prep_weight(weight, target, ndim=pred.ndim).expand_as(sq)
        mse = (sq * w).sum() / w.sum().clamp_min(1e-8)
    else:
        mse = sq.mean()
    mse = mse.clamp_min(1e-12)
    return float(10.0 * torch.log10(torch.tensor(max_val * max_val, device=pred.device) / mse))


def _gaussian_window(ch: int, size: int = 7, sigma: float = 1.5, device=None, dtype=torch.float32):
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.view(1, 1, size, size).repeat(ch, 1, 1, 1)


def ssim(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0, weight: torch.Tensor | None = None) -> float:
    """SSIM computed per frame on [B,T,C,H,W] or [C,H,W] tensors (optional weighted mean)."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0).unsqueeze(0)
        target = target.unsqueeze(0).unsqueeze(0)
    elif pred.ndim == 4:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    b, t, c, h, w = pred.shape
    x = pred.reshape(b * t, c, h, w)
    y = target.reshape(b * t, c, h, w)
    win = _gaussian_window(c, 7, 1.5, device=x.device, dtype=x.dtype)
    mu_x = F.conv2d(x, win, padding=3, groups=c)
    mu_y = F.conv2d(y, win, padding=3, groups=c)
    mx2 = mu_x * mu_x
    my2 = mu_y * mu_y
    mxy = mu_x * mu_y
    sx2 = F.conv2d(x * x, win, padding=3, groups=c) - mx2
    sy2 = F.conv2d(y * y, win, padding=3, groups=c) - my2
    sxy = F.conv2d(x * y, win, padding=3, groups=c) - mxy
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    num = (2 * mxy + c1) * (2 * sxy + c2)
    den = (mx2 + my2 + c1) * (sx2 + sy2 + c2)
    smap = (num / den.clamp_min(1e-12)).mean(dim=1, keepdim=True)  # [BT,1,H,W]
    if weight is not None:
        w_map = _prep_weight(weight, pred[:, :, :1], ndim=5).expand(b, t, 1, h, w).reshape(b * t, 1, h, w)
        if w_map.shape[-2:] != smap.shape[-2:]:
            w_map = F.interpolate(w_map, size=smap.shape[-2:], mode="bilinear", align_corners=False)
        return float((smap * w_map).sum() / w_map.sum().clamp_min(1e-8))
    return float(smap.mean())


def edge_sharpness(x: torch.Tensor) -> float:
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim == 5:
        x = x.reshape(-1, x.shape[2], x.shape[-2], x.shape[-1])
    elif x.ndim == 4:
        pass
    if x.shape[1] > 1:
        x = x.mean(dim=1, keepdim=True)
    gx = torch.zeros_like(x)
    gy = torch.zeros_like(x)
    if x.shape[-1] > 1:
        gx[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
    if x.shape[-2] > 1:
        gy[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
    return float(torch.sqrt(gx * gx + gy * gy + 1e-12).mean())


def mask_f1(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """F1 score for foreground mask probabilities."""
    if prob.ndim == 5:
        prob = prob[:, :, 0]
    p = (prob >= threshold).float()
    t = (target >= 0.5).float()
    tp = (p * t).sum()
    fp = (p * (1 - t)).sum()
    fn = ((1 - p) * t).sum()
    return float((2 * tp / (2 * tp + fp + fn + 1e-8)).clamp(0, 1))


def mask_boundary_f1(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Boundary F1 (1-pixel dilated boundary tolerance) for mask predictions."""
    if prob.ndim == 5:
        prob = prob[:, :, 0]
    p = (prob >= threshold).float()
    t = (target >= 0.5).float()
    def _bd(m: torch.Tensor) -> torch.Tensor:
        x = m.reshape(-1, 1, m.shape[-2], m.shape[-1])
        er = -F.max_pool2d(-x, 3, 1, 1)
        di = F.max_pool2d(x, 3, 1, 1)
        return (di - er).reshape_as(m)
    bp = _bd(p)
    bt = _bd(t)
    bp_d = F.max_pool2d(bp.reshape(-1, 1, bp.shape[-2], bp.shape[-1]), 3, 1, 1).reshape_as(bp)
    bt_d = F.max_pool2d(bt.reshape(-1, 1, bt.shape[-2], bt.shape[-1]), 3, 1, 1).reshape_as(bt)
    tp = (bp * bt_d).sum()
    fp = (bp * (1 - bt_d)).sum()
    fn = (bt * (1 - bp_d)).sum()
    return float((2 * tp / (2 * tp + fp + fn + 1e-8)).clamp(0, 1))


def seam_error(pred: torch.Tensor, target: torch.Tensor, seam_weight: torch.Tensor) -> float:
    w = seam_weight.to(device=pred.device, dtype=pred.dtype)
    while w.ndim < pred.ndim:
        w = w.unsqueeze(0)
    diff = torch.abs(pred - target)
    if w.shape[-2:] == pred.shape[-2:]:
        w = w.expand_as(diff)
    return float((diff * w).sum() / w.sum().clamp_min(1e-8))


def mask_boundary_error(pred: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, width: int = 3) -> float:
    """Restoration error on a band around the true mosaic boundary."""
    m = target_mask
    if m.ndim == 5:
        m = m[:, :, 0]
    x = (m >= 0.5).float().reshape(-1, 1, m.shape[-2], m.shape[-1])
    mex = F.max_pool2d(x, width, 1, width // 2)
    mer = -F.max_pool2d(-x, width, 1, width // 2)
    band = (mex - mer).reshape_as(m).to(pred.device, pred.dtype)
    diff = (pred - target).abs().mean(dim=2, keepdim=True)
    return float((diff * band).sum() / band.sum().clamp_min(1e-8))


def temporal_flicker(pred: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor | None = None) -> float:
    """Temporal inconsistency of the restoration residual: |Δpred - Δtarget|."""
    if pred.ndim == 5:
        pred = pred.reshape(-1, pred.shape[2], pred.shape[-2], pred.shape[-1])
        target = target.reshape(-1, target.shape[2], target.shape[-2], target.shape[-1])
    if pred.shape[0] < 2:
        return 0.0
    dp = pred[1:] - pred[:-1]
    dt = target[1:] - target[:-1]
    d = (dp - dt).abs().mean(dim=1, keepdim=True)
    if target_mask is not None:
        m = target_mask
        if m.ndim == 5:
            m = m[:, :, 0].reshape(-1, m.shape[-2], m.shape[-1])
        if m.shape[0] >= 2:
            mm = torch.maximum(m[1:], m[:-1]).unsqueeze(1).to(d.dtype)
            return float((d * mm).sum() / mm.sum().clamp_min(1e-8))
    return float(d.mean())


def spherical_region_counts(
    prob: torch.Tensor,
    threshold: float,
    adapter: Any,
    dirs: np.ndarray | None,
    min_pixels: int = 4,
) -> list[int]:
    """Count mosaic regions per frame/batch item using the shared spherical extractor."""
    if adapter is None or dirs is None:
        return []
    from .pipeline import extract_regions_spherical

    p = prob
    if p.ndim == 5:
        p = p[:, :, 0]
    if p.ndim == 4:
        p = p.reshape(-1, p.shape[-2], p.shape[-1])
    elif p.ndim == 2:
        p = p.unsqueeze(0)
    arr = p.detach().float().cpu().numpy()
    counts: list[int] = []
    for item in arr:
        mask = (item >= threshold).astype(np.float32)
        if float(mask.sum()) <= 0:
            counts.append(0)
            continue
        regs = extract_regions_spherical(
            mask, dirs, adapter, min_pixels=max(1, int(min_pixels)), margin_deg=0.0, max_regions=100
        )
        counts.append(len(regs))
    return counts


def evaluate_restoration(
    pred_restored: torch.Tensor,
    target: torch.Tensor,
    mask_prob: torch.Tensor,
    target_mask: torch.Tensor,
    seam_weight: torch.Tensor,
    *,
    adapter: Any = None,
    dirs: np.ndarray | None = None,
    mask_threshold: float = 0.5,
    min_region_pixels: int = 4,
) -> dict[str, float]:
    h, w = pred_restored.shape[-2], pred_restored.shape[-1]
    area_w = area_weight_from_dirs(dirs, h, w, device=pred_restored.device, dtype=pred_restored.dtype)
    tgt_counts = spherical_region_counts(target_mask, 0.5, adapter, dirs, min_region_pixels)
    pred_counts = spherical_region_counts(mask_prob, mask_threshold, adapter, dirs, min_region_pixels)
    n = max(1, min(len(tgt_counts), len(pred_counts)))
    if tgt_counts and pred_counts:
        mean_t = sum(tgt_counts[:n]) / n
        mean_p = sum(pred_counts[:n]) / n
        reg_err = sum(abs(a - b) for a, b in zip(tgt_counts[:n], pred_counts[:n])) / n
    else:
        mean_t = mean_p = reg_err = 0.0
    return {
        "psnr": psnr(pred_restored, target),
        "psnr_area": psnr(pred_restored, target, weight=area_w),
        "ssim": ssim(pred_restored, target),
        "ssim_area": ssim(pred_restored, target, weight=area_w),
        "edge_sharpness": edge_sharpness(pred_restored),
        "mask_f1": mask_f1(mask_prob, target_mask, threshold=mask_threshold),
        "mask_boundary_f1": mask_boundary_f1(mask_prob, target_mask, threshold=mask_threshold),
        "regions_target": float(mean_t),
        "regions_pred": float(mean_p),
        "region_count_err": float(reg_err),
        "seam_error": seam_error(pred_restored, target, seam_weight),
        "mask_boundary_error": mask_boundary_error(pred_restored, target, target_mask),
        "temporal_flicker": temporal_flicker(pred_restored, target, target_mask),
    }


def format_metrics(metrics: dict[str, Any]) -> str:
    return " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
