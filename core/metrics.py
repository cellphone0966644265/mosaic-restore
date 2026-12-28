"""Validation metrics for restoration and spherical mask quality."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = torch.mean((pred - target) ** 2).clamp_min(1e-12)
    return float(10.0 * torch.log10(torch.tensor(max_val * max_val, device=pred.device) / mse))


def _gaussian_window(ch: int, size: int = 7, sigma: float = 1.5, device=None, dtype=torch.float32):
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.view(1, 1, size, size).repeat(ch, 1, 1, 1)


def ssim(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """SSIM computed per frame on [B,T,C,H,W] or [C,H,W] tensors."""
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
    return float((num / den.clamp_min(1e-12)).mean())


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
        prob = prob[:, :, 0] if prob.shape[2] > 1 else prob[:, :, 0]
    p = (prob >= threshold).float()
    t = (target >= 0.5).float()
    tp = (p * t).sum()
    fp = (p * (1 - t)).sum()
    fn = ((1 - p) * t).sum()
    return float((2 * tp / (2 * tp + fp + fn + 1e-8)).clamp(0, 1))


def seam_error(pred: torch.Tensor, target: torch.Tensor, seam_weight: torch.Tensor) -> float:
    w = seam_weight.to(device=pred.device, dtype=pred.dtype)
    while w.ndim < pred.ndim:
        w = w.unsqueeze(0)
    diff = torch.abs(pred - target)
    if w.shape[-2:] == pred.shape[-2:]:
        w = w.expand_as(diff)
    return float((diff * w).sum() / w.sum().clamp_min(1e-8))


def evaluate_restoration(
    pred_restored: torch.Tensor,
    target: torch.Tensor,
    mask_prob: torch.Tensor,
    target_mask: torch.Tensor,
    seam_weight: torch.Tensor,
) -> dict[str, float]:
    return {
        "psnr": psnr(pred_restored, target),
        "ssim": ssim(pred_restored, target),
        "edge_sharpness": edge_sharpness(pred_restored),
        "mask_f1": mask_f1(mask_prob, target_mask),
        "seam_error": seam_error(pred_restored, target, seam_weight),
    }


def format_metrics(metrics: dict[str, Any]) -> str:
    return " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
