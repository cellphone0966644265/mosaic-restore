"""Export frame/mask/overlay pairs for human verification.

Writes files immediately (streaming) and never keeps frame lists in RAM.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    if a.ndim != 3 or a.shape[-1] not in (3, 4):
        raise ValueError(f"expected RGB image, got {a.shape}")
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = np.clip(np.asarray(a, dtype=np.float32) * (255.0 if float(np.nanmax(a)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _to_mask_u8(mask: np.ndarray, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 3 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim == 3 and m.shape[0] in (1, 3, 4):
        # maybe CHW
        m = m[0]
    if m.ndim != 2:
        m = np.squeeze(m)
    if m.ndim != 2:
        raise ValueError(f"expected 2D mask, got {m.shape}")
    if m.dtype != np.uint8:
        m = np.clip(np.asarray(m, dtype=np.float32) * (255.0 if float(np.nanmax(m)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if shape_hw is not None and m.shape != tuple(shape_hw):
        # nearest resize via numpy indexing (avoid cv2 dependency in import path)
        h, w = shape_hw
        ys = (np.linspace(0, m.shape[0] - 1, h)).astype(np.int32)
        xs = (np.linspace(0, m.shape[1] - 1, w)).astype(np.int32)
        m = m[np.ix_(ys, xs)]
    return np.ascontiguousarray(m)


def _save_rgb(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use cv2 if available (project already depends on it); fallback to PIL.
    try:
        import cv2
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(path), bgr)
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed: {path}")
        return
    except Exception:
        from PIL import Image
        Image.fromarray(rgb_u8, mode="RGB").save(path)


def _overlay_rgb(frame_rgb: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    frame = _to_uint8_rgb(frame_rgb).astype(np.float32)
    mask = _to_mask_u8(mask_u8, frame.shape[:2]).astype(np.float32) / 255.0
    # red tint on mask + contour-ish edge emphasis
    tint = np.zeros_like(frame)
    tint[..., 0] = 255.0
    out = frame * (1.0 - alpha * mask[..., None]) + tint * (alpha * mask[..., None])
    # draw bright edge where mask changes
    try:
        import cv2
        m = (mask * 255).astype(np.uint8)
        edges = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        edge = edges.astype(np.float32) / 255.0
        out[..., 0] = np.clip(out[..., 0] + edge * 255.0, 0, 255)
        out[..., 1] = np.clip(out[..., 1] * (1.0 - edge * 0.8), 0, 255)
        out[..., 2] = np.clip(out[..., 2] * (1.0 - edge * 0.8), 0, 255)
    except Exception:
        pass
    return np.clip(out, 0, 255).astype(np.uint8)


class MaskFrameExporter:
    def __init__(self, out_dir: str | Path, stride: int = 1, prefix: str = "", enabled: bool = True):
        self.enabled = bool(enabled)
        self.out_dir = Path(out_dir)
        self.stride = max(1, int(stride))
        self.prefix = str(prefix or "")
        self.count = 0
        self._manifest_fp = None
        self._seen: set[int] = set()
        if self.enabled:
            (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
            (self.out_dir / "masks").mkdir(parents=True, exist_ok=True)
            (self.out_dir / "overlays").mkdir(parents=True, exist_ok=True)
            self._manifest_fp = open(self.out_dir / "manifest.jsonl", "a", encoding="utf-8")

    def should_export(self, index: int) -> bool:
        return self.enabled and (int(index) % self.stride == 0)

    def save(self, index: int, frame_rgb: np.ndarray, mask: np.ndarray, meta: dict[str, Any] | None = None) -> dict[str, str] | None:
        if not self.should_export(index):
            return None
        frame = _to_uint8_rgb(frame_rgb)
        m = _to_mask_u8(mask, frame.shape[:2])
        overlay = _overlay_rgb(frame, m)
        stem = f"{self.prefix}{int(index):06d}"
        fp = self.out_dir / "frames" / f"{stem}.png"
        mp = self.out_dir / "masks" / f"{stem}.png"
        op = self.out_dir / "overlays" / f"{stem}.png"
        _save_rgb(fp, frame)
        _save_rgb(mp, np.stack([m, m, m], axis=-1))
        _save_rgb(op, overlay)
        rec = {"index": int(index), "frame": str(fp), "mask": str(mp), "overlay": str(op)}
        if meta:
            rec.update(meta)
        idx = int(index)
        if self._manifest_fp is not None and idx not in self._seen:
            self._manifest_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._manifest_fp.flush()
            self.count += 1
        self._seen.add(idx)
        return rec

    def close(self) -> None:
        if self._manifest_fp is not None:
            try:
                self._manifest_fp.close()
            except Exception:
                pass
            self._manifest_fp = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
