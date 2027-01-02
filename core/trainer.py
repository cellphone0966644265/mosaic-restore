"""Automatic training loop for the unified spherical mosaic chunk model.

Features:
  * Spherical synthetic mosaic corruption per chunk (random multi-region, near/far)
  * Unified forward: mask logits + restored frames
  * Charbonnier + Edge + Perceptual/HF + Temporal + Mask/BCE/Dice losses
  * Seam-weighted loss on the sphere
  * Precision selection with safe fallback (bf16 -> fp32), OOM chunk halving
  * Full checkpoint state (model/config/optimizer/scaler/epoch/step/metrics/history)
  * Resume from checkpoint, validation metrics, best/last checkpoints
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import numpy as np
import yaml

from adapters import get_adapter
from .dataset import SphericalChunkDataset, load_and_validate_dataset
from .env import empty_cache, is_oom, select_device
from .losses import TotalLoss
from .metrics import evaluate_restoration, format_metrics
from .model import ModelConfig, UnifiedChunkModel
from .pipeline import (
    _resolve_precision,
    _normalize_patch_size,
    _heuristic_eye_mask,
    _select_threshold_for_eye_scores,
    extract_regions_spherical,
)
from .spherical import seam_weight_map
from .synthetic import GeneratorConfig, SphericalSyntheticMosaicGenerator

DEFAULT_TRAIN_CONFIG: dict[str, Any] = {
    "adapter": "180-sbs-eqr",
    "seed": 42,
    "data": {
        "root": "artifacts/smoke/dataset",
        "chunk_size": 4,
        "batch_size": 1,
        "validate": True,
        "val_chunks": 1,
        # Cap training width (0/null disables): 4K/8K VR frames are downscaled
        # for training so host RAM and 8 GB VRAM do not OOM.
        "max_width": 768,
    },
    "model": {
        "mode": "fast_restorer",
        "base_channels": None,
        "temporal": True,
        "max_freq": 32,
        "mask_channels": 2,
        "patch_channels": None,
    },
    "generator": {
        "min_regions": 1,
        "max_regions": 3,
        "zero_prob": 0.10,
        "margin_deg": 1.5,
        "feather_deg": 1.0,
        "block_deg_range": [1.2, 8.0],
        "near_far_near_prob": 0.5,
        "near_far_pair_prob": 0.5,
        "motion_deg_per_frame": [0.15, 1.2],
        "region_radius_near_deg": [9.0, 20.0],
        "region_radius_far_deg": [3.5, 8.0],
    },
    "loss": {
        "charbonnier": 1.0,
        "edge": 0.25,
        "perceptual": 0.15,
        "temporal": 0.15,
        "mask": 0.5,
    },
    "train": {
        "epochs": 1,
        "steps_per_epoch": 0,  # 0 / None / "all" = traverse every training chunk each epoch
        "lr": 2e-4,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "precision": "fp32",
        "device": "auto",
        "checkpoint_dir": "artifacts/smoke/checkpoints",
        "checkpoint_every": 1,
        "val_every": 1,
        "tile_size": 64,
        "mask_threshold": 0.5,
        "mask_threshold_fixed": False,
        "resume": None,
        "max_steps": None,
        "log_file": "artifacts/logs/train.log",
        "seed": None,
        "export_masks": False,
        "export_masks_dir": None,
        "export_masks_stride": 10,
    },
}


def _prepare_log_file(path_value: Any) -> str | None:
    """Return a writable training log path, falling back to the user dir.

    Installed apps live in a root-owned directory (e.g. /opt/mosaic-restore),
    while configs may use relative paths such as ``artifacts/logs/train.log``.
    When that location is not writable (e.g. GUI launched from the read-only
    install dir), fall back to ``~/MosaicRestore/logs/train.log`` instead of
    aborting training after frames were already extracted.
    """
    if not path_value:
        return None
    candidate = Path(str(path_value)).expanduser()
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        with open(candidate, "a", encoding="utf-8"):
            pass
        return str(candidate)
    except OSError:
        pass
    fallback = Path.home() / "MosaicRestore" / "logs" / "train.log"
    try:
        fallback.parent.mkdir(parents=True, exist_ok=True)
        with open(fallback, "a", encoding="utf-8"):
            pass
        return str(fallback)
    except OSError:
        return None


def deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_train_config(path: str | Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"config not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = deep_merge(DEFAULT_TRAIN_CONFIG, raw)
    if overrides:
        cfg = _apply_dotted_overrides(cfg, overrides)
    return cfg


def _apply_dotted_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        parts = key.split(".")
        cur = out
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = value
    return out


def resolve_steps_per_epoch(value: Any, num_train_chunks: int) -> int:
    """Resolve train.steps_per_epoch; 0/blank/None/'all' means all chunks."""
    n = max(1, int(num_train_chunks))
    if value is None:
        return n
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"", "0", "all", "auto", "full"}:
            return n
        parsed = int(raw)
    else:
        parsed = int(value)
    if parsed <= 0:
        return n
    return parsed


def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generator_from_cfg(cfg: dict[str, Any], adapter: Any, seed: int) -> SphericalSyntheticMosaicGenerator:
    raw = dict(cfg.get("generator") or {})
    if "block_deg_range" in raw:
        raw["block_deg_range"] = tuple(raw["block_deg_range"])
    if "motion_deg_per_frame" in raw:
        raw["motion_deg_per_frame"] = tuple(raw["motion_deg_per_frame"])
    if "region_radius_near_deg" in raw:
        raw["region_radius_near_deg"] = tuple(raw["region_radius_near_deg"])
    if "region_radius_far_deg" in raw:
        raw["region_radius_far_deg"] = tuple(raw["region_radius_far_deg"])
    known = {f for f in GeneratorConfig.__dataclass_fields__}
    gen_cfg = GeneratorConfig(**{k: v for k, v in raw.items() if k in known})
    return SphericalSyntheticMosaicGenerator(adapter, gen_cfg, seed=seed)


def synthesize_chunk_batch(
    frames_batch: np.ndarray,
    adapter: Any,
    generator: SphericalSyntheticMosaicGenerator,
) -> dict[str, Any]:
    """Corrupt a batch of clean SBS chunks with spherical synthetic mosaics.

    frames_batch: [B,T,H,W,3] float32 in [0,1].  Returns corrupted/target/mask
    arrays with the same SBS geometry.
    """
    b, t, h, w, _ = frames_batch.shape
    corrupted_batch = []
    mask_batch = []
    alpha_batch = []
    meta_tracks = []
    for bi in range(b):
        eyes = adapter.split_eyes(frames_batch[bi])  # each [T,h,eye_w,3]
        corr_eyes = []
        mask_eyes = []
        alpha_eyes = []
        for eye in eyes:
            out = generator.generate(eye)
            corr_eyes.append(out["corrupted"])
            mask_eyes.append(out["mask"])
            alpha_eyes.append(out["alpha"])
            meta_tracks.append(out["tracks"])
        corr = adapter.combine_eyes(corr_eyes)
        mask = np.concatenate(mask_eyes, axis=-1) if len(mask_eyes) > 1 else mask_eyes[0]
        alpha = np.concatenate(alpha_eyes, axis=-1) if len(alpha_eyes) > 1 else alpha_eyes[0]
        corrupted_batch.append(corr)
        mask_batch.append(mask)
        alpha_batch.append(alpha)
    return {
        "corrupted": np.stack(corrupted_batch, axis=0).astype(np.float32),
        "target": np.asarray(frames_batch, dtype=np.float32),
        "mask": np.stack(mask_batch, axis=0).astype(np.float32),
        "alpha": np.stack(alpha_batch, axis=0).astype(np.float32),
        "tracks": meta_tracks,
    }


def seam_weight_for_frame(adapter: Any, height: int, width: int) -> np.ndarray:
    """Spherical seam weight map for combined SBS frame, mean-normalised."""
    eye_w = width // adapter.eye_count
    dirs = adapter.directions(height, eye_w)
    sw = seam_weight_map(dirs, adapter)
    sw = sw / max(float(sw.mean()), 1e-8)
    return np.concatenate([sw] * adapter.eye_count, axis=1).astype(np.float32)


def save_checkpoint(
    path: str | Path,
    *,
    model: UnifiedChunkModel,
    optimizer: Any,
    scaler: Any,
    epoch: int,
    step: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    history: list[dict[str, Any]],
    adapter_name: str,
) -> None:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "adapter": adapter_name,
        "model_config": model.config.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "step": int(step),
        "metrics": metrics,
        "config": config,
        "history": history,
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def _checkpoint_state_dict(ckpt: dict[str, Any]) -> dict[str, Any]:
    if isinstance(ckpt, dict):
        if isinstance(ckpt.get("model"), dict):
            return ckpt["model"]
        if isinstance(ckpt.get("state_dict"), dict):
            return ckpt["state_dict"]
    raise ValueError("unrecognized checkpoint format (missing 'model' state_dict)")


def _checkpoint_mismatch_message(path: str | Path, model: UnifiedChunkModel, ckpt: dict[str, Any]) -> str | None:
    """Return a compact, actionable architecture-mismatch message, or None."""
    state = _checkpoint_state_dict(ckpt)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = sorted(
        k for k in (set(expected) & set(state))
        if tuple(expected[k].shape) != tuple(state[k].shape)
    )
    if not (missing or unexpected or mismatched):
        return None
    ckpt_cfg = ckpt.get("model_config") if isinstance(ckpt, dict) else None
    if isinstance(ckpt_cfg, dict):
        ck_desc = (
            f"mode={ckpt_cfg.get('mode')} base={ckpt_cfg.get('base_channels')} "
            f"patch={ckpt_cfg.get('patch_channels')}"
        )
    else:
        ck_desc = "unknown"
    sel_cfg = model.config.to_dict()
    sel_desc = (
        f"mode={sel_cfg.get('mode')} base={sel_cfg.get('base_channels')} "
        f"patch={sel_cfg.get('patch_channels')}"
    )
    samples: list[str] = []
    for label, keys in (("missing", missing), ("unexpected", unexpected), ("shape", mismatched)):
        if keys:
            samples.append(f"{label}={','.join(keys[:3])}")
    return (
        f"checkpoint architecture mismatch for {Path(path).name}: "
        f"checkpoint [{ck_desc}] vs selected model [{sel_desc}]; "
        f"{len(missing)} missing / {len(unexpected)} unexpected / {len(mismatched)} shape-mismatched keys"
        + (f" ({'; '.join(samples)})" if samples else "")
    )


def load_checkpoint(path: str | Path, model: UnifiedChunkModel, optimizer: Any = None, scaler: Any = None, map_location: str = "cpu") -> dict[str, Any]:
    import torch

    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    mismatch = _checkpoint_mismatch_message(path, model, ckpt)
    if mismatch:
        # Fail before touching model/optimizer weights, and without dumping a
        # huge state_dict diff into the GUI log.
        raise ValueError(
            f"{mismatch}. Use a checkpoint that matches the selected model mode "
            "or start a fresh run."
        )
    state = _checkpoint_state_dict(ckpt)
    model.load_state_dict(state, strict=True)
    if optimizer is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def _archive_resume_files(ckpt_dir: Path, names: tuple[str, ...]) -> Path | None:
    """Move an incompatible run's checkpoints into ``backup_<timestamp>/``.

    Normal training keeps only best.pt / last.pt / history.json in the active
    checkpoint directory.  Only when auto-resume detects an incompatible model
    mode do we archive those files (never delete them) before starting fresh.
    """
    existing = [n for n in names if (ckpt_dir / n).is_file()]
    if not existing:
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = ckpt_dir / f"backup_{stamp}"
    suffix = 1
    while backup.exists():
        backup = ckpt_dir / f"backup_{stamp}_{suffix}"
        suffix += 1
    backup.mkdir(parents=True, exist_ok=True)
    for name in existing:
        src = ckpt_dir / name
        try:
            src.replace(backup / name)
        except OSError:
            shutil.move(str(src), str(backup / name))
    return backup


@dataclass
class TrainResult:
    checkpoint_dir: str
    last_checkpoint: str
    best_checkpoint: str | None
    epochs: int
    steps: int
    global_step: int
    history: list[dict[str, Any]]
    best_metrics: dict[str, Any]
    log_file: str | None
    device: str
    precision: str
    parameters: int
    oom_reductions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class Trainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        device: str | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.adapter = get_adapter(str(cfg.get("adapter", "180-sbs-eqr")))
        self.progress_cb = progress_cb
        tcfg = cfg.get("train", {})
        self.device = select_device(device or tcfg.get("device", "auto"))
        # ROCm/MIOpen stability knobs (gfx1103): avoid exhaustive/unstable finds.
        if self.device == "cuda":
            os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
            os.environ.setdefault("MIOPEN_FIND_MODE", "2")
            os.environ.setdefault("MIOPEN_CONV_PRECISE_ROCM_TUNING", "0")
            try:
                import torch as _torch
                if hasattr(_torch.backends, "cudnn"):
                    _torch.backends.cudnn.benchmark = False
            except Exception:
                pass
        seed = int(tcfg.get("seed") or cfg.get("seed", 42))
        self.seed = seed
        set_seed(seed)
        self.precision, self.use_amp = _resolve_precision(str(tcfg.get("precision", "auto")), self.device)
        self.use_fp16_scaler = self.precision == "fp16" and self.device == "cuda"
        self.scaler = None
        if self.use_fp16_scaler:
            import torch

            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        dcfg = cfg.get("data", {})
        max_width_raw = dcfg.get("max_width", None)
        max_width = int(max_width_raw) if max_width_raw else None
        # Không downscale toàn frame (mất mosaic). VRAM được bảo vệ bằng crop patch spherical.
        is_gfx1103 = False
        try:
            import torch
            if torch.cuda.is_available():
                name = (torch.cuda.get_device_name(0) or "").lower()
                arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).lower()
                is_gfx1103 = ("gfx1103" in name) or ("gfx1103" in arch)
        except Exception:
            is_gfx1103 = False
        self._is_gfx1103 = is_gfx1103
        chunk_size_cfg = int(dcfg.get("chunk_size", 4))
        # Keep model chunk_size (temporal context) intact; limit RAM lookahead instead.
        ram_lookahead = int(dcfg.get("lookahead_chunks", 2) or 2)
        if is_gfx1103:
            ram_lookahead = min(ram_lookahead, 2)
        self.dataset = SphericalChunkDataset(
            dcfg["root"],
            self.adapter,
            chunk_size=chunk_size_cfg,
            validate=bool(dcfg.get("validate", True)),
            seed=seed,
            max_width=max_width,
            lookahead_chunks=ram_lookahead,
        )
        self.train_height = int(self.dataset.train_height)
        self.train_width = int(self.dataset.train_width)
        # Guard: very small training shapes can trigger MIOpen "no suitable
        # algorithm" on gfx1103 ROCm. Warn so the user can raise max_width.
        if self.device == "cuda" and (self.train_width < 128 or self.train_height < 64):
            self._log(
                f"WARNING: training resolution {self.train_width}x{self.train_height} is very small for GPU/MIOpen; "
                f"if you hit 'No suitable algorithm', increase data.max_width or use CPU for tiny tests."
            )
        self.chunk_size = int(self.dataset.chunk_size)
        self.batch_size = max(1, int(dcfg.get("batch_size", 1)))
        val_chunks = max(1, int(dcfg.get("val_chunks", 1)))
        n_chunks = len(self.dataset)
        if n_chunks > 1:
            val_chunks = min(val_chunks, n_chunks - 1)
            self.val_indices = list(range(n_chunks - val_chunks, n_chunks))
            self.train_indices = list(range(0, n_chunks - val_chunks))
        else:
            self.val_indices = [0]
            self.train_indices = [0]

        self.generator = _generator_from_cfg(cfg, self.adapter, seed + 1)
        self.val_generator = _generator_from_cfg(cfg, self.adapter, seed + 999)
        self.val_mask_generator = _generator_from_cfg(cfg, self.adapter, seed + 1001)

        model_cfg = ModelConfig.from_dict(cfg.get("model", {}))
        self.model = UnifiedChunkModel(model_cfg).to(self.device)
        self.optimizer = torch_optimizer(self.model, tcfg)
        loss_cfg = dict(cfg.get("loss", {}))
        self.mask_only = bool(cfg.get("train", {}).get("mask_only", False))
        self.source_type = str(cfg.get("data", {}).get("source_type", "clean")).lower()
        if self.source_type == "censored":
            # Censored sources have no clean target: restoration is never trained
            # from them, regardless of what the config/CLI requested.
            self.mask_only = True
        if self.mask_only:
            # Keep only mask-related losses (censored/mask-only).  Every
            # restoration/identity term is locked to zero at the source.
            for k in ("charbonnier", "edge", "perceptual", "temporal", "recon", "l1", "ssim", "identity", "roi_outside_weight"):
                loss_cfg[k] = 0.0
            loss_cfg["mask"] = max(float(loss_cfg.get("mask", 1.0) or 1.0), 1.0)
        self.loss_fn = TotalLoss(loss_cfg)
        self.seam_weights: dict[int, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.global_step = 0
        self.start_epoch = 0
        self.best_psnr = -math.inf
        self.best_metrics: dict[str, Any] = {}
        self.oom_reductions: list[str] = []
        self.log_file = _prepare_log_file(tcfg.get("log_file"))

        resume = tcfg.get("resume")
        if resume:
            resume_is_auto = str(resume).strip().lower() == "auto"
            resume_path = Path(resume)
            if resume_is_auto:
                resume_path = Path(tcfg.get("checkpoint_dir", "checkpoints")) / "last.pt"
            if resume_path.is_file():
                ckpt: dict[str, Any] | None = None
                try:
                    ckpt = load_checkpoint(
                        resume_path, self.model, self.optimizer, self.scaler, map_location=self.device
                    )
                except Exception as exc:
                    if not resume_is_auto:
                        raise
                    backup_dir = _archive_resume_files(
                        resume_path.parent, ("last.pt", "best.pt", "history.json")
                    )
                    note = f"; moved old checkpoints to {backup_dir}" if backup_dir else ""
                    self._log(
                        f"resume skipped (auto): {exc}{note} — starting fresh with "
                        f"mode={self.model.config.mode}"
                    )
                    # load_checkpoint fails preflight before mutating weights for
                    # architecture mismatches; rebuild anyway in case an
                    # optimizer/scaler payload failed mid-load.
                    self.model = UnifiedChunkModel(model_cfg).to(self.device)
                    self.optimizer = torch_optimizer(self.model, tcfg)
                if ckpt is not None:
                    self.model.to(self.device)
                    self.global_step = int(ckpt.get("step", 0))
                    self.start_epoch = int(ckpt.get("epoch", -1)) + 1
                    self.history = list(ckpt.get("history", []))
                    self.best_metrics = dict(ckpt.get("metrics", {}))
                    self.best_psnr = float(self.best_metrics.get("psnr", -math.inf))
                    self._log(f"resumed from {resume_path} at epoch={ckpt.get('epoch')} step={self.global_step}")

    # ------------------------------------------------------------------ utils
    def _log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        log_file = getattr(self, "log_file", None)
        if log_file:
            try:
                with open(log_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                # Never let a log-file permission issue abort a training run.
                self.log_file = None
        if self.progress_cb:
            self.progress_cb({"stage": "log", "line": message})

    def _seam_tensor(self, height: int, width: int):
        import torch

        key = (height, width)
        if key not in self.seam_weights:
            sw_np = seam_weight_for_frame(self.adapter, height, width)
            self.seam_weights[key] = torch.as_tensor(sw_np, dtype=torch.float32, device=self.device).view(1, 1, 1, height, width)
        return self.seam_weights[key]

    def _collate_batch(self, indices: list[int]) -> np.ndarray:
        items = [self.dataset.sample(i)["frames"] for i in indices]
        self._last_batch_indices = list(indices)
        batch = np.stack(items, axis=0)
        if batch.dtype != np.float32:
            batch = batch.astype(np.float32)
        return batch

    def _focus_crop(self, x, y, mask, sw, pad_ratio=0.35, min_pad=12):
        """Spherical tangent-patch crop per eye around mask union.

        Each eye is projected through its own local tangent frame (never a
        flat 2-D SBS crop).  All batch items / eyes become the new batch
        dimension so the model still sees one temporal chunk [T] per patch.
        Returns x, y, mask, sw, roi_weight, patch_dirs, eye_ids.
        """
        import torch
        import torch.nn.functional as F
        from .spherical import normalize, tangent_patch_directions

        b, t, _, h, w = mask.shape
        eye_count = int(self.adapter.eye_count)
        if w % max(1, eye_count) != 0:
            eye_count = 1
        ew = w // eye_count
        patch_size = _normalize_patch_size(self.cfg.get("train", {}).get("tile_size", 64), 64)
        dirs_eye = self.adapter.directions(h, ew).astype(np.float64)

        x_out: list[torch.Tensor] = []
        y_out: list[torch.Tensor] = []
        m_out: list[torch.Tensor] = []
        sw_out: list[torch.Tensor] = []
        w_out: list[torch.Tensor] = []
        dirs_out: list[np.ndarray] = []
        eye_ids: list[int] = []

        for bi in range(b):
            for e in range(eye_count):
                sl = slice(e * ew, (e + 1) * ew)
                xb = x[bi, :, :, :, sl].contiguous()                 # [T,3,h,ew]
                yb = y[bi, :, :, :, sl].contiguous()                 # [T,3,h,ew]
                mb = mask[bi, :, :, :, sl].contiguous()              # [T,1,h,ew]
                swb = sw[0, :, :, :, sl] if sw.ndim == 5 else sw[:, :, :, sl]
                swb = swb.reshape(-1, 1, h, ew)
                if swb.shape[0] == 1 and t > 1:
                    swb = swb.expand(t, -1, -1, -1)
                union = (mb > 0.5).any(dim=0).any(dim=0).detach().cpu().numpy()
                ys, xs = np.where(union)
                if len(xs) == 0:
                    center = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    radius = math.radians(12.0)
                else:
                    pts = dirs_eye[ys, xs]
                    center = normalize(pts.mean(axis=0))
                    if not np.all(np.isfinite(center)) or float(np.linalg.norm(center)) < 1e-6:
                        center = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    ang = np.arccos(np.clip(pts @ center, -1.0, 1.0))
                    radius = float(np.percentile(ang, 95)) * (1.0 + pad_ratio)
                    radius = float(np.clip(radius, math.radians(4.0), math.radians(45.0)))
                dirs_patch = tangent_patch_directions(center, radius, radius, patch_size, 0.0)
                grid_np, _valid_patch = self.adapter.normalized_coords(dirs_patch)
                grid = torch.as_tensor(grid_np.astype(np.float32), device=x.device)  # [P,P,2]

                def _samp(tens: torch.Tensor) -> torch.Tensor:
                    g = grid.unsqueeze(0).expand(tens.shape[0], -1, -1, -1).contiguous()
                    return F.grid_sample(tens, g, mode="bilinear", padding_mode="border", align_corners=False)

                xt = _samp(xb)
                yt = _samp(yb)
                mt = _samp(mb)
                swt = _samp(swb)
                focus = (mt > 0.1).float()
                k = max(3, min(31, (patch_size // 20) * 2 + 1))
                kernel = torch.ones(1, 1, k, k, device=x.device, dtype=x.dtype)
                focus_ctx = torch.clamp(
                    F.conv2d(focus, kernel, padding=k // 2), 0.0, 1.0
                )  # [T,1,P,P]
                xt = xt * focus_ctx
                x_out.append(xt.unsqueeze(0))
                y_out.append(yt.unsqueeze(0))
                m_out.append(mt.unsqueeze(0))
                sw_out.append(swt.unsqueeze(0))
                w_out.append(focus_ctx.unsqueeze(0))
                dirs_out.append(dirs_patch)
                eye_ids.append(e)

        return (
            torch.cat(x_out, dim=0),
            torch.cat(y_out, dim=0),
            torch.cat(m_out, dim=0),
            torch.cat(sw_out, dim=0),
            torch.cat(w_out, dim=0),
            np.stack(dirs_out, axis=0),
            eye_ids,
        )

    def _count_regions_mask(self, mask_np: np.ndarray, dirs: np.ndarray | None, thr: float = 0.5) -> int:
        if dirs is None or mask_np.size == 0:
            return 0
        hard = (np.asarray(mask_np) >= thr).astype(np.float32)
        if float(hard.sum()) <= 0.0:
            return 0
        regs = extract_regions_spherical(
            hard, dirs, self.adapter,
            min_pixels=max(1, int(self.cfg.get("infer", {}).get("min_region_pixels", 16) or 16)),
            margin_deg=0.0, max_regions=100,
        )
        return len(regs)

    def _prep_batch(self, frames_clean: np.ndarray, generator: SphericalSyntheticMosaicGenerator):
        import torch

        if self.source_type == "censored" or self.mask_only:
            # Censored input: no clean target. The heuristic square-mosaic mask
            # is the mask target and every restoration loss is zeroed (locked in
            # __init__ as well, so restoring from this source is impossible).
            x_full = torch.from_numpy(
                np.ascontiguousarray(frames_clean.transpose(0, 1, 4, 2, 3))
            ).to(self.device)
            bsz, tlen, _, h, w = x_full.shape
            eye_count = int(self.adapter.eye_count)
            if w % max(1, eye_count) != 0:
                eye_count = 1
            ew = w // eye_count
            dirs_eye = self.adapter.directions(h, ew)
            valid_eye = self.adapter.in_domain(dirs_eye)
            train_cfg = self.cfg.get("train", {})
            default_thr = float(train_cfg.get("mask_threshold", 0.4))
            fixed_thr = bool(train_cfg.get("mask_threshold_fixed", False))
            min_regions = int(self.cfg.get("generator", {}).get("min_regions", 1) or 1)
            max_regions = int(self.cfg.get("generator", {}).get("max_regions", 10) or 10)
            min_pixels = int(self.cfg.get("infer", {}).get("min_region_pixels", 16) or 16)

            mask_batch = []
            all_counts: list[list[int]] = []
            total_mask_pixels = 0
            thresholds: list[float] = []
            for bi in range(bsz):
                # heuristic score per eye per frame (each eye is a hemisphere)
                eye_scores: list[np.ndarray] = []
                for e in range(eye_count):
                    sl = slice(e * ew, (e + 1) * ew)
                    frames_e = []
                    for ti in range(tlen):
                        frame = frames_clean[bi, ti, :, sl, :]
                        frames_e.append(_heuristic_eye_mask(frame, self.adapter))
                    eye_scores.append(np.stack(frames_e, axis=0).astype(np.float32))
                thr, thr_info = _select_threshold_for_eye_scores(
                    eye_scores, [valid_eye] * eye_count, self.adapter,
                    min_regions=min_regions, max_regions=max_regions,
                    default_thr=default_thr, fixed=fixed_thr, min_pixels=min_pixels,
                )
                thresholds.append(float(thr))
                per_eye_hard = []
                for e in range(eye_count):
                    hard = ((eye_scores[e] >= thr) & valid_eye[None, ...]).astype(np.uint8)
                    per_eye_hard.append(hard)
                # count per eye on the last frame (comparable target/model logs)
                frame_counts = []
                for e in range(eye_count):
                    hard_last = per_eye_hard[e][-1]
                    if hard_last.any():
                        regs = extract_regions_spherical(
                            hard_last, dirs_eye, self.adapter,
                            min_pixels=min_pixels, margin_deg=0.0, max_regions=100,
                        )
                        frame_counts.append(len(regs))
                    else:
                        frame_counts.append(0)
                all_counts.append(frame_counts)
                full_mask = np.concatenate(per_eye_hard, axis=-1)  # [T,h,w]
                total_mask_pixels += int(full_mask.sum())
                mask_batch.append(full_mask.astype(np.float32))
            mask_np = np.stack(mask_batch, axis=0)[:, :, None, :, :]  # [B,T,1,h,w]
            mask = torch.from_numpy(mask_np.astype(np.float32)).to(self.device)
            y = x_full.detach()
            self._last_target_eye_counts = all_counts
            self._last_mask_threshold = thresholds[0] if thresholds else default_thr
            if total_mask_pixels <= 0:
                self._log(
                    f"WARNING: censored heuristic found 0 mosaic pixels "
                    f"(target_regions_per_eye={all_counts}, thr={thresholds})"
                )
            else:
                self._log(
                    f"censored target mask: source={self.source_type} mask_only={self.mask_only} "
                    f"thr={thresholds} regions_per_eye={all_counts} "
                    f"mask_pixels={total_mask_pixels}"
                )
            sw = self._seam_tensor(h, w)
            x_c, y_c, mask_c, sw_c, roi_w, patch_dirs, eye_ids = self._focus_crop(
                x_full, y, mask, sw
            )
            return x_c, y_c, mask_c, sw_c, roi_w, patch_dirs, eye_ids, {
                "corrupted": frames_clean,
                "target": frames_clean,
                "mask": mask_np,
                "meta": {
                    "pseudo": True,
                    "mask_source": "heuristic",
                    "source_type": self.source_type,
                    "mask_only": True,
                    "target_regions_per_eye": all_counts,
                    "thresholds": thresholds,
                },
            }

        synth = synthesize_chunk_batch(frames_clean, self.adapter, generator)
        x = torch.from_numpy(np.ascontiguousarray(synth["corrupted"].transpose(0, 1, 4, 2, 3))).to(self.device)
        y = torch.from_numpy(np.ascontiguousarray(synth["target"].transpose(0, 1, 4, 2, 3))).to(self.device)
        mask = torch.from_numpy(synth["mask"]).unsqueeze(2).to(self.device)
        b, t, _, h, w = x.shape
        sw = self._seam_tensor(h, w)
        x_c, y_c, mask_c, sw_c, roi_w, patch_dirs, eye_ids = self._focus_crop(x, y, mask, sw)
        return x_c, y_c, mask_c, sw_c, roi_w, patch_dirs, eye_ids, synth

    def _autocast(self):
        import torch

        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16,
            enabled=self.use_amp and self.device == "cuda",
        )

    # ------------------------------------------------------------------ train
    def _record_mask_regions(self, model_prob, target_mask, patch_dirs, eye_ids) -> None:
        """Count target/model mosaic regions per original eye on tangent patches."""
        import torch

        try:
            with torch.no_grad():
                thr = float(self.cfg.get("train", {}).get("mask_threshold", 0.5))
                pm_np = model_prob.detach().float().cpu().numpy()
                tm_np = target_mask.detach().float().cpu().numpy()
                n_eyes = (max(eye_ids) + 1) if eye_ids else 1
                tgt: list[list[int]] = [[] for _ in range(n_eyes)]
                pred: list[list[int]] = [[] for _ in range(n_eyes)]
                for b in range(pm_np.shape[0]):
                    e = int(eye_ids[b]) if eye_ids and b < len(eye_ids) else 0
                    e = min(max(0, e), n_eyes - 1)
                    d = patch_dirs[b] if patch_dirs is not None and b < len(patch_dirs) else None
                    tgt[e].append(self._count_regions_mask(tm_np[b, -1], d, 0.5))
                    pred[e].append(self._count_regions_mask(pm_np[b, -1], d, thr))
                tgt_out = [int(round(float(np.mean(v)))) if v else 0 for v in tgt]
                pred_out = [int(round(float(np.mean(v)))) if v else 0 for v in pred]
                self._last_mask_regions = {
                    "target_per_eye": tgt_out,
                    "model_per_eye": pred_out,
                    "threshold": thr,
                    "unit": "regions/eye(last frame, tangent patch)",
                }
        except Exception:
            self._last_mask_regions = None

    def _train_microbatch(self, x, y, mask, sw, roi_w=None, patch_dirs=None, eye_ids=None) -> dict[str, float]:
        import torch

        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            out = self.model(x)
            losses = self.loss_fn(
                out["restored"], y, out["mask_logits"], mask,
                weight=sw, roi_weight=roi_w, residual=out.get("residual"),
            )
            total = losses["total"]
        self._record_mask_regions(
            torch.sigmoid(out["mask_logits"][:, :, 0:1].float()),
            mask, patch_dirs, eye_ids,
        )
        if self.scaler is not None:
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            clip = float(self.cfg.get("train", {}).get("grad_clip", 1.0))
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total.backward()
            clip = float(self.cfg.get("train", {}).get("grad_clip", 1.0))
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            self.optimizer.step()
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {k: float(v.detach().cpu()) for k, v in losses.items()}

    def _train_batch_oom_safe(self, frames_clean: np.ndarray) -> tuple[dict[str, float], int]:
        """Train one batch; on OOM halve the temporal chunk and accumulate gradients."""
        import torch

        x, y, mask, sw, roi_w, patch_dirs, eye_ids, _meta = self._prep_batch(frames_clean, self.generator)
        try:
            losses = self._train_microbatch(x, y, mask, sw, roi_w, patch_dirs, eye_ids)
            self._export_train_batch(x, mask, meta={"phase": "train", "chunk": int(frames_clean.shape[1])})
            return losses, int(frames_clean.shape[1])
        except Exception as exc:
            if not is_oom(exc):
                raise
            del x, y, mask, sw, roi_w
            empty_cache()
            self.optimizer.zero_grad(set_to_none=True)
            t = frames_clean.shape[1]
            if t <= 2:
                raise RuntimeError(
                    "Training OOM even at chunk=2. Reduce data.chunk_size, model.base_channels or image resolution."
                ) from exc
            mid = t // 2
            self.oom_reductions.append(f"train chunk {t}->{mid}+{t - mid}")
            self._log(f"OOM: reducing temporal chunk {t} -> {mid}+{t - mid}")
            parts = [frames_clean[:, :mid], frames_clean[:, mid:]]
            loss_acc: dict[str, float] = {}
            for part in parts:
                lx, ly, lm, lsw, lroi, _pd, _eid, _pm = self._prep_batch(part, self.generator)
                self._export_train_batch(lx, lm, meta={"phase": "train_oom_split", "chunk": int(part.shape[1])})
                try:
                    with self._autocast():
                        out = self.model(lx)
                        losses = self.loss_fn(
                            out["restored"], ly, out["mask_logits"], lm,
                            weight=lsw, roi_weight=lroi, residual=out.get("residual"),
                        )
                        total = losses["total"] / len(parts)
                    if self.scaler is not None:
                        self.scaler.scale(total).backward()
                    else:
                        total.backward()
                    ld = {k: float(v.detach().cpu()) / len(parts) for k, v in losses.items()}
                    for k, v in ld.items():
                        loss_acc[k] = loss_acc.get(k, 0.0) + v
                    del lx, ly, lm, lsw, lroi, out, losses
                except Exception as exc2:
                    if not is_oom(exc2):
                        raise
                    del lx, ly, lm, lsw, lroi
                    empty_cache()
                    raise RuntimeError(
                        "Training OOM even after halving chunk; reduce data.chunk_size/model.base_channels."
                    ) from exc2
            clip = float(self.cfg.get("train", {}).get("grad_clip", 1.0))
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.optimizer.step()
            return loss_acc, mid

    def validate(self) -> dict[str, float]:
        import torch

        self.model.eval()
        metrics_acc: dict[str, list[float]] = {}
        loss_acc: dict[str, list[float]] = {}
        with torch.no_grad():
            for idx in self.val_indices:
                frames = self._collate_batch([idx])
                # Deterministic mask each validation call: fresh seeded generator
                gen = _generator_from_cfg(self.cfg, self.adapter, int(self.cfg.get("seed", 42)) + 7000 + idx)
                x, y, mask, sw, roi_w, patch_dirs, eye_ids, _meta = self._prep_batch(frames, gen)
                with self._autocast():
                    out = self.model(x)
                    losses = self.loss_fn(
                        out["restored"], y, out["mask_logits"], mask,
                        weight=sw, roi_weight=roi_w, residual=out.get("residual"),
                    )
                for k, v in losses.items():
                    loss_acc.setdefault(k, []).append(float(v.detach().cpu()))
                pred_prob = out["masks"][:, :, 0:1].float().detach()
                # Evaluate per tangent patch with its own spherical direction grid.
                per_item: list[dict[str, float]] = []
                for bi in range(x.shape[0]):
                    d = patch_dirs[bi] if patch_dirs is not None and bi < len(patch_dirs) else None
                    per_item.append(evaluate_restoration(
                        out["restored"][bi:bi + 1].float().detach(),
                        y[bi:bi + 1].float().detach(),
                        pred_prob[bi:bi + 1],
                        mask[bi:bi + 1].float().detach(),
                        sw[bi:bi + 1].detach(),
                        adapter=self.adapter,
                        dirs=d,
                        mask_threshold=float(self.cfg.get("train", {}).get("mask_threshold", 0.5)),
                        min_region_pixels=max(1, int(self.cfg.get("infer", {}).get("min_region_pixels", 16) or 16)),
                    ))
                if per_item:
                    for k in per_item[0]:
                        metrics_acc.setdefault(k, []).append(float(np.mean([m[k] for m in per_item])))
        self.model.train()
        result = {k: float(np.mean(v)) for k, v in metrics_acc.items()}
        result.update({f"val_{k}": float(np.mean(v)) for k, v in loss_acc.items()})
        return result

    def _export_train_batch(self, x, mask, meta: dict[str, Any] | None = None) -> None:
        ex = getattr(self, "_mask_exporter", None)
        if ex is None or not ex.enabled:
            return
        # x: [B,T,3,H,W] float 0..1, mask: [B,T,1,H,W]
        try:
            b, t = x.shape[0], x.shape[1]
            for bi in range(b):
                for ti in range(t):
                    idx = int(getattr(self, "_export_frame_cursor", 0))
                    if not ex.should_export(idx):
                        self._export_frame_cursor = idx + 1
                        continue
                    fr = (x[bi, ti].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    m = (mask[bi, ti, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
                    rec_meta = {"source_type": self.source_type, "step": int(self.global_step), "b": int(bi), "t": int(ti)}
                    if isinstance(meta, dict):
                        rec_meta.update({k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in meta.items()})
                    ex.save(idx, fr, m, meta=rec_meta)
                    self._export_frame_cursor = idx + 1
        except Exception as exc:
            self._log(f"WARNING: mask export failed: {exc}")

    def fit(self, max_steps_override: int | None = None) -> TrainResult:
        import torch

        tcfg = self.cfg.get("train", {})
        epochs = int(tcfg.get("epochs", 1))
        steps_per_epoch = resolve_steps_per_epoch(
            tcfg.get("steps_per_epoch"), len(self.train_indices)
        )
        if self.start_epoch >= epochs:
            # Resume landed past configured epoch count; run one more epoch
            # instead of exiting immediately.
            new_epochs = self.start_epoch + 1
            self._log(
                f"resume: epoch {self.start_epoch} >= configured epochs={epochs}; "
                f"continuing to epoch {new_epochs} (set train.epochs higher to control this)"
            )
            epochs = new_epochs
        checkpoint_every = max(1, int(tcfg.get("checkpoint_every", 1)))
        val_every = max(1, int(tcfg.get("val_every", 1)))
        ckpt_dir = Path(tcfg.get("checkpoint_dir", "checkpoints"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        max_steps = tcfg.get("max_steps") if max_steps_override is None else max_steps_override
        max_steps = int(max_steps) if max_steps else None
        lr = float(tcfg.get("lr", 2e-4))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05
        )
        src = f"{self.dataset.meta.width}x{self.dataset.meta.height}"
        res = f"{self.train_width}x{self.train_height}"
        res_note = f" (source {src}, max_width={self.dataset.max_width})" if res != src else ""
        self._log(
            f"start training adapter={self.adapter.name} device={self.device} precision={self.precision} "
            f"params={self.model.parameter_count()} train_chunks={len(self.train_indices)} val_chunks={len(self.val_indices)} "
            f"train_res={res}{res_note}"
        )
        self._mask_exporter = None
        self._export_frame_cursor = 0
        if bool(tcfg.get("export_masks", False)):
            from .mask_export import MaskFrameExporter
            exdir = tcfg.get("export_masks_dir") or str(ckpt_dir / "mask_exports")
            self._mask_exporter = MaskFrameExporter(exdir, stride=int(tcfg.get("export_masks_stride", 10) or 10), enabled=True)
            self._log(f"export_masks enabled -> {exdir} (stride={self._mask_exporter.stride})")
        last_metrics = dict(self.best_metrics)
        last_checkpoint = ckpt_dir / "last.pt"
        best_checkpoint: Path | None = (ckpt_dir / "best.pt") if (ckpt_dir / "best.pt").is_file() else None
        epochs_done = 0
        start_time = time.time()

        try:
          for epoch in range(self.start_epoch, epochs):
            self.model.train()
            epoch_losses: list[dict[str, float]] = []
            for local_step in range(steps_per_epoch):
                if max_steps is not None and self.global_step >= max_steps:
                    break
                # deterministic cycling over train chunks; shuffle order per epoch
                pos = (epoch * steps_per_epoch + local_step) % max(1, len(self.train_indices))
                batch_indices = [self.train_indices[(pos + bi) % len(self.train_indices)] for bi in range(self.batch_size)]
                frames = self._collate_batch(batch_indices)
                step_t0 = time.perf_counter()
                losses, used_t = self._train_batch_oom_safe(frames)
                scheduler.step()
                self.global_step += 1
                epoch_losses.append(losses)
                step_time = time.perf_counter() - step_t0
                total_steps = (max_steps if max_steps is not None else epochs * steps_per_epoch)
                elapsed = time.time() - start_time
                done = max(1, self.global_step)
                steps_per_sec = done / max(elapsed, 1e-6)
                remaining = max(0, total_steps - self.global_step)
                eta = remaining / max(steps_per_sec, 1e-6)
                pct = 100.0 * self.global_step / max(1, total_steps)
                lr_now = self.optimizer.param_groups[0]["lr"]
                reg = getattr(self, '_last_mask_regions', None)
                reg_s = ''
                if reg:
                    reg_s = (
                        f" regions target={reg.get('target_per_eye')} model={reg.get('model_per_eye')} "
                        f"thr={reg.get('threshold')} unit={reg.get('unit')}"
                    )
                mode_s = f" mode={'censored' if (self.source_type == 'censored' or self.mask_only) else 'clean'}"
                msg = (
                    f"epoch {epoch + 1}/{epochs} step {self.global_step}/{total_steps} ({pct:5.1f}%) "
                    f"loss={losses['total']:.4f} charb={losses['charbonnier']:.4f} mask={losses['mask']:.4f} "
                    f"lr={lr_now:.2e} t={step_time * 1000:.0f}ms chunk={used_t} ETA {eta/60:.1f}m{mode_s}{reg_s}"
                )
                self._log(msg)
                if self.progress_cb:
                    self.progress_cb(
                        {
                            "stage": "train",
                            "epoch": epoch + 1,
                            "epochs": epochs,
                            "step": self.global_step,
                            "total_steps": total_steps,
                            "pct": pct,
                            "eta_sec": eta,
                            "loss": losses["total"],
                            "losses": losses,
                            "lr": lr_now,
                            "fps": steps_per_sec,
                            "eta": eta,
                            "elapsed": elapsed,
                            "line": msg,
                        }
                    )
                if self.global_step % checkpoint_every == 0:
                    save_checkpoint(
                        last_checkpoint,
                        model=self.model, optimizer=self.optimizer, scaler=self.scaler,
                        epoch=epoch, step=self.global_step, metrics=last_metrics,
                        config=self.cfg, history=self.history, adapter_name=self.adapter.name,
                    )
                if max_steps is not None and self.global_step >= max_steps:
                    break
            epochs_done = epoch - self.start_epoch + 1
            if not epoch_losses:
                continue
            avg_losses = {k: float(np.mean([d[k] for d in epoch_losses])) for k in epoch_losses[0]}
            entry: dict[str, Any] = {
                "epoch": epoch + 1, "global_step": self.global_step, "train": avg_losses,
            }
            if self.global_step % val_every == 0 or epoch == epochs - 1:
                val_metrics = self.validate()
                entry["val"] = val_metrics
                last_metrics = {**avg_losses, **val_metrics}
                self._log("val " + format_metrics({k: round(v, 4) for k, v in val_metrics.items()}))
                if val_metrics.get("psnr", -math.inf) > self.best_psnr:
                    self.best_psnr = float(val_metrics["psnr"])
                    self.best_metrics = dict(val_metrics)
                    best_checkpoint = ckpt_dir / "best.pt"
                    save_checkpoint(
                        best_checkpoint,
                        model=self.model, optimizer=self.optimizer, scaler=self.scaler,
                        epoch=epoch, step=self.global_step, metrics=self.best_metrics,
                        config=self.cfg, history=self.history, adapter_name=self.adapter.name,
                    )
                    self._log(f"saved best checkpoint psnr={self.best_psnr:.4f}")
                if self.progress_cb:
                    self.progress_cb(
                        {
                            "stage": "val", "epoch": epoch + 1, "epochs": epochs,
                            "step": self.global_step, "metrics": val_metrics,
                        }
                    )
            self.history.append(entry)
            save_checkpoint(
                last_checkpoint,
                model=self.model, optimizer=self.optimizer, scaler=self.scaler,
                epoch=epoch, step=self.global_step, metrics=last_metrics,
                config=self.cfg, history=self.history, adapter_name=self.adapter.name,
            )
            # persist history separately for easy inspection
            (ckpt_dir / "history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
            if self.progress_cb:
                self.progress_cb(
                    {
                        "stage": "epoch", "epoch": epoch + 1, "epochs": epochs,
                        "step": self.global_step, "line": f"epoch {epoch + 1} finished",
                    }
                )
        finally:
            try:
                if getattr(self, "_mask_exporter", None) is not None:
                    self._mask_exporter.close()
                    self._log(f"export_masks done: {self._mask_exporter.count} frames -> {self._mask_exporter.out_dir}")
            except Exception:
                pass
        result = TrainResult(
            checkpoint_dir=str(ckpt_dir),
            last_checkpoint=str(last_checkpoint),
            best_checkpoint=str(best_checkpoint) if best_checkpoint else None,
            epochs=epochs_done,
            steps=steps_per_epoch,
            global_step=self.global_step,
            history=self.history,
            best_metrics=self.best_metrics,
            log_file=self.log_file,
            device=self.device,
            precision=self.precision,
            parameters=self.model.parameter_count(),
            oom_reductions=self.oom_reductions,
        )
        return result


def torch_optimizer(model: Any, tcfg: dict[str, Any]):
    import torch

    return torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 2e-4)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )


def train_from_config(
    cfg_path: str | Path | None,
    overrides: dict[str, Any] | None = None,
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    cfg = load_train_config(cfg_path, overrides)
    trainer = Trainer(cfg, progress_cb=progress_cb)
    result = trainer.fit(max_steps_override=max_steps)
    return result.to_dict()
