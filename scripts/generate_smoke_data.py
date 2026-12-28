#!/opt/ai/venv/bin/python
"""Generate a mini uncensored 180° SBS Equirectangular synthetic dataset and test video.

All synthetic mosaic masks are produced on the sphere using the same generator
as training, with multiple random near/far regions and smooth chunk tracks.
The resulting files are small smoke artifacts (not real training data).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import default_adapter  # noqa: E402
from core.pipeline import save_preview_images  # noqa: E402
from core.spherical import angles_from_dirs, tangent_patch_directions  # noqa: E402
from core.synthetic import GeneratorConfig, SphericalSyntheticMosaicGenerator  # noqa: E402


def make_eye_texture(adapter, h: int, w: int, t: int, eye: int, rng: np.random.Generator) -> np.ndarray:
    """Procedural high-detail spherical pattern (varies smoothly with t)."""
    dirs = adapter.directions(h, w).astype(np.float64)
    lon, lat = angles_from_dirs(dirs)
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]
    phase = 0.25 * t + 0.7 * eye
    # spherical harmonics-like detail + grid lines + sharp rings
    r = np.sqrt(x * x + y * y + (z - 0.3) ** 2)
    base_r = 0.45 + 0.25 * np.sin(6.0 * lon + 4.0 * lat + phase)
    base_g = 0.50 + 0.25 * np.sin(9.0 * lat - 5.0 * lon + 0.6 * phase)
    base_b = 0.55 + 0.25 * np.cos(7.0 * lon * lat * 4.0 + phase)
    rings = 0.12 * np.sin(40.0 * r + phase * 2.0)
    checker = 0.10 * np.sign(np.sin(18.0 * lon + phase) * np.sin(18.0 * lat))
    fine = 0.05 * np.sin(120.0 * lon + 90.0 * lat + phase)
    noise = np.nan_to_num(rng.normal(0.0, 0.015, size=(h, w, 1)))
    rgb = np.stack([base_r + rings + checker + fine, base_g - rings + checker + fine, base_b + 0.5 * rings - checker + fine], axis=-1)
    rgb = rgb + noise
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def make_frames(adapter, h_eye: int, w_eye: int, frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for t in range(frames):
        eyes = [make_eye_texture(adapter, h_eye, w_eye, t, eye, rng) for eye in range(adapter.eye_count)]
        out.append(adapter.combine_eyes(eyes))
    return np.stack(out, axis=0)  # [T,H,W,3]


def save_frames_png(frames: np.ndarray, root: Path, prefix: str) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    rels = []
    for i, fr in enumerate(frames):
        rel = f"{prefix}/frame_{i:03d}.png"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.clip(fr, 0, 1) * 255.0).round().astype(np.uint8), mode="RGB").save(p)
        rels.append(rel)
    return rels


def make_video(path: Path, frames: np.ndarray, fps: int, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-f", "lavfi", "-t", f"{len(frames) / fps:.3f}", "-i", "sine=frequency=440:sample_rate=48000",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "128k",
        "-metadata", "title=Mosaic Restore Smoke Test",
        "-metadata", "artist=Local Synthetic",
        "-metadata", "comment=Uncensored synthetic 180 SBS EqR test clip",
        "-metadata", "format=180-sbs-eqr",
        "-metadata", "mosaic_format=180-sbs-eqr",
        "-movflags", "+faststart+use_metadata_tags", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        u8 = (np.clip(fr, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        proc.stdin.write(u8.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg video generation failed: {err.decode('utf-8', 'replace')[:500]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "smoke"))
    ap.add_argument("--height", type=int, default=128, help="per-eye height (SBS width = 2x)")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    dataset_dir = out / "dataset"
    adapter = default_adapter()
    h, w_eye = args.height, args.height
    width, height = w_eye * 2, h

    samples = []
    all_clean = []
    for si in range(args.samples):
        frames = make_frames(adapter, h, w_eye, args.frames, seed=100 + si)
        all_clean.append(frames)
        rels = save_frames_png(frames, dataset_dir, f"sample_{si:02d}")
        samples.append({"id": f"sample_{si:02d}", "frames": rels})

    meta = {
        "name": "mosaic-restore-smoke-180-sbs-eqr",
        "description": "Synthetic uncensored 180° SBS Equirectangular smoke dataset",
        "format": adapter.name,
        "stereo": adapter.spec.stereo,
        "projection": adapter.spec.projection,
        "fov_lon_deg": adapter.spec.lon_fov_deg,
        "fov_lat_deg": adapter.spec.lat_fov_deg,
        "width": width,
        "height": height,
        "fps": args.fps,
        "license": "CC0 synthetic procedural content",
        "samples": samples,
    }
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Synthetic spherical masks with random multi-region near/far tracks.
    gen = SphericalSyntheticMosaicGenerator(
        adapter,
        GeneratorConfig(zero_prob=0.0, max_regions=3, near_far_pair_prob=1.0, margin_deg=1.5, feather_deg=1.0),
        seed=2026,
    )
    summary = {"chunks": [], "checks": {}}
    eyes = adapter.split_eyes(all_clean[0])
    masked_any = None
    for ci in range(16):
        res = gen.generate(eyes[0], tracks=None)
        tracks = res["tracks"]
        modes = sorted({t["mode"] for t in tracks})
        counts_per_frame = [len(x) for x in res["regions_per_frame"]]
        summary["chunks"].append(
            {
                "chunk": ci,
                "num_regions": len(tracks),
                "modes": modes,
                "counts_per_frame": counts_per_frame,
                "tracks": tracks,
                "mask_pixels_total": int(res["mask"].sum()),
            }
        )
        if len(tracks) >= 2 and {"near", "far"} <= set(modes) and masked_any is None:
            # Build 4-panel preview: mask | corrupted | tangent spherical patch | clean
            dirs = res["dirs"]
            t0 = 0
            # pick largest-mask region center from first track center for a tangent patch preview
            tr = tracks[0]
            from core.spherical import SphericalRegion, extract_tangent_patch_torch

            region = SphericalRegion(center=np.asarray(tr["center0"]), rx=math.radians(tr["rx_deg"]), ry=math.radians(tr["ry_deg"]))
            import torch

            clean_t = torch.from_numpy(eyes[0][t0].transpose(2, 0, 1)).float()
            patch, _, _ = extract_tangent_patch_torch(clean_t, adapter, region, 96)
            patch_u8 = (patch.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            prev = {
                "mask": (res["mask"][t0].astype(np.uint8) * 255),
                "spherical_patch": patch_u8,
                "restored": (np.clip(eyes[0][t0], 0, 1) * 255).round().astype(np.uint8),
                "restored_full": (res["corrupted"][t0] * 255).round().clip(0, 255).astype(np.uint8),
                "seam_diff": (np.abs(res["corrupted"][t0] - eyes[0][t0]) * 255).round().clip(0, 255).astype(np.uint8),
            }
            masked_any = preview_dir = out / "preview"
            save_preview_images(prev, preview_dir / "synthetic")
    summary["checks"]["multi_region_chunk_found"] = masked_any is not None
    summary["checks"]["has_near_and_far"] = any({"near", "far"} <= set(c["modes"]) for c in summary["chunks"])
    summary["checks"]["random_multi_region"] = any(c["num_regions"] >= 2 for c in summary["chunks"])
    (out / "synthetic_masks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Test video with audio, metadata tags and bt709 colour signalling.
    video_frames = make_frames(adapter, h, w_eye, frames=24, seed=777)
    video_path = out / "input_test.mp4"
    make_video(video_path, video_frames, fps=12, width=width, height=height)

    print(json.dumps({"dataset": str(dataset_dir), "synthetic": str(out / "synthetic_masks.json"), "video": str(video_path), "checks": summary["checks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
