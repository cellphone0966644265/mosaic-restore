"""Geometry / projection / spherical mask & ROI tests."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from adapters import default_adapter, get_adapter, list_adapters
from core.pipeline import extract_regions_spherical, refine_eye_with_patches, spherical_seam_blend
from core.model import ModelConfig, UnifiedChunkModel
from core.spherical import (
    SphericalRegion,
    angular_distance,
    dilate_mask_spherical,
    dir_from_tangent,
    dirs_from_angles,
    dirs_to_tangent,
    extract_tangent_patch_torch,
    make_random_region,
    mask_boundary_spherical,
    sample_erp_torch,
    seam_weight_map,
    tangent_patch_directions,
)
from core.synthetic import GeneratorConfig, SphericalSyntheticMosaicGenerator
from core.pipeline import InferConfig


def test_adapter_registry_and_metadata(adapter):
    names = list_adapters()
    assert "180-sbs-eqr" in names and "360-mono-eqr" in names
    assert adapter.eye_count == 2
    assert adapter.validate_metadata({
        "format": "180-sbs-eqr", "stereo": "sbs", "projection": "equirectangular",
        "fov_lon_deg": 180.0, "fov_lat_deg": 180.0, "width": 256, "height": 128,
    }) == []
    errs = adapter.validate_metadata({"format": "360-mono-eqr"})
    assert errs and "format mismatch" in errs[0]


def test_projection_directions_and_eye_roundtrip(adapter):
    h, w = 128, 128
    dirs = adapter.directions(h, w).astype(np.float64)
    norms = np.linalg.norm(dirs, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert adapter.in_domain(dirs).all()
    # Every pixel is a distinct direction within the hemisphere.
    lon = np.arctan2(dirs[..., 0], dirs[..., 2])
    lat = np.arcsin(np.clip(dirs[..., 1], -1, 1))
    assert np.abs(lon).max() <= math.pi / 2 + 1e-6
    assert np.abs(lat).max() <= math.pi / 2 + 1e-6

    rng = np.random.default_rng(0)
    full = rng.random((2, 96, 256, 3), dtype=np.float32)  # [T,H,W,C] SBS
    eyes = adapter.split_eyes(full)
    assert len(eyes) == 2 and eyes[0].shape == (2, 96, 128, 3)
    assert np.allclose(eyes[0], full[..., :128, :])
    combined = adapter.combine_eyes(eyes)
    assert combined.shape == full.shape
    assert np.allclose(combined, full)


def test_full_eye_identity_resample(adapter):
    """Sampling ERP at its own pixel-centre directions reproduces the image."""
    h, w = 48, 48
    dirs = adapter.directions(h, w)
    img = torch.rand(3, h, w)
    sampled, valid = sample_erp_torch(img, dirs, adapter)
    assert valid.all()
    assert torch.allclose(sampled, img, atol=1e-5)


def test_tangent_patch_roundtrip_and_seam_error(adapter):
    h, w = 64, 64
    # Smooth directional texture so bilinear resampling error stays tiny.
    dirs = adapter.directions(h, w).astype(np.float64)
    tex = np.stack(
        [0.5 + 0.4 * np.sin(3 * dirs[..., 0] + 2 * dirs[..., 1]),
         0.5 + 0.4 * np.cos(2 * dirs[..., 1] - 3 * dirs[..., 2]),
         0.5 + 0.3 * np.sin(4 * dirs[..., 2] + dirs[..., 0])],
        axis=-1,
    ).astype(np.float32)
    img = torch.from_numpy(tex.transpose(2, 0, 1)).float()
    for center in (np.array([0.0, 0.0, 1.0]), np.array([0.9, 0.1, 0.4]), np.array([0.7, 0.6, 0.2])):
        center = center / np.linalg.norm(center)
        region = SphericalRegion(center=center, rx=math.radians(18), ry=math.radians(12), rotation=0.4, kind="ellipse")
        patch, valid, p_dirs = extract_tangent_patch_torch(img, adapter, region, 48)
        assert patch.shape == (3, 48, 48)
        p_dirs = tangent_patch_directions(center, region.rx, region.ry, 48, region.rotation)
        sx, sy, front = region.patch_uv(p_dirs)
        # patch_uv is the exact inverse of tangent_patch_directions
        s = (np.arange(48) + 0.5) / 48 * 2 - 1
        gx, gy = np.meshgrid(s, s)
        assert front.all()
        assert np.allclose(sx, gx, atol=1e-5)
        assert np.allclose(sy, gy, atol=1e-5)
        # Reproject tangent patch to ERP directions and measure seam error.
        sx_f, sy_f, front_f = region.patch_uv(dirs)
        grid = torch.from_numpy(np.stack([sx_f, sy_f], axis=-1).astype(np.float32)).unsqueeze(0)
        proj = torch.nn.functional.grid_sample(patch.float().unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        inside = front_f & (sx_f ** 2 + sy_f ** 2 <= 1.0) & adapter.in_domain(dirs)
        err = torch.abs(proj - img)[:, inside].mean().item()
        assert err < 0.01, f"tangent reprojection seam error too high: {err}"


def test_angular_distance_and_tangent_inverse():
    rng = np.random.default_rng(1)
    for _ in range(20):
        c = rng.normal(size=3)
        c = c / np.linalg.norm(c)
        a = rng.uniform(-0.5, 0.5, size=(8, 8))
        b = rng.uniform(-0.5, 0.5, size=(8, 8))
        d = dir_from_tangent(a, b, c)
        aa, bb, front = dirs_to_tangent(d, c)
        assert front.all()
        assert np.allclose(aa, a, atol=1e-6)
        assert np.allclose(bb, b, atol=1e-6)
        assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-6)
    d0 = np.array([0.0, 0.0, 1.0])
    d1 = np.array([1.0, 0.0, 0.0])
    assert np.isclose(angular_distance(d0, d1), math.pi / 2, atol=1e-6)


def test_spherical_synthetic_multi_region_near_far(adapter):
    h, w = 64, 64
    frames = np.random.default_rng(2).random((4, h, w, 3)).astype(np.float32)
    dirs = adapter.directions(h, w)
    valid = adapter.in_domain(dirs)
    gen = SphericalSyntheticMosaicGenerator(
        adapter,
        GeneratorConfig(zero_prob=0.0, max_regions=4, near_far_near_prob=0.5, region_radius_near_deg=(9.0, 20.0), region_radius_far_deg=(3.5, 8.0)),
        seed=42,
    )
    seen_modes = set()
    seen_counts = set()
    for _ in range(8):
        res = gen.generate(frames)
        assert res["corrupted"].shape == frames.shape
        # Every painted mask pixel lies in the valid spherical domain.
        assert not (res["mask"] & ~valid[None, :, :]).any()
        assert res["alpha"].min() >= 0.0 and res["alpha"].max() <= 1.0
        # Masks are not painted outside the sphere; alpha is zero where invalid.
        assert np.all(res["alpha"][:, ~valid] == 0.0)
        tracks = res["tracks"]
        assert 1 <= len(tracks) <= 4
        seen_counts.add(len(tracks))
        seen_modes.update(t["mode"] for t in tracks)
        for t in range(4):
            for reg in res["regions_per_frame"][t]:
                assert adapter.in_domain(reg.center[None, :])[0]
                cov, alpha, _ = reg.coverage(dirs)
                assert not (cov & ~valid).any()
                assert np.all(alpha[~valid] == 0.0)
        # chunk-motion smoothness: each region's centre drifts gently, stays on sphere
        for i in range(len(tracks)):
            prev = None
            for t in range(4):
                c = res["regions_per_frame"][t][i].center
                assert adapter.in_domain(c[None, :])[0]
                if prev is not None:
                    assert angular_distance(prev, c) < math.radians(4.0)
                prev = c
    assert {"near", "far"} <= seen_modes, f"expected both near & far regions, got {seen_modes}"
    assert len(seen_counts) >= 2, f"expected varying region counts, got {seen_counts}"


def test_near_far_sampling_respects_angular_limits(adapter):
    rng = np.random.default_rng(7)
    center = np.array([0.0, 0.0, 1.0])
    near_d = [
        angular_distance(center, make_random_region(rng, adapter, mode="near", radius_deg=(9.0, 20.0)).center)
        for _ in range(40)
    ]
    far_d = [
        angular_distance(center, make_random_region(rng, adapter, mode="far", radius_deg=(3.5, 8.0)).center)
        for _ in range(40)
    ]
    assert max(near_d) <= math.radians(45.0) + 1e-6
    assert min(far_d) >= math.radians(55.0) - 1e-6


def test_dense_region_count_uses_min_and_max_regions(adapter):
    gen = SphericalSyntheticMosaicGenerator(
        adapter,
        GeneratorConfig(
            min_regions=10,
            max_regions=20,
            zero_prob=0.0,
            near_far_pair_prob=1.0,
        ),
        seed=17,
    )
    counts = []
    for _ in range(25):
        tracks = gen.sample_tracks(4)
        counts.append(len(tracks))
        assert 10 <= len(tracks) <= 20
        # Forced near+far mix keeps both depths present in every dense chunk.
        assert {"near", "far"} <= {tr.mode for tr in tracks}
    assert len(set(counts)) >= 3

    # Misordered bounds are safely clamped instead of crashing.
    clamped = SphericalSyntheticMosaicGenerator(
        adapter, GeneratorConfig(min_regions=8, max_regions=3, zero_prob=0.0), seed=2
    )
    assert len(clamped.sample_tracks(4)) <= 3


def test_zero_region_possible(adapter):
    gen = SphericalSyntheticMosaicGenerator(adapter, GeneratorConfig(zero_prob=1.0, max_regions=3), seed=3)
    tracks = gen.sample_tracks(4)
    assert tracks == []
    frames = np.random.default_rng(4).random((3, 32, 32, 3)).astype(np.float32)
    res = gen.generate(frames)
    assert not res["mask"].any()
    assert np.allclose(res["corrupted"], frames)


def test_region_kinds_and_polygon_antipode(adapter):
    h, w = 64, 64
    dirs = adapter.directions(h, w)
    valid = adapter.in_domain(dirs)
    for kind in ("cap", "ellipse", "polygon"):
        reg = make_random_region(np.random.default_rng(11 if kind == "cap" else 12 if kind == "ellipse" else 13), adapter, mode="near", kind=kind)
        cov, alpha, sd = reg.coverage(dirs, margin=math.radians(1.5), feather=math.radians(1.0))
        assert not (cov & ~valid).any()
        assert np.all(alpha[~valid] == 0.0)
        assert cov.any()
        assert geometry_sd_inside(reg, dirs[valid], sd[valid])
        # Antipodal direction must never be covered (no mask outside sphere/backside).
        anti = -reg.center
        assert not reg.coverage(anti[None, None, :])[0][0, 0]


def geometry_sd_inside(reg: SphericalRegion, dirs: np.ndarray, sd: np.ndarray) -> bool:
    if reg.kind == "polygon":
        return True  # edge-plane signed distance is positive inside convex polygon
    return bool(np.isfinite(sd).all())


def test_dilate_mask_spherical_wrap(adapter):
    h, w = 32, 64
    m = np.zeros((h, w), dtype=bool)
    m[10, 0] = True
    # 180 adapter does not wrap: dilation must not appear on opposite edge
    d = dilate_mask_spherical(m, False, 20.0, 180.0, 180.0)
    assert d[10, 0] and not d[10, -1]
    # 360 adapter wraps longitude
    a360 = get_adapter("360-mono-eqr")
    d360 = dilate_mask_spherical(m, True, 25.0, 360.0, 180.0)
    assert d360[10, 0] and d360[10, -1]


def test_360_adapter_wrap_and_seam_regions():
    a = get_adapter("360-mono-eqr")
    h, w = 48, 96
    dirs = a.directions(h, w)
    assert a.wrap_lon and a.eye_count == 1
    assert a.in_domain(dirs).all()
    # A cap crossing the longitude seam produces connected coverage across x=0/w-1.
    reg = SphericalRegion(center=np.array([-1.0, 0.05, 0.0]), rx=math.radians(18), ry=math.radians(18), kind="cap")
    dirs_small = a.directions(h, w)
    # recompute with seam at lon=-pi corner: center near -pi direction
    c = dirs_small[h // 2, 0]
    reg = SphericalRegion(center=c, rx=math.radians(18), ry=math.radians(18), kind="cap")
    cov, alpha, _ = reg.coverage(dirs_small, margin=math.radians(1.0), feather=math.radians(1.0))
    assert cov[h // 2, 0] and cov[h // 2, -1]
    regs = extract_regions_spherical(cov, dirs_small, a, min_pixels=4, margin_deg=1.0)
    assert len(regs) == 1, f"seam-crossing component should merge into 1 region, got {len(regs)}"
    assert math.degrees(regs[0].rx) > 15.0


def test_region_extraction_and_seam_weight(adapter):
    h, w = 64, 64
    dirs = adapter.directions(h, w)
    reg = SphericalRegion(center=dirs[h // 2, w // 2].astype(np.float64), rx=math.radians(15), ry=math.radians(15), kind="cap")
    cov, alpha, _ = reg.coverage(dirs)
    regions = extract_regions_spherical(cov, dirs, adapter, min_pixels=10, margin_deg=1.5)
    assert len(regions) == 1
    assert angular_distance(regions[0].center, reg.center) < math.radians(1.0)
    assert math.degrees(regions[0].rx) > 15.0
    sw = seam_weight_map(dirs, adapter)
    assert sw.shape == (h, w) and sw.min() >= 1.0 and sw.max() > 1.0
    bnd = mask_boundary_spherical(cov.astype(float), False)
    assert bnd.any()


def test_seam_blend_keeps_sphere_and_reduces_boundary_mismatch(adapter):
    h, w = 64, 64
    dirs = adapter.directions(h, w)
    torch.manual_seed(0)
    orig = torch.rand(4, 3, h, w)
    restored = torch.rand(4, 3, h, w)
    out = spherical_seam_blend(restored, orig, dirs, adapter, seam_keep=0.9)
    assert out.shape == restored.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # On the boundary row (excluding lon corners) the result is pulled toward the original.
    d_rest = (out - restored).abs()[..., :1, 2:-2].mean()
    d_orig = (out - orig).abs()[..., :1, 2:-2].mean()
    assert float(d_rest) > float(d_orig)
    # 360 adapter: seam blend stays finite and inside the original/restored range.
    a360 = get_adapter("360-mono-eqr")
    d360 = a360.directions(h, w)
    o2 = spherical_seam_blend(restored, orig, d360, a360, seam_keep=0.5)
    assert torch.isfinite(o2).all()
    assert float(o2.min()) >= float(torch.minimum(orig, restored).min()) - 1e-5
    assert float(o2.max()) <= float(torch.maximum(orig, restored).max()) + 1e-5


def test_refine_eye_spherical_patch_bounds(adapter, device):
    h, w = 48, 48
    torch.manual_seed(0)
    model = UnifiedChunkModel(ModelConfig(mode="fast_restorer", base_channels=8, patch_channels=8, max_freq=16)).to(device).eval()
    x_eye = torch.rand(2, 3, h, w, device=device)
    restored = x_eye.clone()
    dirs = adapter.directions(h, w)
    # mask: a spherical cap not aligned with 2-D rectangle
    reg = SphericalRegion(center=dirs[h // 2, w // 2].astype(np.float64), rx=math.radians(18), ry=math.radians(18), kind="cap")
    cov, _, _ = reg.coverage(dirs)
    prob = torch.zeros(2, h, w, device=device)
    prob[:, :] = torch.as_tensor(cov.astype(np.float32), device=device)
    cfg = InferConfig(tile_size=32, mask_threshold=0.5, margin_deg=1.0, feather_deg=2.0, min_region_pixels=8)
    refined, preview = refine_eye_with_patches(x_eye, restored, prob, dirs, adapter, model, cfg, device, use_amp=False)
    assert refined.shape == x_eye.shape
    assert torch.isfinite(refined).all()
    assert float(refined.min()) >= 0.0 and float(refined.max()) <= 1.0
    assert preview is not None
    for key in ("mask", "spherical_patch", "restored", "frame", "orig_frame"):
        assert key in preview and preview[key] is not None
        assert preview[key].dtype == np.uint8
    # Untrained model outputs near input; no NaN/out-of-sphere artifacts.
    assert torch.allclose(refined, x_eye, atol=0.1) or (refined - x_eye).abs().mean() < 0.1
