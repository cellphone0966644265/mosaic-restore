"""Spherical multi-region mosaic detector (S^2-native, GPU-vectorized).

Pipeline (validated on real mosaic.mp4):
  1) Stage-1 proposal on S^2 carrier: fold block-jump/block-deviation evidence
     across angular scales -> NMS peaks on hemisphere (no 2D bbox/component).
  2) Tangent patch sampling on S^2 around each candidate (exp-map, isotropic
     angular coords); ERP is carrier sampling only.
  3) Lattice verifier (exact port of calibrated newverify.verify): block-RGB
     within/total variance, interior core deviation, flat fraction, mean block
     jump, boundary sharpness at phase (+/-1px tolerance), act/act_or support.
     Vectorized over 15 pitches p with as_strided phase views (no gather).
  4) Active block centres mapped back to S^2 by inverse exp-map, geodesic
     dedup/linkage -> SphericalRegion ellipses with block footprint dirs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .spherical import SphericalRegion, angular_distance, dirs_to_tangent, normalize, tangent_frame

_CACHE: dict[tuple, Any] = {}


def _to_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _prep_eye(eye_rgb: np.ndarray, dev: torch.device) -> torch.Tensor:
    arr = np.asarray(eye_rgb)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).to(dev)


def _exp_map_dirs(centers: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched exp map on S^2. centers: (N,3), a,b: (N,...) -> (N,...,3)."""
    c = normalize(np.asarray(centers, dtype=np.float64).reshape(-1, 3))
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = c.shape[0]
    if a.shape[0] != n or b.shape[0] != n:
        raise ValueError(f"centers/a/b batch mismatch: {c.shape} {a.shape} {b.shape}")
    a_flat = a.reshape(n, -1)
    b_flat = b.reshape(n, -1)
    east = np.empty_like(c)
    north = np.empty_like(c)
    for i in range(n):
        _, e, nn = tangent_frame(c[i])
        east[i] = e
        north[i] = nn
    rho = np.sqrt(a_flat * a_flat + b_flat * b_flat)
    sinc = np.where(rho < 1e-6, 1.0 - rho * rho / 6.0, np.sin(rho) / np.maximum(rho, 1e-12))
    d = c[:, None, :] * np.cos(rho)[..., None] + (
        east[:, None, :] * a_flat[..., None] + north[:, None, :] * b_flat[..., None]
    ) * sinc[..., None]
    return normalize(d).reshape(a.shape + (3,))


def propose_candidates(
    eye_t: torch.Tensor,
    adapter: Any,
    *,
    max_side: int = 960,
    maxcand: int = 24,
    min_peak: float = 0.22,
    scales_deg: tuple[float, ...] = (1.1, 1.6, 2.2, 3.0, 4.2, 6.0, 8.5),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage-1 S^2 candidate directions from folded block-lattice evidence on GPU."""
    dev = eye_t.device
    eh, ew = int(eye_t.shape[-2]), int(eye_t.shape[-1])
    hs = min(eh, max_side)
    ws = min(ew, max(16, int(round(hs * (ew / max(1, eh))))))
    key = ("prop_grid", adapter.name, hs, ws, str(dev))
    if key not in _CACHE:
        dirs_small = adapter.directions(hs, ws).astype(np.float64)
        valid_small = adapter.in_domain(dirs_small)
        grid_np, _ = adapter.normalized_coords(dirs_small)
        g = torch.from_numpy(np.ascontiguousarray(grid_np.astype(np.float32))).unsqueeze(0).to(dev)
        yy_g = torch.arange(hs, device=dev)[:, None].expand(hs, ws)
        xx_g = torch.arange(ws, device=dev)[None, :].expand(hs, ws)
        _CACHE[key] = (g, torch.from_numpy(valid_small).to(dev), dirs_small, yy_g, xx_g)
    g, valid_t, dirs_small, yy_g, xx_g = _CACHE[key]
    with torch.inference_mode():
        rgb = F.grid_sample(eye_t.unsqueeze(0), g, mode="bilinear", padding_mode="border", align_corners=False)[0].contiguous()
        deg_per_px = max(math.degrees(float(adapter.lat_span)) / max(1, hs), math.degrees(float(adapter.lon_span)) / max(1, ws))
        score = torch.zeros((hs, ws), device=dev, dtype=torch.float32)
        for cell_deg in scales_deg:
            p = int(round(cell_deg / max(1e-9, deg_per_px)))
            if p < 3 or p * 2 >= min(hs, ws):
                continue
            ncy = (hs - p) // p
            ncx = (ws - p) // p
            if ncy < 3 or ncx < 3:
                continue
            a6 = F.avg_pool2d(torch.cat([rgb, rgb * rgb], dim=0), (1, p), stride=1)
            m = F.avg_pool2d(a6, (p, 1), stride=1)
            Hm, Wm = m.shape[-2:]
            mean = m[:3].mean(dim=0).as_strided((p, p, ncy, ncx), (Wm, 1, p * Wm, p))
            var = (m[3:] - m[:3] * m[:3]).clamp_min(0).mean(dim=0).as_strided((p, p, ncy, ncx), (Wm, 1, p * Wm, p))
            cell_dev = torch.sqrt(var + 1e-12)
            jx_jump = (mean[:, :, :, 1:] - mean[:, :, :, :-1]).abs()
            jy_jump = (mean[:, :, 1:, :] - mean[:, :, :-1, :]).abs()
            jx_jump = torch.cat([jx_jump, jx_jump[..., -1:]], dim=3)
            jy_jump = torch.cat([jy_jump, jy_jump[:, :, -1:, :]], dim=2)
            jump = torch.minimum(jx_jump, jy_jump)
            evidence = (jump / (cell_dev + 0.025) * torch.clamp((jump - 0.015) / 0.030, 0, 1) * torch.clamp((0.12 - cell_dev) / 0.070, 0, 1)).clamp(max=2.0)
            sm = F.avg_pool2d(evidence.reshape(p * p, 1, ncy, ncx), 5, 1, 2).reshape(p, p, ncy, ncx)
            n_cells = ncy * ncx
            k = max(8, min(80, int(0.02 * n_cells), n_cells))
            top = sm.reshape(p * p, n_cells).topk(k, dim=-1).values.mean(-1)
            best_flat = int(top.argmax().item())
            ry, rx = divmod(best_flat, p)
            cell_map = sm[ry, rx]
            up = cell_map.repeat_interleave(p, 0).repeat_interleave(p, 1)
            canvas = torch.zeros((hs, ws), device=dev, dtype=torch.float32)
            y1 = min(hs, ry + up.shape[0])
            x1 = min(ws, rx + up.shape[1])
            canvas[ry:y1, rx:x1] = up[: y1 - ry, : x1 - rx]
            score = torch.maximum(score, canvas)

        sm_score = F.avg_pool2d(score[None, None], 15, 1, 7)[0, 0]
        work = torch.where(valid_t, sm_score, torch.full_like(sm_score, -1.0))
        nms_r = max(6, int(round(5.0 / deg_per_px)))
        cand_idx: list[torch.Tensor] = []
        cand_peak: list[torch.Tensor] = []
        for _ in range(maxcand):
            idx_t = work.reshape(-1).argmax()
            py = idx_t // ws
            px = idx_t % ws
            mask_nms = ((yy_g - py) ** 2 + (xx_g - px) ** 2) <= (nms_r * nms_r)
            peak = sm_score.reshape(-1)[idx_t]
            work = torch.where(mask_nms, torch.full_like(work, -1.0), work)
            cand_idx.append(idx_t)
            cand_peak.append(peak)
        idxs = torch.stack(cand_idx)
        peaks = torch.stack(cand_peak)
        ok = (peaks >= float(min_peak)) & valid_t.reshape(-1)[idxs]
        keep = torch.nonzero(ok, as_tuple=False).squeeze(1)
        if keep.numel() == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        sel_idx = idxs[keep].detach().cpu().numpy().astype(np.int64)
        sel_peak = peaks[keep].detach().cpu().numpy().astype(np.float32)
        centers = dirs_small.reshape(-1, 3)[sel_idx]
    return centers, sel_peak, sel_peak  # third kept for API symmetry


def sample_tangent_patches_batch(
    eye_t: torch.Tensor,
    adapter: Any,
    centers: np.ndarray,
    theta_deg: float = 6.0,
    size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Sample isotropic angular tangent patches on S^2 (exp-map)."""
    dev = eye_t.device
    n = len(centers)
    theta = math.radians(theta_deg)
    lat = np.arcsin(np.clip(centers[:, 1], -1.0, 1.0))
    rx = theta * np.maximum(0.08, np.cos(lat))
    ry = np.full(n, theta, dtype=np.float64)
    s = (np.arange(size, dtype=np.float64) + 0.5) / size * 2.0 - 1.0
    sx, sy = np.meshgrid(s, s)
    a = sx[None] * rx[:, None, None]
    b = -sy[None] * ry[:, None, None]
    pd = _exp_map_dirs(centers, a, b)
    gn, _ = adapter.normalized_coords(pd)
    g = torch.from_numpy(np.ascontiguousarray(gn.astype(np.float32))).to(dev)
    with torch.inference_mode():
        eye_b = eye_t.unsqueeze(0).expand(n, -1, -1, -1)
        sm = F.grid_sample(eye_b, g, mode="bilinear", padding_mode="border", align_corners=False)
    patches = sm.permute(0, 2, 3, 1).contiguous()
    crop = 16
    valid_frac = adapter.in_domain(pd[:, crop:-crop, crop:-crop]).reshape(n, -1).mean(axis=1).astype(np.float32)
    return patches, torch.from_numpy(valid_frac).to(dev), rx, ry


def _box_sep(x: torch.Tensor, k: int) -> torch.Tensor:
    # separable avg_pool2d for square kernel k, stride 1
    if k == 1:
        return x
    x = F.avg_pool2d(x, (k, 1), stride=1)
    return F.avg_pool2d(x, (1, k), stride=1)


def _phase_view(src: torch.Tensor, p: int, ny: int, nx: int) -> torch.Tensor:
    """src (B,C,Hs,Ws) -> strided (B,ry,rx,C,ny,nx) with src[b,c,ry+i*p,rx+j*p]."""
    b, c = src.shape[:2]
    sb, sc, sh, sw = src.stride()
    return src.as_strided((b, p, p, c, ny, nx), (sb, sh, sw, sc, p * sh, p * sw))


def _sel_phase(v: torch.Tensor, ry_oh: torch.Tensor, rx_oh: torch.Tensor) -> torch.Tensor:
    b, p = v.shape[:2]
    rest = v.shape[3:]
    s1 = torch.bmm(ry_oh.unsqueeze(1), v.reshape(b, p, -1)).view(b, p, *rest)
    s2 = torch.bmm(rx_oh.unsqueeze(1), s1.reshape(b, p, -1)).squeeze(1)
    return s2.view(b, *rest)


def _median_masked(vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b = vals.shape[0]
    v = torch.where(mask, vals, torch.full_like(vals, 1e30)).flatten(1)
    s = torch.sort(v, dim=1).values
    n = mask.flatten(1).sum(dim=1)
    k1 = ((n - 1) // 2).clamp_min(0)
    k2 = (n // 2).clamp_min(0)
    ar = torch.arange(s.shape[1], device=vals.device, dtype=vals.dtype)[None, :]
    one = torch.ones_like(ar)
    zero = torch.zeros_like(ar)
    v1 = (s * torch.where(ar == k1[:, None].to(ar.dtype), one, zero)).sum(dim=1)
    v2 = (s * torch.where(ar == k2[:, None].to(ar.dtype), one, zero)).sum(dim=1)
    return torch.where(n > 0, 0.5 * (v1 + v2), torch.zeros_like(v1))


def _med_1d_batched(t: torch.Tensor) -> torch.Tensor:
    b = t.shape[0]
    s = torch.sort(t.reshape(b, -1), dim=1).values
    n = s.shape[1]
    if n % 2 == 1:
        return s[:, n // 2]
    return 0.5 * (s[:, n // 2 - 1] + s[:, n // 2])


def verify_patches_batched(
    patches: torch.Tensor,
    p_min: int = 14,
    p_max: int = 28,
    crop: int = 16,
) -> tuple[list[dict[str, Any] | None], dict[int, dict[str, torch.Tensor]]]:
    """Batched exact GPU port of newverify.verify. No torch.gather."""
    b = patches.shape[0]
    dev = patches.device
    Ct = patches[:, crop:-crop, crop:-crop, :].permute(0, 3, 1, 2).contiguous()
    H, W = Ct.shape[-2:]
    absdx = (Ct[:, :, :, 1:] - Ct[:, :, :, :-1]).abs().mean(dim=1)  # (B,H,W-1)
    absdy = (Ct[:, :, 1:, :] - Ct[:, :, :-1, :]).abs().mean(dim=1)  # (B,H-1,W)
    dx = absdx.mean(dim=1)
    dy = absdy.mean(dim=2)
    n, m = W - 1, H - 1
    base_x = _med_1d_batched(absdx).clamp_min(1e-3) + 0.004
    base_y = _med_1d_batched(absdy).clamp_min(1e-3) + 0.004

    per_p: dict[int, dict[str, torch.Tensor]] = {}
    for p in range(max(6, int(p_min)), int(p_max) + 1):
        kx, ky = n // p, m // p
        NY, NX = (H - p + 1) // p, (W - p + 1) // p
        if kx < 2 or ky < 2 or NY < 3 or NX < 3:
            continue
        bx = dx[:, :kx * p].reshape(b, kx, p).mean(dim=1)
        by = dy[:, :ky * p].reshape(b, ky, p).mean(dim=1)
        gx = ((dx.sum(dim=1) - bx.sum(dim=1) * kx) / max(1, n - kx)).clamp_min(1e-4)
        gy = ((dy.sum(dim=1) - by.sum(dim=1) * ky) / max(1, m - ky)).clamp_min(1e-4)
        rxprof = bx / (gx[:, None] + 0.004)
        ryprof = by / (gy[:, None] + 0.004)
        ox = (rxprof.argmax(dim=1) + 1) % p
        oy = (ryprof.argmax(dim=1) + 1) % p
        nx_b = (W - ox) // p
        ny_b = (H - oy) // p
        ry_oh = F.one_hot(oy, p).to(Ct.dtype)
        rx_oh = F.one_hot(ox, p).to(Ct.dtype)

        iy_idx = torch.arange(NY, device=dev)
        ix_idx = torch.arange(NX, device=dev)
        cell_mask = (iy_idx[None, :, None] < ny_b[:, None, None]) & (ix_idx[None, None, :] < nx_b[:, None, None])
        m_f = cell_mask.to(Ct.dtype)
        n_cells = m_f.sum(dim=(1, 2))

        Ct_pad = F.pad(Ct, (0, p, 0, p))
        m1 = _box_sep(Ct_pad, p)
        m2 = _box_sep(Ct_pad * Ct_pad, p)
        S1 = _sel_phase(_phase_view(m1, p, NY, NX), ry_oh, rx_oh)
        S2 = _sel_phase(_phase_view(m2, p, NY, NX), ry_oh, rx_oh)
        var_c = (S2 - S1 * S1).clamp_min(0)
        within = (var_c.sum(dim=1) * m_f).sum(dim=(1, 2)) / n_cells.clamp_min(1.0)
        rmean = (S1 * m_f.unsqueeze(1)).sum(dim=(2, 3)) / n_cells.clamp_min(1.0)[:, None]
        mean_r2 = (S2 * m_f.unsqueeze(1)).sum(dim=(2, 3)) / n_cells.clamp_min(1.0)[:, None]
        tot = (mean_r2 - rmean * rmean).clamp_min(0).sum(dim=1) + 1e-12
        R = within / tot

        mm = max(2, p // 4)
        if p - 2 * mm < 2:
            mm = max(1, (p - 2) // 2)
        inner = p - 2 * mm
        pad_w = p + 2 * mm
        Ct_core_pad = F.pad(Ct, (0, pad_w, 0, pad_w))
        k1 = _box_sep(Ct_core_pad, inner)
        k2 = _box_sep(Ct_core_pad * Ct_core_pad, inner)
        k1_off = k1[:, :, mm:, mm:]
        k2_off = k2[:, :, mm:, mm:]
        CM = _sel_phase(_phase_view(k1_off, p, NY, NX), ry_oh, rx_oh)
        CM2 = _sel_phase(_phase_view(k2_off, p, NY, NX), ry_oh, rx_oh)
        cd = (CM2 - CM * CM).clamp_min(0).mean(dim=1).clamp_min(0).sqrt()
        cd_med = _median_masked(cd, cell_mask)
        flat = (cd < 0.025) & cell_mask
        flat_frac = flat.to(Ct.dtype).sum(dim=(1, 2)) / n_cells.clamp_min(1.0)

        Bm = S1
        jx = (Bm[:, :, :, 1:] - Bm[:, :, :, :-1]).abs().mean(dim=1) if NX > 1 else torch.zeros((b, NY, 0), device=dev)
        jy = (Bm[:, :, 1:, :] - Bm[:, :, :-1, :]).abs().mean(dim=1) if NY > 1 else torch.zeros((b, 0, NX), device=dev)
        jx_mask = cell_mask[:, :, :-1] & cell_mask[:, :, 1:]
        jy_mask = cell_mask[:, :-1, :] & cell_mask[:, 1:, :]
        jx_med = _median_masked(jx, jx_mask) if jx.numel() else torch.zeros((b,), device=dev)
        jy_med = _median_masked(jy, jy_mask) if jy.numel() else torch.zeros((b,), device=dev)

        absdx_p = F.pad(absdx, (1, 1, 0, p))
        colprof = F.avg_pool2d(absdx_p[:, None], (p, 1), stride=1)[:, 0]
        scb, sch, scw = colprof.stride()
        bx_e = torch.zeros((b, NY, NX - 1), device=dev, dtype=Ct.dtype)
        for dc in (-1, 0, 1):
            src = colprof[:, :, (p + dc):]
            if src.shape[2] < p + (NX - 1) * p:
                # pad right to ensure stride window fits
                need = p + (NX - 1) * p - src.shape[2]
                src = F.pad(src, (0, need))
            v = src.as_strided((b, p, p, NY, NX - 1), (scb, sch, scw, p * sch, p * scw))
            bx_e = torch.maximum(bx_e, _sel_phase(v, ry_oh, rx_oh))
        absdy_p = F.pad(absdy, (1, 1 + p, 1, p))
        rowprof = F.avg_pool2d(absdy_p[:, None], (1, p), stride=1)[:, 0]
        srb, srh, srw = rowprof.stride()
        by_e = torch.zeros((b, NY - 1, NX), device=dev, dtype=Ct.dtype)
        for dr in (-1, 0, 1):
            src = rowprof[:, (p + dr):, 1:]
            if src.shape[1] < p + (NY - 1) * p:
                need = p + (NY - 1) * p - src.shape[1]
                src = F.pad(src, (0, 0, 0, need))
            v = src.as_strided((b, p, p, NY - 1, NX), (srb, srh, srw, p * srh, p * srw))
            by_e = torch.maximum(by_e, _sel_phase(v, ry_oh, rx_oh))

        rx_e = bx_e / base_x[:, None, None]
        ry_e = by_e / base_y[:, None, None]
        sx = (rx_e > 2.0) & (jx > 0.02) if NX > 1 else torch.zeros((b, NY, 0), device=dev, dtype=torch.bool)
        sy = (ry_e > 2.0) & (jy > 0.02) if NY > 1 else torch.zeros((b, 0, NX), device=dev, dtype=torch.bool)
        ax = torch.zeros((b, NY, NX), device=dev, dtype=torch.bool)
        ay = torch.zeros((b, NY, NX), device=dev, dtype=torch.bool)
        if NX > 1:
            ax[:, :, :-1] |= sx
            ax[:, :, 1:] |= sx
        if NY > 1:
            ay[:, :-1, :] |= sy
            ay[:, 1:, :] |= sy
        act = flat & ax & ay
        act_or = flat & (ax | ay)
        nsx = (ny_b * (nx_b - 1)).to(Ct.dtype).clamp_min(1.0)
        nsy = ((ny_b - 1) * nx_b).to(Ct.dtype).clamp_min(1.0)
        sx_m = (sx & cell_mask[:, :, :-1]).flatten(1).to(Ct.dtype).sum(dim=1) / nsx
        sy_m = (sy & cell_mask[:, :-1, :]).flatten(1).to(Ct.dtype).sum(dim=1) / nsy
        act_cnt = act.flatten(1).to(Ct.dtype).sum(dim=1)
        act_or_cnt = act_or.flatten(1).to(Ct.dtype).sum(dim=1)
        act_or_frac = act_or_cnt / n_cells.clamp_min(1.0)
        prof = torch.minimum(rxprof.max(dim=1).values, ryprof.max(dim=1).values)

        ok = (
            (nx_b >= 3) & (ny_b >= 3) & (R <= 0.22)
            & (cd_med <= 0.021) & (flat_frac >= 0.72)
            & (jx_med >= 0.035) & (jy_med >= 0.038)
            & (act_or_cnt >= 4) & (act_cnt >= 1) & (act_or_cnt >= 0.40 * n_cells)
            & (sx_m >= 0.10) & (sy_m >= 0.10) & (prof >= 3.0)
        )
        score = prof * flat_frac * (0.35 + act_or_frac) / (1.0 + R) * ok.to(Ct.dtype)
        per_p[p] = {"score": score, "act_or": act_or, "ny_b": ny_b, "nx_b": nx_b, "ox": ox, "oy": oy}

    if not per_p:
        return [None] * b, per_p
    pkeys = sorted(per_p.keys())
    sc_mat = torch.stack([per_p[k]["score"] for k in pkeys], dim=0)
    best_pi_t = sc_mat.argmax(dim=0)
    best_sc_t = sc_mat.max(dim=0).values
    best_pi = best_pi_t.detach().cpu().numpy()
    best_sc = best_sc_t.detach().cpu().numpy()
    out: list[dict[str, Any] | None] = []
    for k in range(b):
        if float(best_sc[k]) <= 0.0:
            out.append(None)
            continue
        pk = pkeys[int(best_pi[k])]
        rec = per_p[pk]
        ny_v = int(rec["ny_b"][k].item())
        nx_v = int(rec["nx_b"][k].item())
        out.append({
            "score": float(best_sc[k]),
            "p": int(pk),
            "ox": int(rec["ox"][k].item()),
            "oy": int(rec["oy"][k].item()),
            "ny": ny_v,
            "nx": nx_v,
            "active": rec["act_or"][k, :ny_v, :nx_v].detach().cpu().numpy(),
        })
    return out, per_p


def _union_find_components(n: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _build_regions_from_blocks(
    pts: np.ndarray,
    wts: np.ndarray,
    pangs: np.ndarray,
    *,
    min_blocks: int = 3,
    max_regions: int = 20,
) -> list[dict[str, Any]]:
    if len(pts) == 0:
        return []
    pts = normalize(np.asarray(pts, dtype=np.float64))
    wts = np.asarray(wts, dtype=np.float64)
    pangs = np.asarray(pangs, dtype=np.float64)
    # Geodesic dedup
    order = np.argsort(-wts)
    pts_s = pts[order]
    wts_s = wts[order]
    pangs_s = pangs[order]
    kept_dirs: list[np.ndarray] = []
    kept_w: list[float] = []
    kept_p: list[float] = []
    consumed = np.zeros(len(pts_s), dtype=bool)
    for i in range(len(pts_s)):
        if consumed[i]:
            continue
        rad = max(math.radians(0.2), float(pangs_s[i]) * 0.75)
        dots = np.clip(pts_s @ pts_s[i], -1.0, 1.0)
        near = (np.arccos(dots) <= rad) & (~consumed)
        sel = np.where(near)[0]
        consumed[sel] = True
        ww = wts_s[sel]
        mc = normalize((pts_s[sel] * ww[:, None]).sum(0, keepdims=True))[0]
        kept_dirs.append(mc)
        kept_w.append(float(ww.mean()) * math.sqrt(float(len(sel))))
        kept_p.append(float(pangs_s[i]))
    if not kept_dirs:
        return []
    u_pts = np.stack(kept_dirs, axis=0)
    u_w = np.asarray(kept_w, dtype=np.float64)
    u_p = np.asarray(kept_p, dtype=np.float64)
    nb = len(u_pts)
    link_r = np.clip(u_p * 2.2, math.radians(2.0), math.radians(5.5))
    dots = np.clip(u_pts @ u_pts.T, -1.0, 1.0)
    ang = np.arccos(dots)
    lim = link_r[:, None] + link_r[None, :]
    pi, pj = np.where(np.triu(ang <= lim, k=1))
    comps = _union_find_components(nb, list(zip(pi.tolist(), pj.tolist())))
    raw_regions: list[dict[str, Any]] = []
    for comp in comps:
        if len(comp) < int(min_blocks):
            continue
        cp = u_pts[comp]
        cw = u_w[comp]
        sw = float(max(cw.sum(), 1e-9))
        c = normalize((cp * cw[:, None]).sum(0, keepdims=True))[0]
        a, b, _ = dirs_to_tangent(cp, c)
        caa = float((cw * a * a).sum() / sw)
        cbb = float((cw * b * b).sum() / sw)
        cab = float((cw * a * b).sum() / sw)
        rot = 0.5 * math.atan2(2.0 * cab, caa - cbb)
        ct, st = math.cos(rot), math.sin(rot)
        uu = a * ct + b * st
        vv = -a * st + b * ct
        pa_med = float(np.median(u_p[comp]))
        rx = max(float(np.percentile(np.abs(uu), 90)) + 0.85 * pa_med, 0.6 * pa_med)
        ry = max(float(np.percentile(np.abs(vv), 90)) + 0.85 * pa_med, 0.6 * pa_med)
        if max(rx, ry) > math.radians(35.0):
            continue
        raw_regions.append({
            "center": c,
            "rx": rx,
            "ry": ry,
            "rotation": rot,
            "nblk": int(len(comp)),
            "score": float(np.mean(cw)),
            "block_dirs": cp,
            "block_pang": u_p[comp],
        })
    raw_regions.sort(key=lambda r: (-int(r["nblk"]), -float(r["score"])))
    merged: list[dict[str, Any]] = []
    for r in raw_regions:
        dup = False
        for mrg in merged:
            angd = float(angular_distance(r["center"][None, :], mrg["center"][None, :])[0])
            if angd < 0.65 * (max(r["rx"], r["ry"]) + max(mrg["rx"], mrg["ry"])):
                mrg["block_dirs"] = np.concatenate([mrg["block_dirs"], r["block_dirs"]], axis=0)
                mrg["block_pang"] = np.concatenate([mrg["block_pang"], r["block_pang"]], axis=0)
                mrg["nblk"] = int(len(mrg["block_dirs"]))
                dup = True
                break
        if not dup:
            merged.append(r)
    if max_regions and len(merged) > int(max_regions):
        merged = merged[:int(max_regions)]
    return merged


def detect_s2_regions(
    eye_rgb: np.ndarray,
    adapter: Any,
    *,
    theta_deg: float = 6.0,
    patch_size: int = 128,
    crop: int = 16,
    p_min: int = 14,
    p_max: int = 28,
    maxcand: int = 24,
    min_peak: float = 0.22,
    min_blocks: int = 3,
    max_regions: int = 20,
    device: str | torch.device | None = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dev = _to_device(device)
    eye_t = _prep_eye(eye_rgb, dev)
    with torch.inference_mode():
        centers, peaks, _ = propose_candidates(eye_t, adapter, maxcand=maxcand, min_peak=min_peak)
    if len(centers) == 0:
        return [], {"ncand": 0, "nver": 0, "hits": []}
    with torch.inference_mode():
        patches, vfrac, rx_ang, ry_ang = sample_tangent_patches_batch(eye_t, adapter, centers, theta_deg=theta_deg, size=patch_size)
        res_list, _ = verify_patches_batched(patches, p_min=p_min, p_max=p_max, crop=crop)

    blk_dirs_list: list[np.ndarray] = []
    blk_w_list: list[float] = []
    blk_p_list: list[float] = []
    ver_hits: list[tuple] = []
    for k, res in enumerate(res_list):
        if res is None or float(vfrac[k]) < 0.6:
            continue
        ii, jj = np.nonzero(res["active"])
        if len(ii) < min_blocks:
            continue
        bp = int(res["p"])
        col_c = crop + int(res["ox"]) + (jj.astype(np.float64) + 0.5) * bp
        row_c = crop + int(res["oy"]) + (ii.astype(np.float64) + 0.5) * bp
        sx = (col_c / float(patch_size)) * 2.0 - 1.0
        sy = (row_c / float(patch_size)) * 2.0 - 1.0
        a = sx * float(rx_ang[k])
        b = -sy * float(ry_ang[k])
        d = _exp_map_dirs(np.repeat(centers[k:k + 1], len(ii), axis=0), a, b)
        pitch_ang = bp * float(ry_ang[k]) / float(patch_size)
        sc = float(res["score"])
        blk_dirs_list.append(d)
        blk_w_list.extend([sc] * len(ii))
        blk_p_list.extend([pitch_ang] * len(ii))
        lon = math.degrees(math.atan2(centers[k, 0], centers[k, 2]))
        lat = math.degrees(math.asin(centers[k, 1]))
        ver_hits.append((round(lon, 1), round(lat, 1), bp, round(sc, 2)))

    info = {"ncand": int(len(centers)), "nver": int(len(ver_hits)), "hits": ver_hits}
    if not blk_dirs_list:
        return [], info
    pts = np.concatenate(blk_dirs_list, axis=0)
    wts = np.asarray(blk_w_list, dtype=np.float64)
    pangs = np.asarray(blk_p_list, dtype=np.float64)
    regions = _build_regions_from_blocks(pts, wts, pangs, min_blocks=min_blocks, max_regions=max_regions)
    info["nblk"] = int(len(pts))
    return regions, info


def _skin_ok(eye_rgb: np.ndarray, dirs: np.ndarray, region_mask: np.ndarray) -> bool:
    arr = np.asarray(eye_rgb, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    yy, xx = np.where(region_mask)
    if len(yy) < 16:
        return False
    pix = arr[yy, xx]
    r, g, b = pix[:, 0], pix[:, 1], pix[:, 2]
    yv = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - yv) * 0.713 + 128.0 / 255.0
    cb = (b - yv) * 0.564 + 128.0 / 255.0
    skin = (cr > (130.0 / 255.0)) & (cr < (190.0 / 255.0)) & (cb > (75.0 / 255.0)) & (cb < (135.0 / 255.0)) & ((cr - cb) > (5.0 / 255.0)) & (yv > 0.10) & (yv < 0.97)
    return float(skin.mean()) >= 0.08


def _build_mask_from_regions(
    regions: list[dict[str, Any]],
    adapter: Any,
    h: int,
    w: int,
    *,
    margin_deg: float = 1.5,
    device: torch.device | None = None,
) -> tuple[list[SphericalRegion], np.ndarray]:
    dirs_full = adapter.directions(h, w)
    valid = adapter.in_domain(dirs_full)
    if not regions:
        return [], np.zeros((h, w), dtype=np.float32)
    dev = _to_device(device)
    margin = math.radians(max(0.0, float(margin_deg)))
    regs: list[SphericalRegion] = []
    out_mask = np.zeros((h, w), dtype=np.float32)
    for r in regions:
        center = normalize(np.asarray(r["center"], dtype=np.float64).reshape(3))
        rx = float(max(math.radians(0.8), float(r.get("rx", 0.03)) + margin))
        ry = float(max(math.radians(0.8), float(r.get("ry", 0.03)) + margin))
        rot = float(r.get("rotation", 0.0) or 0.0)
        reg = SphericalRegion(center=center, rx=rx, ry=ry, rotation=rot, kind="ellipse")
        bdirs = np.asarray(r.get("block_dirs"), dtype=np.float64) if r.get("block_dirs") is not None else None
        sd = reg.signed_distance(dirs_full)
        support = valid & (sd >= -margin)
        local = np.zeros((h, w), dtype=bool)
        if bdirs is not None and len(bdirs) > 0:
            bdirs = normalize(bdirs)
            pitch_rad = max(math.radians(0.3), float(np.median(r.get("block_pang", [math.radians(2.0)]))))
            rad = max(pitch_rad * 0.95, margin * 0.4)
            ys, xs = np.where(support)
            if len(ys):
                bd = torch.from_numpy(bdirs.astype(np.float32)).to(dev)
                pts = dirs_full[ys, xs].astype(np.float32)
                ok = np.zeros(len(ys), dtype=bool)
                step_pts = 16384
                for i0 in range(0, len(ys), step_pts):
                    pchunk = torch.from_numpy(pts[i0:i0 + step_pts]).to(dev)
                    dots = torch.clamp(pchunk @ bd.t(), -1.0, 1.0)
                    ang = torch.acos(dots).min(dim=1).values
                    ok[i0:i0 + step_pts] = (ang <= rad).detach().cpu().numpy()
                local[ys[ok], xs[ok]] = True
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        else:
            local = support
        if not local.any():
            continue
        regs.append(reg)
        out_mask[local] = 1.0
    return regs, out_mask


def detect_spherical_mosaic(
    eye_rgb: np.ndarray,
    adapter: Any,
    cfg: Any = None,
    *,
    device: torch.device | str | None = "cuda",
) -> tuple[list[SphericalRegion], np.ndarray]:
    """Main detector API: returns (regions, mask[H,W]) on S^2."""
    dev = _to_device(device)
    arr = np.asarray(eye_rgb)
    if arr.ndim != 3:
        h, w = (arr.shape[:2] if arr.ndim >= 2 else (0, 0))
        return [], np.zeros((max(0, h), max(0, w)), dtype=np.float32)
    h, w = arr.shape[:2]
    max_regions = int(getattr(cfg, "max_regions", 20) or 20)
    min_blocks = 3 if max(h, w) <= 192 else 4
    regions, _info = detect_s2_regions(
        eye_rgb, adapter,
        theta_deg=6.0, patch_size=128, crop=16,
        p_min=14, p_max=28,
        maxcand=24, min_peak=0.22,
        min_blocks=min_blocks,
        max_regions=max_regions,
        device=dev,
    )
    margin_deg = float(getattr(cfg, "margin_deg", 1.5) or 1.5)
    regs, mask = _build_mask_from_regions(regions, adapter, h, w, margin_deg=margin_deg, device=dev)
    # Soft/moderate skin guard (mosaic target is on human skin in this product).
    # Reject clearly non-skin periodic textures; keep borderline cases.
    if mask.any():
        yy, xx = np.where(mask > 0)
        if len(yy) >= 16:
            v = np.asarray(arr, dtype=np.float32)
            if float(v.max()) > 1.5:
                v = v / 255.0
            pix = v[yy, xx]
            r, g, b = pix[:, 0], pix[:, 1], pix[:, 2]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            cr = (r - yv) * 0.713 + 128.0 / 255.0
            cb = (b - yv) * 0.564 + 128.0 / 255.0
            skin = (cr > (130.0 / 255.0)) & (cr < (190.0 / 255.0)) & (cb > (75.0 / 255.0)) & (cb < (135.0 / 255.0)) & ((cr - cb) > (5.0 / 255.0)) & (yv > 0.10) & (yv < 0.97)
            skin_mean = float(skin.mean())
            if skin_mean < 0.06:
                return [], np.zeros((h, w), dtype=np.float32)
    return regs, mask.astype(np.float32)
