#!/opt/ai/venv/bin/python
"""Generate the Mosaic Restore application icon (assets/icon.png + icon-64.png)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def make_icon(size: int = 256) -> Image.Image:
    ss = 4  # supersampling for crisp anti-aliased edges
    s = size * ss
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    px = np.zeros((s, s, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    u = xx / (s - 1)
    v = yy / (s - 1)
    # Deep navy vertical gradient with subtle diagonal light.
    top = np.array([24, 38, 68], dtype=np.float32)
    bot = np.array([8, 13, 25], dtype=np.float32)
    t = np.clip(v * 0.85 + u * 0.15, 0, 1)[..., None]
    rgb = top * (1 - t) + bot * t
    glow = np.exp(-(((u - 0.28) ** 2 + (v - 0.22) ** 2) / 0.16))[..., None]
    rgb = rgb + glow * np.array([36, 80, 150], dtype=np.float32) * 0.55
    px[..., :3] = rgb
    px[..., 3] = 255

    # Rounded-square mask.
    base = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8), "RGBA")
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.23), fill=255)
    base.putalpha(mask)

    # Sphere: glowing cyan / violet gradient.
    cx, cy, r = s * 0.5, s * 0.5, s * 0.31
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    inside = d <= 1.0
    # Spherical shading + gradient from cyan (top-left) to violet (bottom-right).
    gx = np.clip((u - 0.2) / 0.6, 0, 1)[..., None]
    c1 = np.array([64, 196, 255], dtype=np.float32)
    c2 = np.array([124, 92, 255], dtype=np.float32)
    sph = c1 * (1 - gx) + c2 * gx
    # Depth light from top-left.
    light = np.clip(1.0 - 0.55 * ((u - 0.36) ** 2 + (v - 0.32) ** 2) ** 0.5 / 0.9, 0.45, 1.25)[..., None]
    sph = sph * light
    edge = np.clip((1.0 - d) * 14.0, 0, 1)[..., None]
    sph = sph * (0.55 + 0.45 * edge)

    # Longitude / latitude grid clipped to sphere.
    lon = np.arctan2(xx - cx, np.sqrt(np.maximum((yy - cy) ** 2 + 1.0, 1.0)) * 0.0 + np.abs(xx - cx) * 0 + 1.0)
    # Proper orthographic-ish grid: use normalized sphere coordinates.
    nx = (xx - cx) / r
    ny = (yy - cy) / r
    lon = np.arctan2(nx, np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 1e-6)))
    lat = np.arcsin(np.clip(ny, -1, 1))
    lw = max(1.0, s / 256.0 * 1.2)
    grid = np.zeros((s, s), dtype=np.float32)
    for k in range(-3, 4):
        if k == 0:
            continue
        xx_iso = np.sin(k * math.pi / 8.0)
        line = np.abs(nx - xx_iso) * r
        grid = np.maximum(grid, np.exp(-(line / lw) ** 2) * (np.abs(nx) <= 1))
    for k in range(-2, 3):
        if k == 0:
            continue
        yy_iso = math.sin(k * math.pi / 8.0)
        line = np.abs(ny - yy_iso) * r
        grid = np.maximum(grid, np.exp(-(line / lw) ** 2))
    grid = np.clip(grid, 0, 1) * inside
    sph = sph * (1 - 0.55 * grid[..., None]) + 255.0 * 0.55 * grid[..., None] * np.array([0.75, 0.9, 1.0])

    # Center equator/meridian highlight (warm gold).
    gold = np.array([255, 210, 110], dtype=np.float32)
    eq = np.exp(-((ny * r) / (lw * 1.1)) ** 2) * inside * (np.abs(ny) < 1)
    mer = np.exp(-((nx * r) / (lw * 1.1)) ** 2) * inside * (np.abs(nx) < 1)
    warm = np.clip(np.maximum(eq, mer) * 0.85, 0, 1)[..., None]
    sph = sph * (1 - warm) + gold * warm

    # Mosaic tiles over lower-left quadrant of the sphere (meaningful motif).
    tile_mask = np.zeros((s, s), dtype=np.float32)
    tile_levels = np.zeros((s, s), dtype=np.float32)
    nx0, ny0 = -0.78, 0.18
    cell = 0.26
    for iy in range(4):
        for ix in range(4):
            x0 = nx0 + ix * cell
            y0 = ny0 + iy * cell
            inside_tile = (nx >= x0) & (nx < x0 + cell) & (ny >= y0) & (ny < y0 + cell)
            gap = 0.035
            inside_tile &= (nx >= x0 + gap) & (nx < x0 + cell - gap) & (ny >= y0 + gap) & (ny < y0 + cell - gap)
            inside_tile &= inside & (np.sqrt((nx) ** 2 + (ny) ** 2) < 0.93)
            val = 0.35 + 0.5 * ((ix * 7 + iy * 13) % 11) / 10.0
            tile_levels[inside_tile] = val
            tile_mask[inside_tile] = 1.0
    tile_rgb = np.array([180, 225, 255], dtype=np.float32) * tile_levels[..., None] + np.array([30, 60, 130], dtype=np.float32)
    sph = sph * (1 - tile_mask[..., None]) + tile_rgb * tile_mask[..., None]

    out_rgb = px[..., :3].copy()
    out_rgb[inside] = sph[inside]
    base_arr = np.array(base)
    base_arr[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    # Re-apply rounded alpha mask + subtle outer stroke.
    base = Image.fromarray(base_arr, "RGBA")
    base.putalpha(mask)
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle(
        [int(s * 0.035), int(s * 0.035), int(s * 0.965), int(s * 0.965)],
        radius=int(s * 0.205),
        outline=(120, 170, 255, 80),
        width=max(1, int(s * 0.008)),
    )

    # Outer glow around sphere.
    glow_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.ellipse([cx - r * 1.03, cy - r * 1.03, cx + r * 1.03, cy + r * 1.03], outline=(90, 190, 255, 160), width=max(2, int(s * 0.012)))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(max(1, s * 0.008)))
    base = Image.alpha_composite(base, glow_layer)

    # Sparkle at upper-right of the sphere (restoration cue).
    spark = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(spark)
    sx0, sy0, sr = s * 0.745, s * 0.235, s * 0.095
    pts = []
    for i in range(8):
        ang = i * math.pi / 4 - math.pi / 2
        rad = sr if i % 2 == 0 else sr * 0.27
        pts.append((sx0 + math.cos(ang) * rad, sy0 + math.sin(ang) * rad))
    sd.polygon(pts, fill=(255, 241, 190, 255))
    spark_glow = spark.filter(ImageFilter.GaussianBlur(s * 0.02))
    base = Image.alpha_composite(base, spark_glow)
    base = Image.alpha_composite(base, spark)

    import numpy as np, torch
    from core.spherical import sample_erp_torch
    from adapters import get_adapter
    arr=np.asarray(base.convert('RGB'),dtype=np.uint8)
    ad=get_adapter('180-sbs-eqr')
    dirs=ad.directions(size,size)
    t=torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)/255.0).transpose(2,0,1)).unsqueeze(0)
    samp,_=sample_erp_torch(t,dirs,ad,padding_mode='border')
    out=(samp[0].detach().cpu().numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
    return Image.fromarray(out)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    icon = make_icon(256)
    icon.save(OUT / "icon.png")
    # use spherical resize via build
    import numpy as np, torch
    from core.spherical import sample_erp_torch
    from adapters import get_adapter
    def _sr(im,size):
        arr=np.asarray(im.convert('RGB'),dtype=np.uint8)
        ad=get_adapter('180-sbs-eqr'); dirs=ad.directions(size,size)
        t=torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)/255.0).transpose(2,0,1)).unsqueeze(0)
        samp,_=sample_erp_torch(t,dirs,ad,padding_mode='border')
        out=(samp[0].detach().cpu().numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
        return Image.fromarray(out)
    _sr(icon,64).save(OUT / "icon-64.png")
    _sr(icon,32).save(OUT / "icon-32.png")
    print(f"wrote {OUT / 'icon.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
