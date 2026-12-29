"""Bake a scene folder (colour texture, depth map, scene.json) that the viewer loads."""
import json
import os
import shutil
import numpy as np
import cv2
from . import __version__
from .io import load_rgb01
from .model import estimate_height, luminance, DEFAULT_PRIOR, DEFAULT_RELIEF

PC_TO_LY = 3.2616
WORK_N, DEPTH_N = 1024, 768


def _square(rgb):
    h, w = rgb.shape[:2]
    if h == w:
        return rgb
    n = max(h, w)
    out = np.zeros((n, n, 3), rgb.dtype)
    y0, x0 = (n - h) // 2, (n - w) // 2
    out[y0:y0 + h, x0:x0 + w] = rgb
    return out


def bake(cfg, out_dir, base_dir="."):
    """cfg: dict (see examples/orion/config.json). Returns the scene dict that was written."""
    os.makedirs(out_dir, exist_ok=True)
    img = cfg["image"]
    paths = [os.path.join(base_dir, p) for p in ([img] if isinstance(img, str) else img)]
    raw = load_rgb01(paths)
    rh, rw = raw.shape[:2]
    rgb = _square(raw)
    n = rgb.shape[0]
    to8 = lambda a: cv2.cvtColor((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    side = min(n, 4096)
    cv2.imwrite(os.path.join(out_dir, "color.jpg"), cv2.resize(to8(rgb), (side, side), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    color_hi = None
    if n > 4096:
        side_hi = min(n, 8192)
        cv2.imwrite(os.path.join(out_dir, "color_hi.jpg"), cv2.resize(to8(rgb), (side_hi, side_hi), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 86])
        color_hi = "color_hi.jpg"

    field, dist = cfg.get("field_arcmin"), cfg.get("distance_pc")
    width_pc = float(dist * np.deg2rad(field / 60.0)) if (field and dist) else None
    wpc = width_pc or 1.0                                      # no distance given: lengths are in box widths
    star = cfg.get("star_xy")
    prior = cfg.get("prior") or (DEFAULT_PRIOR if star else {"type": "flat"})
    # Estimate on the picture itself (it may not be square), then pad the height map like the colour texture.
    m = max(rh, rw)
    size = lambda side: (max(1, round(side * rw / m)), max(1, round(side * rh / m)))
    small = cv2.resize(raw, size(WORK_N), interpolation=cv2.INTER_AREA)
    est = estimate_height(luminance(small), wpc * rw / m, tuple(star) if star else (0.5, 0.5), prior, cfg.get("relief"))
    cw, ch = size(DEPTH_N)
    left, top = (DEPTH_N - cw) // 2, (DEPTH_N - ch) // 2
    pad = lambda a: cv2.copyMakeBorder(cv2.resize(a, (cw, ch), interpolation=cv2.INTER_AREA), top, DEPTH_N - ch - top,
                                       left, DEPTH_N - cw - left, cv2.BORDER_REPLICATE)
    zb, dust = pad(est["z_pc"] / wpc), pad(est["dust"])
    if star:      # given as fractions of the picture (may lie outside it); the scene is the padded square
        star = [(star[0] * rw + (m - rw) / 2) / m, (star[1] * rh + (m - rh) / 2) / m]
    zmin, zmax = float(zb.min()), float(zb.max())
    if zmax - zmin < 1e-6:
        zmax = zmin + 1e-6
    q16 = np.round((zb - zmin) / (zmax - zmin) * 65535).astype(np.uint16)
    png = np.zeros((DEPTH_N, DEPTH_N, 3), np.uint8)
    png[..., 2], png[..., 1] = (q16 >> 8).astype(np.uint8), (q16 & 255).astype(np.uint8)   # R, G = 16-bit height
    png[..., 0] = np.clip(dust * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "depth.png"), png)

    scene = {
        "name": cfg.get("name", "Untitled nebula"), "credit": cfg.get("credit", ""),
        "color": "color.jpg", "color_hi": color_hi, "depth": "depth.png", "depth_n": DEPTH_N,
        "zmin": zmin, "zmax": zmax, "star_xy": star, "picture_half": [0.5 * rw / m, 0.5 * rh / m],
        "width_pc": width_pc, "width_ly": (width_pc * PC_TO_LY if width_pc else None), "distance_pc": dist,
        "depth_default": cfg.get("depth_default", 4.0),
        "depth_is_modelled": True,
        "model": {"prior": prior, "relief": {**DEFAULT_RELIEF, **(cfg.get("relief") or {})}},
        "generator": f"nebula-relief {__version__}",
    }
    with open(os.path.join(out_dir, "scene.json"), "w") as f:
        json.dump(scene, f, indent=1)
    viewer = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viewer")
    for name in ("index.html", "app.js"):
        src = os.path.join(viewer, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, name))
    return scene
