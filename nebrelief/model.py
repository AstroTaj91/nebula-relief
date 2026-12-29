"""Height model: a geometry prior plus continuous relief from image brightness.

All lengths are parsec. z is measured toward the observer; z = 0 is the plane of the
illuminating star when one is given. Filter scales are fractions of the image width so
the result does not depend on resolution.
"""
import numpy as np
import cv2

SIG_XL, SIG_LARGE, SIG_MID, SIG_FINE = 46 / 1024, 9 / 1024, 4 / 1024, 1.6 / 1024

DEFAULT_PRIOR = {"type": "blister", "floor_pc": 0.15, "rise_pc": 0.60, "scale_pc": 1.05}
DEFAULT_RELIEF = {"mode": "shading", "gain": 1.9, "mid_pc": 0.16, "fine_pc": 0.05, "dust_pc": 0.08, "fade_level": 0.06}
# mode "shading": integrate brightness along rays from the star into height (needs a star and a blister or dome prior).
# mode "contrast": brighter-than-surroundings pops forward. Looks plausible, but carries no height information in tests.


def luminance(rgb01, gamma=2.2):
    """Display RGB in 0..1 -> linear-light luminance (Rec. 709 weights)."""
    lin = np.clip(rgb01, 0, 1).astype(np.float32) ** gamma
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def remove_stars(L):
    """Suppress point sources so they do not become spikes in the relief."""
    n = L.shape[1]
    k = max(3, int(round(17 / 1024 * n)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(cv2.medianBlur(L.astype(np.float32), 5), cv2.MORPH_OPEN, se)


def _blur(a, frac):
    return cv2.GaussianBlur(a, (0, 0), max(frac * a.shape[1], 0.3))


def prior_height(rho_pc, prior):
    """Smooth large-scale shape, from published geometry rather than from the image."""
    t = prior.get("type", "flat")
    if t == "blister":      # concave cavity on a cloud face: floor behind the star, walls rise toward us
        return -prior["floor_pc"] + prior["rise_pc"] * (1.0 - np.exp(-(rho_pc / prior["scale_pc"]) ** 2))
    if t == "dome":         # near side of a shell or bubble: apex toward us at the centre
        return prior["apex_pc"] * np.sqrt(np.clip(1.0 - (rho_pc / prior["radius_pc"]) ** 2, 0.0, 1.0))
    if t == "flat":
        return np.zeros_like(rho_pc)
    raise ValueError(f"unknown prior type {t!r}")


def shading_relief(Lo, width_pc, centre_xy, prior, rho_min_pc=0.04):
    """Relief from shading. A face lit by a point star has brightness ~ (g + rho * dz/drho) / r^3,
    where g is the star's height above the local tangent plane of the prior. So brightness relative
    to the smooth trend gives the radial slope, which is integrated outward along rays from the star.
    Returns relief in parsec before the gain is applied.
    """
    h, w = Lo.shape
    c = np.log(np.maximum(_blur(Lo, 2 * SIG_FINE), 1e-4) / np.maximum(_blur(Lo, SIG_XL), 1e-4)).astype(np.float32)
    cx, cy = centre_xy[0] * w, centre_xy[1] * h
    max_r = float(np.hypot(max(cx, w - cx), max(cy, h - cy)))
    nr, nphi = w, 2 * w
    # explicit polar maps (cv2.remap) so every output pixel is defined on every OpenCV version
    rpx = ((np.arange(nr, dtype=np.float32) + 0.5) * max_r / nr)[None, :]
    phi = ((np.arange(nphi, dtype=np.float32) + 0.5) * (2 * np.pi / nphi))[:, None]
    # With the light source outside the picture, rays cross empty space before they reach it: no slope there.
    inside = 0 <= centre_xy[0] <= 1 and 0 <= centre_xy[1] <= 1
    cp = cv2.remap(c, (cx + rpx * np.cos(phi)).astype(np.float32), (cy + rpx * np.sin(phi)).astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if inside else cv2.BORDER_CONSTANT, borderValue=0)
    drho = max_r / nr * (width_pc / w)
    rho = (np.arange(nr, dtype=np.float32) + 0.5) * drho
    zp = prior_height(rho, prior)
    g = np.clip(-zp + rho * np.gradient(zp, drho), 0.03, None)
    slope = g[None, :] * np.expm1(np.clip(cp, -1.5, 1.5)) / np.maximum(rho, rho_min_pc)[None, :]
    zr = np.cumsum(slope * drho, axis=1).astype(np.float32)
    # remove radial drift. With the source outside the picture rays are long and nearly parallel, and the
    # usual width removes real relief; twice the width was chosen on synthetic tuning scenes (seeds 100-105).
    zr = zr - cv2.GaussianBlur(zr, (0, 0), sigmaX=(1.0 if inside else 2.0) * SIG_XL * w * nr / max_r, sigmaY=0.01)
    zr = cv2.GaussianBlur(zr, (0, 0), sigmaX=0.01, sigmaY=2.0)                           # calm ray-to-ray streaks
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    jr = np.clip(np.hypot(xx - cx, yy - cy) / max_r * nr - 0.5, 0, nr - 1).astype(np.float32)
    ia = (np.mod(np.arctan2(yy - cy, xx - cx), 2 * np.pi) / (2 * np.pi) * nphi - 0.5).astype(np.float32)
    out = cv2.remap(zr, jr, ia, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def estimate_height(L, width_pc=1.0, centre_xy=(0.5, 0.5), prior=None, relief=None, pin_floor=True):
    """Estimate the emitting surface z(x, y) in parsec from linear luminance L.

    centre_xy: illuminating star (or symmetry centre) in image fractions, x right, y down.
    Returns dict(z_pc, dust, fade). This is a model, not a measurement.
    """
    prior = {**DEFAULT_PRIOR, **(prior or {})} if (prior or {}).get("type", "blister") == "blister" else dict(prior)
    relief = {**DEFAULT_RELIEF, **(relief or {})}
    h, w = L.shape
    Lo = remove_stars(L)
    S_xl, S_large, S_mid, S_fine = (_blur(Lo, s) for s in (SIG_XL, SIG_LARGE, SIG_MID, SIG_FINE))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rho = np.hypot((xx + 0.5) / w - centre_xy[0], ((yy + 0.5) / h - centre_xy[1]) * h / w) * width_pc
    eps = 1e-4
    c_mid = np.log(np.maximum(S_large, eps) / np.maximum(S_xl, eps))
    c_fine = np.log(np.maximum(S_fine, eps) / np.maximum(S_large, eps))
    cy, cx = int(centre_xy[1] * h), int(centre_xy[0] * w)
    inside = 0 <= cx < w and 0 <= cy < h              # the light source may lie outside the picture
    r = max(2, int(0.006 * w))
    S0 = float(np.median(S_large[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1])) if inside else 0.0
    S0 = S0 if S0 > 1e-3 else float(np.percentile(S_large, 99))
    fade = np.clip(S_xl / (relief["fade_level"] * S0), 0, 1)      # no invented relief where there is no light
    if relief.get("mode", "shading") == "shading" and prior.get("type") in ("blister", "dome"):
        rel = relief["gain"] * shading_relief(Lo, width_pc, centre_xy, prior)
        rel = np.clip(rel, -3 * relief["mid_pc"], 3 * relief["mid_pc"])
        # The slope integral diverges as rho -> 0, and the published star-to-floor distance is the one
        # datum we trust, so the relief is faded out under the star and the floor is never re-pinned.
        ref = prior.get("floor_pc", 0.1 * prior.get("radius_pc", 1.0))
        tp = np.clip((rho - 0.2 * ref) / (0.6 * ref), 0, 1)
        rel = rel * tp * tp * (3 - 2 * tp)
        pin_floor = False
    else:
        rel = relief["mid_pc"] * np.tanh(c_mid / 0.7) + relief["fine_pc"] * np.tanh(c_fine / 0.5)
    dust = _blur(np.clip((S_mid - S_fine) / np.maximum(S_mid, eps), 0, 1), 1.2 / 1024)
    z = prior_height(rho, prior) + (rel + relief["dust_pc"] * dust) * fade
    z = _blur(z.astype(np.float32), 1.5 / 1024)
    if pin_floor and inside and prior.get("type") == "blister":
        z = z - z[cy, cx] - prior["floor_pc"]
    return {"z_pc": z.astype(np.float32), "dust": dust.astype(np.float32), "fade": fade.astype(np.float32)}
