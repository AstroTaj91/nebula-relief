"""Synthetic scenes with a known 3D surface, for testing how well depth is recovered.

Forward model: a point star lights an opaque cloud face. Surface brightness of the thin
ionized layer follows the incident flux cos(theta)/r^2, seen with limb brightening 1/n_z,
then tone-compressed like a press image, with optional foreground dust, noise and stars.
"""
import numpy as np
import cv2


def grf(n, slope, seed, kmin=2.0):
    """Gaussian random field, power spectrum ~ k^-slope, unit standard deviation."""
    rng = np.random.default_rng(seed)
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n))
    amp = np.where(k >= kmin, np.maximum(k, 1e-6) ** (-slope / 2.0), 0.0)
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * amp).real
    return ((f - f.mean()) / f.std()).astype(np.float32)


def make_truth(n=512, width_pc=3.34, star_xy=(0.5, 0.5), floor_pc=0.15, rise_pc=0.6, scale_pc=1.05,
               relief_pc=0.10, seed=0):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rho = np.hypot((xx + 0.5) / n - star_xy[0], (yy + 0.5) / n - star_xy[1]) * width_pc
    z = -floor_pc + rise_pc * (1 - np.exp(-(rho / scale_pc) ** 2)) + relief_pc * grf(n, 3.0, seed)
    cy, cx = int(star_xy[1] * n), int(star_xy[0] * n)
    z = z - z[cy, cx] - floor_pc                      # star sits floor_pc above the surface, as published
    return z.astype(np.float32), rho


def render_image(z_pc, width_pc, star_xy, dust_tau=0.0, noise=0.01, n_stars=150, seed=0):
    """Return a display-referred grey RGB image in 0..1 of the lit surface seen face on."""
    n = z_pc.shape[0]
    rng = np.random.default_rng(seed + 1000)
    px = width_pc / n
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    dx, dy = ((xx + 0.5) / n - star_xy[0]) * width_pc, ((yy + 0.5) / n - star_xy[1]) * width_pc
    gy, gx = np.gradient(z_pc, px)
    norm = np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    nx, ny, nz = -gx / norm, -gy / norm, 1.0 / norm
    sx, sy, sz = -dx, -dy, -z_pc                      # surface point -> star (star at z = 0)
    r = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    cos_t = np.clip((nx * sx + ny * sy + nz * sz) / r, 0.0, None)
    S = cos_t / r ** 2 / np.maximum(nz, 0.25)
    if dust_tau > 0:                                  # foreground lanes: darkening that says nothing about height
        lanes = np.clip(grf(n, 2.6, seed + 7, kmin=4.0) - 0.4, 0, None)
        S = S * np.exp(-dust_tau * lanes / max(lanes.max(), 1e-6) * 2.0)
    S = S / np.percentile(S, 99.9)
    disp = np.arcsinh(30.0 * np.clip(S, 0, 1.5)) / np.arcsinh(30.0)      # press-image style compression
    stars = np.zeros((n, n), np.float32)
    for _ in range(n_stars):
        stars[rng.integers(0, n), rng.integers(0, n)] = rng.uniform(0.5, 4.0)
    disp = disp + cv2.GaussianBlur(stars, (0, 0), 1.2) * 6.0 + rng.normal(0, noise, (n, n))
    g = np.clip(disp, 0, 1).astype(np.float32) ** (1 / 2.2)             # the estimator undoes display gamma
    return np.dstack([g, g, g])


def _hp(a, frac=46 / 1024):
    return a - cv2.GaussianBlur(a.astype(np.float32), (0, 0), frac * a.shape[1])


def _corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-20))


def metrics(z_est, z_true, mask):
    """Total and relief-only correlation with the truth, and RMS error in parsec."""
    return {"r_total": _corr(z_est, z_true, mask), "r_relief": _corr(_hp(z_est), _hp(z_true), mask),
            "rmse_pc": float(np.sqrt(np.mean((z_est[mask] - z_true[mask]) ** 2)))}
