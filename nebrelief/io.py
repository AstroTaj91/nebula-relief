"""Image loading: ordinary images, FITS (one band or three), and experimental ASDF."""
import os
import numpy as np
import cv2

FITS_EXT = (".fits", ".fit", ".fts", ".fits.gz", ".fits.fz")


def _stretch(a, lo_pct=0.5, hi_pct=99.8, q=8.0):
    """asinh stretch to 0..1, the usual way to show high dynamic range astronomical data."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    x = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.arcsinh(q * x) / np.arcsinh(q)


def _read_band(path):
    p = path.lower()
    if p.endswith(FITS_EXT):
        from astropy.io import fits            # optional dependency
        with fits.open(path) as hdul:
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None and np.ndim(hdu.data) >= 2:
                    d = np.asarray(hdu.data, dtype=np.float32)
                    while d.ndim > 2:
                        d = d[0]
                    return np.flipud(d)        # FITS rows start at the bottom
        raise ValueError(f"no image data in {path}")
    if p.endswith(".asdf"):                    # EXPERIMENTAL: not yet tested against Roman flight data
        import asdf
        with asdf.open(path) as af:
            node = af.tree.get("roman", af.tree)
            return np.flipud(np.asarray(node["data"], dtype=np.float32))
    raise ValueError(f"unsupported science format: {path}")


def load_rgb01(paths):
    """Return an H x W x 3 float32 array in 0..1 (display-referred, north up as stored)."""
    paths = [paths] if isinstance(paths, str) else list(paths)
    p0 = paths[0].lower()
    if not p0.endswith(FITS_EXT + (".asdf",)):
        im = cv2.imread(paths[0], cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(paths[0])
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if len(paths) not in (1, 3):
        raise ValueError("give one science file (shown in grey) or three (red, green, blue)")
    bands = [_stretch(_read_band(p)) for p in paths]
    if len(bands) == 1:
        bands = bands * 3
    return np.dstack(bands).astype(np.float32)
