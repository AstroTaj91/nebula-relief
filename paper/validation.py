"""Reproduce the validation table: known surface -> image -> recovered surface.

Run from the repository root:  python paper/validation.py
Writes paper/validation_runs.csv and paper/validation_summary.csv.
Seeds 100-109 were used once to fix the relief gain (1.9). Seeds 200-219 are the report set.
"""
import csv, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nebrelief.model import estimate_height, prior_height, DEFAULT_PRIOR, remove_stars, luminance
from nebrelief.synth import make_truth, render_image, _hp, _corr

W, C, N = 3.34, (0.5, 0.5), 512


def one(seed, dust_tau, relief_pc):
    rng = np.random.default_rng(seed)
    z, rho = make_truth(N, W, C, 0.15, rng.uniform(0.4, 0.8), rng.uniform(0.8, 1.3), relief_pc, seed)
    L = luminance(render_image(z, W, C, dust_tau=dust_tau, seed=seed)); m = rho < 1.2
    ests = {"shading": estimate_height(L, W, C)["z_pc"],
            "contrast": estimate_height(L, W, C, relief={"mode": "contrast"})["z_pc"],
            "prior": prior_height(rho, DEFAULT_PRIOR).astype(np.float32)}
    out = {}
    for k, e in ests.items():
        out[k + "_rmse"] = float(np.sqrt(np.mean((e[m] - z[m]) ** 2)))
        if k != "prior":
            out[k + "_r_relief"] = _corr(_hp(e), _hp(z), m)
    naive = np.log(np.maximum(cv2.GaussianBlur(remove_stars(L), (0, 0), 1.6 / 1024 * N), 1e-4))
    out["naive_r_relief"] = _corr(_hp(naive), _hp(z), m)
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [{"dust_tau": t, "relief_pc": a, "seed": s, **one(s, t, a)}
            for t in (0.0, 2.0) for a in (0.05, 0.10, 0.20) for s in range(200, 220)]
    with open(os.path.join(here, "validation_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = [k for k in rows[0] if k not in ("dust_tau", "relief_pc", "seed")]
    summary = []
    for t in (0.0, 2.0):
        for a in (0.05, 0.10, 0.20):
            sel = [r for r in rows if r["dust_tau"] == t and r["relief_pc"] == a]
            row = {"dust_tau": t, "relief_pc": a}
            for k in keys:
                v = np.array([r[k] for r in sel]); row[k + "_mean"] = float(v.mean()); row[k + "_std"] = float(v.std(ddof=1))
            summary.append(row)
            print(f"dust {t:.0f} relief {a:.2f}: pattern r shading {row['shading_r_relief_mean']:+.3f} contrast {row['contrast_r_relief_mean']:+.3f} "
                  f"naive {row['naive_r_relief_mean']:+.3f} | RMS prior {row['prior_rmse_mean']:.3f} shading {row['shading_rmse_mean']:.3f} contrast {row['contrast_rmse_mean']:.3f}")
    with open(os.path.join(here, "validation_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
