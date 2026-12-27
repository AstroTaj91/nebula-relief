"""Known surface -> image -> recovered surface. Guards against regressions, not a claim of accuracy."""
import json, os, tempfile
import numpy as np
from nebrelief import estimate_height, luminance, bake
from nebrelief.synth import make_truth, render_image, metrics


def _run(seed, dust_tau=0.0):
    z, rho = make_truth(n=384, seed=seed)
    img = render_image(z, 3.34, (0.5, 0.5), dust_tau=dust_tau, seed=seed)
    est = estimate_height(luminance(img), 3.34, (0.5, 0.5))["z_pc"]
    return metrics(est, z, rho < 1.2)


def test_shading_relief_tracks_true_relief():
    m = [_run(s) for s in range(3)]
    assert np.mean([x["r_relief"] for x in m]) > 0.35     # measured about 0.5; the old contrast mode gives about 0


def test_floor_is_pinned_under_the_star():
    z, _ = make_truth(n=256, seed=1)
    img = render_image(z, 3.34, (0.5, 0.5), seed=1)
    est = estimate_height(luminance(img), 3.34, (0.5, 0.5))["z_pc"]
    assert abs(est[128, 128] + 0.15) < 0.01


def test_bake_writes_a_scene_from_fits():
    from astropy.io import fits
    import cv2
    z, _ = make_truth(n=256, seed=2)
    img = render_image(z, 3.34, (0.5, 0.5), seed=2)[..., 0]
    with tempfile.TemporaryDirectory() as d:
        fits.PrimaryHDU(np.flipud(img)).writeto(os.path.join(d, "band.fits"))
        scene = bake({"name": "synthetic", "image": "band.fits", "field_arcmin": 30, "distance_pc": 383,
                      "star_xy": [0.5, 0.5]}, os.path.join(d, "scene"), base_dir=d)
        assert scene["depth_is_modelled"] and scene["zmax"] > scene["zmin"]
        assert cv2.imread(os.path.join(d, "scene", "depth.png")).shape == (768, 768, 3)
        assert json.load(open(os.path.join(d, "scene", "scene.json")))["generator"].startswith("nebula-relief")
