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


def test_light_source_outside_the_picture():
    z, _ = make_truth(n=384, seed=3)
    star = (0.5, -0.2)
    yy, xx = np.mgrid[0:384, 0:384].astype(np.float32)
    rho = np.hypot((xx + .5) / 384 - star[0], (yy + .5) / 384 - star[1]) * 4.88
    from nebrelief.model import prior_height
    prior = {"type": "blister", "floor_pc": 0.5, "rise_pc": 1.2, "scale_pc": 3.0}
    z = (prior_height(rho, prior) + 0.10 * (z - z.mean()) / z.std()).astype(np.float32)
    est = estimate_height(luminance(render_image(z, 4.88, star, seed=3)), 4.88, star, prior=prior)["z_pc"]
    assert est.shape == z.shape and np.isfinite(est).all()


def test_bake_wide_picture_with_light_above_it():
    import cv2
    z, _ = make_truth(n=384, seed=4)
    img = (render_image(z, 3.34, (0.5, 0.5), seed=4) * 255).astype(np.uint8)[:192]
    with tempfile.TemporaryDirectory() as d:
        cv2.imwrite(os.path.join(d, "wide.png"), img)
        scene = bake({"image": "wide.png", "star_xy": [0.5, -0.5], "prior": {"type": "blister", "floor_pc": 0.1,
                      "rise_pc": 0.3, "scale_pc": 1.0}}, os.path.join(d, "scene"), base_dir=d)
        assert scene["picture_half"] == [0.5, 0.25]
        assert abs(scene["star_xy"][1] - (-0.5 * 192 + 96) / 384) < 1e-6
