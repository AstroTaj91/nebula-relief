# nebula-relief

Turn one image of an emission nebula into an interactive 3D scene that runs in any WebGL2 browser.

**DOI:** [10.5281/zenodo.25728624](https://doi.org/10.5281/zenodo.25728624) (paper and archive, all versions)

**Live demo (Orion Nebula):** https://orion-nebula-3d.vercel.app (the unchanged v0.1.0 output is kept at https://orion-nebula-3d.vercel.app/v0.1/)

**Status: v0.1.0, early.** The depth in every scene is a *model*, not a measurement. Read "What is and is not tested" before you rely on it.

## What it does

1. **Bake** (Python): image + a few numbers -> colour texture, 16-bit height map, `scene.json`.
2. **View** (static web page): a ray-marched glowing sheet over an opaque cloud, a volumetric haze, and a GPU particle wind that collides with the surface. Orbit, zoom, tap the clouds.

## Quick start

```bash
git clone https://github.com/AstroTaj91/nebula-relief
cd nebula-relief
pip install -e ".[fits,test]"
nebrelief bake examples/orion/config.json --out scene_orion
nebrelief serve scene_orion        # open http://127.0.0.1:8000
```

The `scene_orion/` folder is self-contained. Copy it to any static host to share it.

## Use your own image

Copy `examples/orion/config.json` and change:

| Key | Meaning |
| --- | --- |
| `image` | One image file (JPEG, PNG, TIFF), one FITS file, or three FITS files as `[red, green, blue]` |
| `field_arcmin`, `distance_pc` | Field of view and distance. Leave both out if unknown; lengths are then in box widths |
| `star_xy` | The illuminating star, as fractions of the image (x right, y down). It may lie outside the image (values below 0 or above 1); that case is less accurate (pattern r about 0.38 to 0.44 in synthetic tests). Leave out if there is none |
| `prior.type` | `blister` (cavity on a cloud face), `dome` (near side of a shell), or `flat` |
| `prior.floor_pc` etc. | Geometry from the literature for your object |
| `relief.mode` | `shading` (default with a star) or `contrast` |

Non-square images are estimated as they are and padded to a square for the viewer; `scene.json` records `picture_half` so a viewer can trim the padding.

## How the depth is built

- A smooth **prior** from published geometry sets the large-scale shape.
- **Shading relief**: a face lit by a point star has brightness that depends on its slope toward the star. The tool turns brightness into radial slope and integrates it outward along rays from the star.
- Relief is faded out where there is no light and directly under the star.

## What is and is not tested

Synthetic test (`paper/validation.py`): known surface -> rendered image -> recovered surface, 20 scenes per row, seeds 200-219.

| True relief (pc) | Pattern r, shading | Pattern r, contrast | RMS error prior only (pc) | RMS error prior + shading (pc) |
| --- | --- | --- | --- | --- |
| 0.05 | 0.50 ± 0.02 | -0.05 ± 0.02 | 0.089 | 0.087 |
| 0.10 | 0.44 ± 0.04 | -0.06 ± 0.03 | 0.141 | 0.138 |
| 0.20 | 0.42 ± 0.06 | -0.07 ± 0.04 | 0.258 | 0.251 |

So the shading step gets the *pattern* of the relief partly right and barely changes absolute height, which the prior controls.

Not tested yet: comparison with any published 3D model of a real nebula; FITS files from an archive (only a synthetic FITS file); the ASDF reader for Roman data (never run on a real file); the `dome` prior; frame rates on phones.

## Known limits

One surface only (no overhangs or free-standing pillars), one illuminating star, stars are painted on the surface, press images are not photometric.

## Prior work

This builds on ideas from Nadeau et al. 2001 (Orion for the Hayden Planetarium), Summers et al. 2018 (Flight Through the Orion Nebula), Magnor et al. 2005, Wenger et al. 2012, Steffen et al. 2011 (Shape), and depth tools for astrophotography such as StarTools Stereo 3D and DeepParallax. See the paper draft for links.

## Paper

`paper/relief-volumes-paper.pdf` describes the method, the validation and the limits. It is published on Zenodo: https://doi.org/10.5281/zenodo.25728624

## Credits

Example image: NASA, ESA, M. Robberto (STScI/ESA) and the Hubble Space Telescope Orion Treasury Project Team.
Built by Taj Sarin (Tempus Innovation) with Claude (Anthropic).

## License

MIT for the code (see LICENSE). The Orion example image is not covered by the MIT license; it belongs to its credited authors and keeps their credit line.

## Citing

Sarin, T. (2026). Relief volumes: interactive 3D nebula rendering from a single image. Zenodo. https://doi.org/10.5281/zenodo.25728624

See also `CITATION.cff`.
