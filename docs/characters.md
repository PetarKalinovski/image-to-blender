# From a scan to a performance

The two portraits in the README were rendered in Godot using custom rigs, solved facial motion, eye controls, hair simulation and studio lighting. The faces share a portrait lens, a warm key and a cool fill. The characters, motion recordings and renderer are separate from the tools here.

There are three distinct inputs to this workflow. A neutral scan describes a surface. A donor defines the skin topology, weights, eyes, mouth and expression targets. A performance defines the changing values of those targets. A PLY alone contains no expression or speech data.

## Prepare a headshot

Use one upright, front-facing subject with a relaxed closed mouth, clear jaw, both ears, the full crown and a short length of uncovered neck. Leave at least 102 pixels between the pupils. Use a plain background or transparency. Keep hair pulled back for the primary scan. Make another scan if you want an independent reference for loose hair.

The optional detector runs separately on Python 3.12. From the project root with the [local environment](local.md) active, run the following. Skip the detector if you already have 478 matching MediaPipe points in pixel coordinates.

```sh
uv pip install -e '.[mesh,portrait]'
uv venv --python 3.12 .venv-landmarks
uv pip install --python .venv-landmarks/bin/python -e . mediapipe==0.10.21
.venv-landmarks/bin/python -m img2blend.measure inputs/neutral.png --strict --records runs/marks
img2blend mask inputs/neutral.png runs/marks/neutral.json -o runs/plate.png
```

Inspect the alpha around the hairline and chin. The mask keeps the original RGB and camera coordinates. Supply this plate to either backend.

```sh
img2blend generate runs/plate.png --kind head -o runs/raw
python -m img2blend.review runs/raw runs/views --angles 0 45 90 -45 -90 --crown
img2blend register runs/raw/shape.ply runs/raw/plate.png runs/marks/neutral.json \
  --eyes 63 89 108 -o runs/registered
```

The review uses a software rasterizer built with `cc`. Use `--turn` instead of `--angles` for 72 views and an FFmpeg movie. Review full geometry before decimation. The registration uses metres, +Y up and +Z forward. The three eye values are pupil spacing, eye height above the head joint and cornea depth in millimetres. The numbers above are examples. Measure these distances on your own donor.

`rest.npz` stores vertices, faces, projection coordinates, landmarks, scale and camera transform. `registration.json` checks silhouette overlap, nose displacement and depth. These measurements catch mismatched plates and scale errors. Inspect the actual profile and expressions separately.

## Fit an articulated donor

Use one connected, already aligned head skin in the same joint space as the registered scan. Supply a NumPy archive with the following arrays.

| Key | Shape | Meaning |
| --- | --- | --- |
| `v` | N × 3 | Neutral vertices in metres |
| `f` | F × 3 | Zero-based integer triangle indices |
| `contact` | N | Scan confidence from 0 to 1. Fit command only |
| `delta` | K × N × 3 | Optional relative expression displacements in metres |
| `score` | T × K | Per-frame weights from −1 to 1 |
| `fps` | scalar | Integer frame rate for the animation |

Use all three motion fields together. Give visible skin high contact weights, taper around the eyelid and lip loops and set the mouth interior and lower neck to zero. The confidence mask controls attraction. Neighbouring vertices still share a smooth displacement field. Keep separate dental and eye meshes out of this solve. Verify their placement after fitting.

```sh
python -m img2blend.fitting runs/registered inputs/donor.npz runs/fitted.npz
img2blend blender runs/fitted.npz -o runs/actor
```

This operation fits positions while preserving indices and any supplied relative morphs. The solver checks the outer wall of the scan, smooths displacements over progressively smaller radii and rejects reversed triangles. A dense raw reconstruction, even one resembling the donor, can contain folds or an inner wall that make it unsuitable as animation topology. Inspect the fitted result in profile and at lip closure before reusing a take. The portable NPZ route produces a geometry and animation study. Skin shading and hair are separate steps.

For a higher-resolution exterior, call `img2blend.fitting.prepare(folder, measure)` first. The callback receives the frontal clay PNG and the destination JSON path. Run the same detector on that image and write the matching pixel landmarks. The cached target is bound to the PLY and registered pose by SHA-256.

## Reuse individual stages

| Module | Use |
| --- | --- |
| [head_join](../src/img2blend/head_join.py) | Fit unequal neck rings, preserve attribute maps and weld matching seams. [Synthetic example](../tests/test_head_join.py) |
| [facial_profile](../src/img2blend/facial_profile.py) | Transfer the lower lip and chin profile, then distribute speech motion around the fitted fold. This helper uses vertex-major deltas, so transpose the first two axes when using the NPZ format. [Tests](../tests/test_facial_profile.py) |
| [hair](../src/img2blend/hair.py) | Check crown coverage before filling holes, measure the radial shell in millimetres and steer guide strokes along highlights. [Tests](../tests/test_hair.py) |
| [rig](../src/img2blend/rig.py) | Estimate the body joints and diffuse skin weights over connected surfaces |
| [speech](../src/img2blend/speech.py) | Compress solved vertex samples into a shared expression basis and curves |

To make your own morph animation from a solved point sequence, use the original mesh vertex order throughout. Include landmarks on the lips, lids, forehead and jaw.

```python
import numpy as np
from img2blend.speech import compress

with np.load("inputs/solve.npz") as data:
    offsets = data["frames"] - data["v"][None, :, :]
    modes, curves, report = compress(offsets, data["landmarks"], rank=24)
    np.savez("runs/line.npz", v=data["v"], f=data["f"], delta=modes, score=curves, fps=30)
print(report)
```

Here `frames` contains T × N × 3 vertex positions and `landmarks` contains integer vertex IDs. The report measures retained variance and 95th percentile landmark error in millimetres. Run `img2blend blender runs/line.npz -o runs/line` to key the shape weights in Blender and export the animation.

## Animate individual strands

A head turn first moves the roots. The tips lag behind and settle at different rates. The two portraits use the same [spring solver](../src/img2blend/strands.py) on 21,235 and 15,891 strands respectively. The solver runs offline. A shader applies the resulting offsets to the visible strands and updates their lighting directions. The head rig and the fine motion of the fibres are separate layers.

Store the rest curves in head space in metres, ordered from root to tip. Concatenate the points and mark where each strand starts. Append the total point count as the final offset. This example bends two strands under a brief gust and lets them settle.

```python
import numpy as np
from img2blend.strands import StrandDynamics

points = [
    [0, 0, 0],
    [0, -0.03, 0.01],
    [0, -0.065, 0.015],
    [0.01, 0, 0],
    [0.01, -0.025, 0.005],
    [0.012, -0.04, 0.01],
]
hair = StrandDynamics(points, [0, 3, 6], frequency=[2.1, 3.8], travel=[0.018, 0.006])
hair.group(strength=0.6, radius=0.025)
frames = []
for tick in range(120):
    hair.step(1 / 60, [4.0 if tick < 20 else 0.0, 0, 0])
    frames.append(hair.positions())
motion = np.stack(frames)  # 120 frames × 6 points × 3 coordinates
```

Pass one acceleration vector in m/s² for the whole groom or an array with one vector per strand. For the portraits, the input combines head acceleration, the change in gravity relative to the upright pose and a gust that varies across the head. Exposed tips move farther than the strands in the knot. The optional `group()` call lets nearby fibres share some motion. It compares tip positions, directions and the curve above each tip. Use a smaller strength for flyaways.

Each strand has one damped bending mode. The solver keeps the root fixed and projects each segment back to its rest length. It returns point positions for a renderer or curve cache. It does not create hair geometry, handle collisions or automatically export a groom to GLB. The portrait renderer adds separate clearance checks at the forehead and cheeks. See [the tests](../tests/test_strands.py) for pinning, damping and length preservation.
