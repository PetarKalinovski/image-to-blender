# Image to Blender

Turn a transparent PNG into an editable **Blender scene** and a **GLB** you can open in a 3D viewer. Use a GPU on [Modal](docs/modal.md) for shape generation, then run Blender scripts in order on CPU. You can also run the whole pipeline [locally](docs/local.md).

<p align="center">
  <img src="docs/showcase/expression.gif" width="47%" alt="A blond character turns, raises an eyebrow and smiles while speaking">
  <img src="docs/showcase/gaze.gif" width="47%" alt="A silver-haired character shifts her gaze, blinks and replies">
</p>

**From a still portrait to a performance.** These characters started with reconstructed heads. Their expressions come from fitted rigs and recorded motion. The [strand solver](docs/characters.md#animate-individual-strands) adds movement to 37,126 hairs as the heads turn. Godot renders the finished shots. The [character guide](docs/characters.md) explains the fitting and animation steps. The characters and recordings are separate assets.

## Try the vase

| Input PNG | Animated Blender scene |
| :---: | :---: |
| <img src="examples/vase.png" width="320" alt="Terracotta vase with spiral fluting on a transparent background"> | <img src="docs/showcase/turntable.gif" width="320" alt="Reconstructed vase with a turquoise glaze rotating under studio lights"> |

The model reconstructs the shape. [The first Blender job](examples/glaze.py) smooths the surface and applies a turquoise glaze. [The next job](examples/turntable.py) opens that scene, sets up four lights and animates a full turn. The studio floor stays in Blender. The GLB contains just the rotating vase.

### Run on Modal

With [uv](https://docs.astral.sh/uv/) and Git installed, you can try the included image without installing Blender or CUDA on your machine.

```sh
git clone https://github.com/PetarKalinovski/image-to-blender.git
cd image-to-blender
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[modal]'
img2blend run examples/vase.png --backend modal --polish \
  --job examples/glaze.py --job examples/turntable.py -o runs/vase --dry-run
```

The dry run checks the image and both scripts offline. To run the job, sign in to your own Modal workspace. Compute and storage may incur charges. Review the [model terms](NOTICE.md) and [what gets uploaded](docs/modal.md#what-crosses-the-network) first.

```sh
modal setup
img2blend run examples/vase.png --backend modal --polish \
  --job examples/glaze.py --job examples/turntable.py -o runs/vase
```

Open `runs/vase/model.blend` and press **Space** to play the turntable or **F12** to render a frame. Open `runs/vase/model.glb` in a glTF viewer to inspect the animation. The example above was rendered locally from the included PNG.

### Try Blender without an account

On Linux with Python 3.13, activate the environment above and run these commands. The sample script makes a small test mesh, so this path needs no GPU or model download. The default backend is local.

```sh
uv pip install -e '.[mesh,blender]'
python examples/sample.py
img2blend blender inputs/sample.ply --job examples/finish.py --job examples/check.py -o runs/sample
```

## Change the scene without repeating inference

The generation and Blender commands save input hashes, settings and output hashes in `manifest.json`. A combined run also saves the raw mesh before starting Blender. If you change a material or a job fails, reuse that mesh in a fresh directory.

```sh
img2blend blender runs/vase/shape.ply --backend modal --polish \
  --job examples/glaze.py -o runs/glazed
```

| Goal | Command | Result |
| --- | --- | --- |
| Reconstruct one image | `img2blend generate` | Raw PLY and generation report |
| Process an existing asset | `img2blend blender` | Editable scene, GLB and export report |
| Run both stages | `img2blend run` | All of the above |
| Prepare a portrait | `img2blend mask` and `img2blend register` | Cutout and calibrated mesh |

Each `--job` runs trusted Python in a fresh Blender process with the previous scene already open. Only run scripts and scenes you trust.

[Modal setup and data flow](docs/modal.md) · [Local CUDA and Blender](docs/local.md) · [Faces and animation](docs/characters.md) · [Tests](CONTRIBUTING.md) · [Model and media notices](NOTICE.md)
