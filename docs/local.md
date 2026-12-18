# Local workflow

## Blender only

Follow the [local sample](../README.md#try-blender-without-an-account) first if you already have a mesh. For a studio animation, use `--job examples/glaze.py --job examples/turntable.py` on a static PLY. The scene keeps the four lights and studio floor. Set `obj["img2blend_render_only"] = True` in a job to exclude that object from the GLB. Only the final export process applies the exclusion.

## CUDA setup

The controller and Blender can run in the same Python 3.13 environment. The model uses a separate Python 3.12 process. This keeps PyTorch, the MediaPipe detector and Blender free to use different Python and NumPy versions.

From the repository root on an NVIDIA Linux workstation with Git, curl, a C compiler and uv installed, run the following.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[mesh,blender,portrait]'
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python --index https://download.pytorch.org/whl/cu128 \
  torch==2.11.0+cu128 torchvision==0.26.0+cu128
uv pip install --python .venv-gpu/bin/python -r src/img2blend/gpu.txt
export IMG2BLEND_GPU_PYTHON="$PWD/.venv-gpu/bin/python"
img2blend setup --download
img2blend setup
```

Use the export again in a new shell. The setup command without `--download` only verifies files. It checks the upstream checkout revision and SHA-256 of both the YAML and FP16 checkpoint. The checkpoint is about 7.37 GB. The loader reads it with memory mapping, constructs the denoiser on the meta device and samples the surface in progressively finer grids. No texture model runs.

The cache defaults to `~/.cache/img2blend`. Set `IMG2BLEND_HOME` to a directory containing `hunyuan/hy3dshape/hy3dshape` and `weights/{config.yaml,model.fp16.ckpt}` to reuse a verified cache. Use a trusted upstream checkout. Set `IMG2BLEND_BLENDER_PYTHON` to another interpreter containing the bpy wheel if desired. Both Python overrides must be executable paths, preferably absolute. The mesh processing packages belong in the controller environment.

The native wheels need Linux GL and X11 libraries even in background mode. On Debian the [Modal image definition](../src/img2blend/cloud.py) lists the packages. Blender runs through bpy without opening an editor window. Optional Draco and MeshOptimizer libraries can be missing from that wheel. The exporter writes ordinary uncompressed GLB.

## Choose a preset

| Kind | Steps | Resolution | Blender height | Intended input |
| --- | ---: | ---: | ---: | --- |
| head | 60 | 768 | 0.28 m | Frontal portrait with a short neck |
| body | 50 | 512 | 1.75 m | Full figure with visible hands and feet |
| prop | 58 | 640 | 1 m | General object or equipment |

The seed defaults to 42. A 192-resolution preview checks the main connected component before fine decoding. Head and body checks compare proportions against the original production ranges. Props allow box shapes. A rejected preview stops by default. Set `--attempts 2` through `4` to retry, advancing the seed by 47 each time. Each attempt costs another inference. Lower `--resolution` to 384 or reduce `--chunks` if memory is tight. Use `--steps` and `--seed` to reproduce a chosen attempt.

```sh
img2blend generate inputs/helmet.png --steps 56 --resolution 512 --seed 42 -o runs/mask
img2blend blender runs/mask/shape.ply --height .29 --faces 92500 --polish -o runs/mask-shell
```

PLY preparation orients the largest component, removes degenerate and duplicate faces, simplifies to a triangle budget, centers X and Z and sets the ground to Y = 0. Use `--keep-parts` for disconnected geometry. `--polish` diffuses detail along similar normals and adds ridge and cavity channels to a Blender colour attribute called Wear. `--front` uses xatlas and a C rasterizer to project colour into packed UVs with filled gutters. The optional rear view is horizontally reversed into front coordinates. A single view repeats colour on the unseen surface. This is a projection with no learned PBR completion.

## Chain Blender jobs

The import step writes a packed scene. Each `--job file.py` receives that scene open in a fresh Python process with bpy available. Apply changes directly to the scene. The runner packs and saves it for the next job. The final process exports glTF and the controller checks that the GLB contains triangles. The last editable scene is retained. The process working directory and intermediate scenes are temporary.

```sh
img2blend blender runs/mask-shell/model.blend --job examples/finish.py \
  --job examples/check.py -o runs/mask-look
```

Pass self-contained scripts and packed files. The examples use scene names and materials to communicate across processes. A failure leaves the run manifest and any completed generation stage intact. Fix the job and run `img2blend blender` against the retained PLY in a fresh directory. Inspect `blender.json` for the number of jobs, triangles, images, skins and animations. Triangle counts can fall below the budget.
