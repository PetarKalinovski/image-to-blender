# Modal execution

The same CLI calls [Modal Functions](https://modal.com/docs/guide/functions) inside short-lived apps. The SDK handles container startup, logs, GPU allocation and file transport. The CLI handles the asset presets, job order and output validation. There is no long-lived deployment, pod lifecycle or SSH server to manage.

## How a run works

| Step | Where | What persists |
| --- | --- | --- |
| Validate input and scripts | Your computer | Run manifest |
| Download and check weights | Modal CPU | A named Volume shared with the GPU |
| Reconstruct the shape | Modal A10G | A local PLY, seed, bounds and generation report |
| Run the Blender scripts in order | Modal CPU | Packed Blender scene, GLB and export report |

The two compute stages have separate lifetimes. If all you need is a mesh, stop after generation. If you already have the PLY, run Blender on its own. See [the function definitions](../src/img2blend/cloud.py) and [the stage handoff](../src/img2blend/pipeline.py).

## Set up once

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[modal]'
modal setup
img2blend run examples/vase.png --backend modal --dry-run -o runs/check
```

Use the profile for the intended workspace. The dry run reads inputs and compiles job scripts locally. It makes no request to Modal. Actual remote calls can incur compute, storage and transfer charges. Review the [model terms](../NOTICE.md) before generating. The first build installs large dependencies and downloads about 7.37 GB of weights.

## Three paths

```sh
# Only the GPU stage. Bring the raw PLY back for local editing.
img2blend generate examples/vase.png --backend modal -o runs/scan

# Only Blender. No GPU, model download or model volume.
img2blend blender runs/scan/shape.ply --polish --backend modal \
  --job examples/glaze.py --job examples/turntable.py -o runs/studio

# Both stages. The scan survives a later Blender failure.
img2blend run examples/vase.png --backend modal --polish \
  --job examples/glaze.py --job examples/turntable.py -o runs/remote
```

The first generation creates a named [Volume](https://modal.com/docs/guide/model-weights) called `img2blend-shape-21`. A CPU function fetches and verifies the two public model files, then commits the volume. An [A10G function](https://modal.com/docs/guide/gpu) reloads it and generates the raw PLY. Subsequent generations verify the same cache. The volume persists until you remove it in the intended Modal workspace.

The Blender function has four CPU cores and 16 GiB of memory. It imports the model and executes each trusted job in order in one container, starting a separate background Blender process for each scene. It returns the packed blend file, GLB and report. The GPU app closes before the Blender app runs.

## What crosses the network

The client sends the project’s Python and C sources plus the selected stage inputs. Generation sends the cutout. Blender sends the model, any projection plates and the exact contents of the requested Python jobs. Never include secrets in scripts or scenes. All jobs run with the permissions of their process. The worker attaches no user-defined Modal secrets.

Inputs and results are [serialized function arguments and returns](https://modal.com/docs/guide/local-data). Large payloads can use Modal object storage. Files are buffered in memory. On a combined run the controller downloads the raw mesh, saves it locally, then uploads it for Blender. This costs bandwidth but lets you repeat only the failed stage. The persistent model volume holds weights only. Keep sensitive inputs on the local backend.

## Check your setup

The [tests](../tests/test_pipeline.py) register the Modal apps offline and run the Blender worker locally. Live cloud execution requires a configured account. Test the CPU path first by installing the mesh extra locally and creating a small sample.

```sh
uv pip install -e '.[mesh]'
python examples/sample.py
img2blend blender inputs/sample.ply --backend modal \
  --job examples/finish.py --job examples/check.py -o runs/cpu-test
cat runs/cpu-test/blender.json
```

Expect four jobs including import and export. To test GPU generation separately, run the first command under [Three paths](#three-paths) with `--resolution 384`.
