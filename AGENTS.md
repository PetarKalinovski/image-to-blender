# Image to Blender

This guide applies to the whole repository. Start with the [README](README.md) for the
user workflow and [CONTRIBUTING.md](CONTRIBUTING.md) for development setup.

## Start or resume work

- Check `git status --short --branch`, `git remote get-url origin` and
  `git log -5 --oneline`. Inspect the relevant commit with `git show --stat <commit>`.
  Identify the base and any local commits that must stay unpublished.
- Define an observable result and the failure case you need to cover. Reproduce a bug
  before fixing it. If a previous run stopped, inspect its output and logs before
  starting another worker.
- Keep the change focused. Follow the patterns in the surrounding code and leave
  unrelated edits intact. Give parallel writers separate branches and checkouts.

## Preserve the pipeline

- [CLI](src/img2blend/cli.py) — Keep the default backend local. Help and `--dry-run`
  must work without a GPU, cloud credentials or a network connection. Load optional
  dependencies only in the stage that needs them.
- [Stage handoff](src/img2blend/pipeline.py) — Keep `generate` and `blender` independently
  usable. Save the raw PLY and its manifest before Blender starts. Each trusted `--job`
  opens the previous scene in a fresh process. If a job fails, stop the chain and
  preserve the completed generation. Retry in a fresh output directory.
- [Modal](docs/modal.md) — Keep the [worker dependencies](src/img2blend/cloud.py) in
  sync with the [local extras](pyproject.toml) and [GPU requirements](src/img2blend/gpu.txt).
  Verify pinned weights on CPU and check model imports during the image build.
  Keep uploads limited to the required code and explicit inputs. Use live compute
  only when the task calls for it.
- [Characters](docs/characters.md) — Compare the same input, seed, camera and pose.
  Inspect the raw mesh before cleanup and the exported result from several angles.
  For motion, watch the full loop at normal speed and check the seam.

## Verify the change

From the repository root on Linux, use Python 3.13 for development and Blender.
The [local CUDA guide](docs/local.md) covers the separate inference environment.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev,mesh,blender,portrait,modal]'
```

Run the [CI checks](.github/workflows/test.yml) in the activated environment.

```sh
ruff check .
ruff format --check .
IMG2BLEND_TEST_BLENDER=1 python -m unittest discover -s tests -v
python -m build
```

Use small synthetic fixtures. Test the successful path and a relevant failure.
For example, the [pipeline tests](tests/test_pipeline.py) cover offline planning,
ordered jobs and a failed intermediate job. To exercise the handoff locally in a
fresh checkout, run the two jobs below. The second checks the first job's material.

```sh
python examples/sample.py
img2blend blender inputs/sample.ply --job examples/finish.py --job examples/check.py -o runs/sample
```

Check `runs/sample/blender.json` for four jobs including import and export.
Reuse the PLY and choose a new output directory on subsequent runs. Report which
checks ran locally, which ran on Modal and what remains unverified.

## Review and publish

- Keep reusable instructions in the relevant guide. Use relative links and examples
  that work from a clean clone. Follow the [model and media notices](NOTICE.md).
  Keep credentials, private inputs, weights, caches and generated scenes out of Git.
  Inspect any intended showcase media and its metadata before publishing.
- Stage explicit paths. Inspect `git diff --cached --stat`, `git diff --cached` and
  `git diff --cached --check`. Give each commit one purpose and a short title such
  as `fix(modal): check imports before GPU allocation`. Explain the reason, evidence
  and remaining limits in the body. Keep convention changes separate.
- Review the full change against the agreed base with `git diff <base>...HEAD`.
  For independent review, provide the base and tested commit, expected behavior,
  observations and gaps. Recheck after edits. Push, open a pull request or merge
  only when requested. Verify the published commit on the intended branch.
