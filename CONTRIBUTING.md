# Development

Use a Python 3.13 environment and an installed editable checkout. The integration tests create meshes in temporary directories and start real background Blender processes. They need no production inputs, network calls, cloud profile or GPU.

```sh
uv pip install -e '.[dev,mesh,blender,portrait,modal]'
ruff check .
ruff format --check .
IMG2BLEND_TEST_BLENDER=1 python -m unittest discover -s tests -v
python -m build
```

Omit the environment variable for the fast suite. Add a small generated fixture for a new file contract. Exercise both the successful handoff and a failed intermediate job. Keep imports for CUDA, bpy and Modal out of the base CLI. Keep the cloud CPU package versions in sync with the local extras.

Use fresh output folders for experiments. Keep source portraits, scans, checkpoints, model caches, editable scenes, recordings, exports and credentials out of Git. Use synthetic inputs for new examples. Review every showcase asset and its metadata before publishing. Check the staged paths and run `git diff --cached --check` before committing.
