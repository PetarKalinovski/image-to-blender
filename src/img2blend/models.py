"""Fetch exactly the two shape files in the pinned model index."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

SOURCE = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
COMMIT = "82920d643c0dc2f7bfd7255f45f62d386edfe60c"
REVISION = "0b94677654c57bb9a6b6845cd7b704ccf551d327"
BASE = f"https://huggingface.co/tencent/Hunyuan3D-2.1/resolve/{REVISION}/hunyuan3d-dit-v2-1"
FILES = {
    "config.yaml": "a9e9b66f0163a9b827d730633ac88f47fcc8e3071dcbb9ee12d88ef7537c5c6e",
    "model.fp16.ckpt": "6b519fc7242f78e9b5f47ea4d55668fe3d944a2d27332f4ca68d29a6ff603f5e",
}


def cache():
    return Path(os.environ.get("IMG2BLEND_HOME", "~/.cache/img2blend")).expanduser().resolve()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def weights(folder, download=False):
    for name, expected in FILES.items():
        target = folder / name
        if target.is_file() and digest(target) == expected:
            continue
        if not download:
            raise ValueError(f"Missing or changed {target}. Run img2blend setup --download")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as directory:
            path = Path(directory) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "4",
                    "--output",
                    str(path),
                    f"{BASE}/{name}",
                ],
                check=True,
            )
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            path.replace(target)
    return folder


def setup(download):
    root = cache()
    repo = root / "hunyuan"
    if download and not repo.exists():
        subprocess.run(["git", "clone", "--no-checkout", SOURCE, repo], check=True)
        subprocess.run(
            ["git", "-C", repo, "checkout", "--detach", COMMIT],
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
            check=True,
        )
    if not (repo / "hy3dshape" / "hy3dshape").is_dir():
        raise ValueError(f"Missing {repo}. Run img2blend setup --download")
    if (
        subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        != COMMIT
    ):
        raise ValueError(f"Expected Hunyuan3D-2.1 at {COMMIT} in {repo}")
    weights(root / "weights", download)
    print(f"Verified Hunyuan3D 2.1 source revision and shape weights in {root}")
