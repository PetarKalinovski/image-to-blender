"""File contracts shared by the local and Modal workers."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from .models import digest

HERE = Path(__file__).resolve().parent
INPUTS = {
    "input.ply",
    "input.glb",
    "input.blend",
    "input.npz",
    "front.png",
    "rear.png",
    "plate.png",
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check_glb(path):
    """Check container lengths and require triangles, even after custom jobs."""
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("Truncated GLB")
        magic, version, length, n, kind = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF"
            or version != 2
            or length != path.stat().st_size
            or kind != b"JSON"
            or n > length - 20
        ):
            raise ValueError("Invalid glTF 2.0 container")
        doc = json.loads(stream.read(n))
    triangles = 0
    for mesh in doc.get("meshes", []):
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) == 4:
                idx = primitive.get("indices", primitive["attributes"]["POSITION"])
                triangles += doc["accessors"][idx]["count"] // 3
    if not triangles:
        raise ValueError("No triangles in exported GLB")
    return {
        "triangles": triangles,
        "skins": len(doc.get("skins", [])),
        "animations": len(doc.get("animations", [])),
        "images": len(doc.get("images", [])),
    }


def generate(work, settings):
    """Give the GPU its own process, so the whole model is released before Blender."""
    python = os.getenv("IMG2BLEND_GPU_PYTHON", sys.executable)
    env = {
        **os.environ,
        "PYTHONPATH": str(HERE.parent),
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    subprocess.run(
        [python, "-m", "img2blend.shape", str(work), json.dumps(settings)], env=env, check=True
    )
    return ["shape.ply", "shape.json"]


def blender(work, settings, scripts):
    """Load once, then hand each job the previous job's saved scene."""
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        tmp = Path(scratch)
        source = work / settings["input"]
        if source.suffix == ".ply":
            from .mesh import prepare

            def optional(name):
                path = work / name
                return path if path.is_file() else None

            source = prepare(source, tmp, settings, optional("front.png"), optional("rear.png"))
        if source.suffix == ".npz":
            from .speech import validate

            validate(source)
        python = os.getenv("IMG2BLEND_BLENDER_PYTHON", sys.executable)

        def step(target, script=None):
            nonlocal source
            print(f"Blender: {source.name} -> {target.name}", flush=True)
            command = [python, str(HERE / "blender_worker.py"), str(source), str(target)]
            subprocess.run(
                command + ([str(script)] if script else []),
                cwd=tmp,
                env={
                    **os.environ,
                    "BLENDER_USER_CONFIG": str(tmp / "config"),
                    "XDG_CONFIG_HOME": str(tmp / "config"),
                },
                check=True,
            )
            if not target.is_file() or not target.stat().st_size:
                raise ValueError(f"Blender did not produce {target.name}")
            source = target

        step(tmp / "00.blend")
        for i, content in enumerate(scripts, 1):
            path = tmp / f"job-{i:02}.py"
            path.write_bytes(content)
            step(tmp / f"{i:02}.blend", path)
        scene = source
        step(tmp / "model.glb")
        stats = check_glb(source)
        if settings["rig"] and not stats["skins"]:
            raise ValueError("Missing skin after export")
        if (work / "front.png").exists() and not stats["images"]:
            raise ValueError("Missing baked colour after export")
        save(work / "blender.json", dict(stats, jobs=len(scripts) + 2))
        scene.replace(work / "model.blend")
        source.replace(work / "model.glb")
    return ["model.blend", "model.glb", "blender.json"]


def execute(stage, work, settings, scripts):
    if stage == "generate":
        return generate(work, settings)
    if stage == "blender":
        return blender(work, settings, scripts)
    raise ValueError(f"Unknown stage {stage}")


def isolated(stage, files, settings, scripts):
    """Remote entry point. Transport file contents without client directories."""
    if not files.keys() <= INPUTS or (stage == "blender" and settings["input"] not in files):
        raise ValueError("Unexpected job inputs")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name, data in files.items():
            (work / name).write_bytes(data)
        names = execute(stage, work, settings, scripts)
        return {name: (work / name).read_bytes() for name in names}


def run_stage(stage, work, inputs, settings, scripts, backend):
    """Copy only explicit inputs and publish complete stages. Retain a completed scan on failure."""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        for name, path in inputs.items():
            if name not in INPUTS:
                raise ValueError(name)
            import shutil

            shutil.copyfile(path, scratch / name)
        if backend == "modal":
            from .cloud import remote

            payload = {name: (scratch / name).read_bytes() for name in inputs}
            result = remote(stage, payload, settings, scripts)
            expected = (
                {"shape.ply", "shape.json"}
                if stage == "generate"
                else {"model.blend", "model.glb", "blender.json"}
            )
            if result.keys() != expected:
                raise ValueError("Incomplete Modal output")
            names = sorted(result)
            for name in names:
                (scratch / name).write_bytes(result[name])
        else:
            names = execute(stage, scratch, settings, scripts)
        if stage == "blender":
            check_glb(scratch / "model.glb")
        hashes = {name: digest(scratch / name) for name in names}
        for name in names:
            (scratch / name).replace(work / name)
        return hashes
