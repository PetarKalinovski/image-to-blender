"""Command line for Hunyuan generation, scan registration and Blender."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

from .models import digest, setup
from .pipeline import run_stage, save

PRESETS = {"head": (60, 768, 0.28), "body": (50, 512, 1.75), "prop": (58, 640, 1.0)}


def parser():
    cli = argparse.ArgumentParser(prog="img2blend", description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    p = cmd.add_parser("setup", help="Verify local Hunyuan code and weights")
    p.add_argument(
        "--download", action="store_true", help="Fetch the pinned code and missing model files"
    )
    p = cmd.add_parser("mask", help="Extract a head from a neutral portrait and pixel landmarks")
    p.add_argument("input", type=Path)
    p.add_argument("landmarks", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p = cmd.add_parser("register", help="Calibrate an existing scan to its plate and landmarks")
    p.add_argument("input", type=Path, help="Raw Y-up PLY")
    p.add_argument("plate", type=Path)
    p.add_argument("landmarks", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument(
        "--eyes",
        nargs=3,
        type=float,
        default=(63, 89, 108),
        metavar=("IPD", "Y", "Z"),
        help="Pupil spacing and eye centre in mm",
    )
    for name, help_text in (
        ("generate", "Create a raw PLY only"),
        ("blender", "Process an existing mesh or Blender scene"),
        ("run", "Generate, then process in Blender"),
    ):
        p = cmd.add_parser(name, help=help_text)
        p.add_argument(
            "input",
            type=Path,
            help="RGBA image" if name != "blender" else "PLY, GLB, packed .blend or prepared NPZ",
        )
        p.add_argument("-o", "--out", required=True, type=Path, help="New run directory")
        p.add_argument("--backend", choices=["local", "modal"], default="local")
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Check inputs and print a plan without running jobs",
        )
        p.add_argument("--kind", choices=list(PRESETS), default="prop")
        if name != "blender":
            p.add_argument("--steps", type=int)
            p.add_argument(
                "--resolution", type=int, choices=[128, 192, 256, 384, 512, 640, 768, 1024]
            )
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--chunks", type=int, default=22000, help="Samples per decoder batch")
            p.add_argument(
                "--attempts",
                type=int,
                choices=range(1, 5),
                default=1,
                help="Retry rejected previews with seed + 47",
            )
        if name != "generate":
            p.add_argument(
                "--job",
                action="append",
                default=[],
                type=Path,
                help="Trusted Python file to run with bpy, repeat in order",
            )
            p.add_argument("--faces", type=int, default=58000, help="PLY triangle budget")
            p.add_argument("--height", type=float, help="PLY height in metres")
            p.add_argument(
                "--polish", action="store_true", help="Polish a prop and write a wear field"
            )
            p.add_argument("--keep-parts", action="store_true", help="Retain disconnected islands")
            p.add_argument(
                "--rig", action="store_true", help="Fit a 22-joint A-stance skeleton to a body PLY"
            )
            p.add_argument("--front", type=Path, help="Bake a front plate to UVs")
            p.add_argument(
                "--rear", type=Path, help="Optional rear view, mirrored during projection"
            )
            p.add_argument(
                "--texture-size",
                type=int,
                choices=[512, 1024, 1536, 2048, 2560, 4096],
                default=2048,
            )
    return cli


def check_image(path, cutout=False):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    lo, hi = rgba.getchannel("A").getextrema()
    if hi <= 115 or min(rgba.size) < 3:
        raise ValueError(f"Empty or tiny input {path}")
    if cutout and lo >= 115:
        raise ValueError("Supply a transparent cutout. Use img2blend mask for neutral portraits")


def plan(args):
    steps, resolution, height = PRESETS[args.kind]
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    record = {
        "command": args.command,
        "backend": args.backend,
        "kind": args.kind,
        "input": args.input.name,
        "sha256": digest(args.input),
    }
    if args.command != "blender":
        check_image(args.input, True)
        if args.steps is not None:
            steps = args.steps
        if steps <= 0 or args.chunks <= 0 or not 0 <= args.seed < 2**63:
            raise ValueError("Use positive steps and chunks, and a seed in [0, 2^63)")
        record["generate"] = {
            "kind": args.kind,
            "seed": args.seed,
            "steps": steps,
            "resolution": args.resolution or resolution,
            "chunks": args.chunks,
            "attempts": args.attempts,
        }
    if args.command != "generate":
        ext = ".ply" if args.command == "run" else args.input.suffix.lower()
        if ext not in {".ply", ".glb", ".blend", ".npz"}:
            raise ValueError("Blender input must be PLY, GLB, BLEND or NPZ")
        if args.height is not None:
            height = args.height
        if args.faces < 4 or not math.isfinite(height) or height <= 0:
            raise ValueError("Use at least four faces and a positive finite height")
        if args.rig and args.kind != "body":
            raise ValueError("--rig requires --kind body and an upright A-stance")
        if args.rear and not args.front:
            raise ValueError("--rear requires --front")
        if ext != ".ply" and (
            args.front
            or args.rig
            or args.keep_parts
            or args.polish
            or args.height is not None
            or args.faces != 58000
        ):
            raise ValueError("Mesh preparation options require a raw PLY")
        record["blender"] = {
            "input": "input" + ext,
            "height": height,
            "faces": args.faces,
            "rig": args.rig,
            "keep_parts": args.keep_parts,
            "polish": args.polish,
            "texture_size": args.texture_size,
        }
        record["plates"] = {}
        for name, path in (("front.png", args.front), ("rear.png", args.rear)):
            if path:
                check_image(path)
                record["plates"][name] = digest(path)
        record["jobs"] = []
        for path in args.job:
            content = path.read_bytes()
            compile(content, path.name, "exec")
            record["jobs"].append(
                {"name": path.name, "sha256": hashlib.sha256(content).hexdigest()}
            )
    return record


def pipeline(args):
    record = plan(args)
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    record["outputs"] = {}
    save(work / "manifest.json", record)
    source = args.input
    if "generate" in record:
        with Image.open(source) as im:
            im.convert("RGBA").save(work / "plate.png")
        hashes = run_stage(
            "generate",
            work,
            {"plate.png": work / "plate.png"},
            record["generate"],
            [],
            args.backend,
        )
        record["outputs"].update(hashes)
        source = work / "shape.ply"
        save(work / "manifest.json", record)
    if "blender" in record:
        opts = record["blender"]
        files = {opts["input"]: source}
        for key in ("front", "rear"):
            if path := getattr(args, key):
                files[key + ".png"] = path
        jobs = [p.read_bytes() for p in args.job]
        hashes = run_stage("blender", work, files, opts, jobs, args.backend)
        record["outputs"].update(hashes)
        save(work / "manifest.json", record)
    print(work / "manifest.json")


def execute(args):
    if args.command == "setup":
        setup(args.download)
    elif args.command == "mask":
        from .head_condition import condition

        if args.out.exists():
            raise FileExistsError(args.out)
        condition(args.input, args.landmarks, args.out)
    elif args.command == "register":
        from .portrait import pose, registration

        check_image(args.plate, True)
        args.out.mkdir(parents=True, exist_ok=False)
        for key, path in (
            ("shape.ply", args.input),
            ("plate.png", args.plate),
            ("landmarks.json", args.landmarks),
        ):
            shutil.copyfile(path, args.out / key)
        save(args.out / "shape.json", {"imported_sha256": digest(args.input)})
        pose(args.out, tuple(value / 1000 for value in args.eyes))
        report = registration(args.out)
        save(args.out / "registration.json", report)
        print(json.dumps(report))
    else:
        pipeline(args)


def main():
    args = parser().parse_args()
    try:
        execute(args)
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        subprocess.CalledProcessError,
        KeyError,
        SyntaxError,
    ) as exc:
        print(f"img2blend: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
