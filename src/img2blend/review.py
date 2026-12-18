"""Light every triangle of the original Hunyuan export in clay.

No decimation, registration, expression, body, animation rig or texture.
Only rotates the view and transforms the axes to the inspection camera.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import trimesh

from . import raster as mesh_review


def framing(low, high):
    """Orthographic frame used for both inspection and landmark recovery."""
    height = (high - low) * 1.091
    return height, high + height * 0.045


def render(folder, output, angles, pixels, crown=False):
    output.mkdir(exist_ok=True, parents=True)
    raw = trimesh.load(folder / "shape.ply", process=False)
    report = json.loads((folder / "shape.json").read_text())
    if "imported_sha256" not in report and (
        len(raw.vertices) != report["vertices"] or len(raw.faces) != report["faces"]
    ):
        raise ValueError("Stored counts differ from model output")
    p = np.ascontiguousarray(raw.vertices[:, [0, 2, 1]], dtype=np.float32)
    p[:, 0] *= -1
    faces = np.ascontiguousarray(raw.faces, dtype=np.int32)
    del raw
    # The inspection camera looks along -Y. Pick lighting orientation from
    # the signed volume without modifying the triangle data or file.
    volume = 0.0
    for i in range(0, len(faces), 250000):
        a, b, c = p[faces[i : i + 250000]].transpose(1, 0, 2)
        volume += np.einsum("ij,ij->", np.cross(b, c), a, dtype=np.float64)
    indices = np.ascontiguousarray(faces[:, ::-1] if volume > 0 else faces)
    normals = mesh_review.normals(p, indices)
    print(folder, len(p), len(faces), "triangles", flush=True)
    # Reuse normals and framing including the base over the whole turn.
    size, top = framing(p[:, 2].min(), p[:, 2].max())
    for angle in angles:
        image = mesh_review.render(
            (p, indices),
            angle=angle,
            size=(pixels, pixels),
            height=size,
            top=top,
            wire=0.0,
            aa=2,
            vertex_normals=normals,
        )
        image.save(output / f"{angle}.png")
        print(output / f"{angle}.png", flush=True)
    if crown:
        # Look straight down with the nose at the bottom of the frame.
        # Rotate the inspection camera's axes and normals together.
        turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
        overhead = p @ turn
        low, high = overhead.min(axis=0), overhead.max(axis=0)
        height = float(max((high - low)[[0, 2]]) * 1.1)
        image = mesh_review.render(
            (overhead, indices),
            angle=0,
            size=(pixels, pixels),
            height=height,
            top=(low[2] + high[2] + height) / 2,
            ox=-(low[0] + high[0]) / 2,
            wire=0.0,
            aa=2,
            vertex_normals=normals @ turn,
        )
        image.save(output / "crown.png")
        print(output / "crown.png", flush=True)


TURN = [*range(0, 180, 5), *range(-180, 0, 5)]


def movie(output):
    """Encode the rendered geometry in angle order, starting face-on."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        "8",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-g",
        "8",
        "-movflags",
        "+faststart",
        str(output / "turn.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for angle in TURN:
            proc.stdin.write((output / f"{angle}.png").read_bytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--angles", type=int, nargs="+", default=[0, 40, 90])
    choice.add_argument("--turn", action="store_true", help="Save 72 views and a nine-second MP4")
    parser.add_argument("--crown", action="store_true", help="Add a straight overhead view")
    parser.add_argument("--pixels", type=int, default=880)
    args = parser.parse_args()
    if args.pixels < 2 or (args.turn and args.pixels % 2):
        parser.error(
            "Supply a positive resolution of at least 2 pixels and even dimensions for video"
        )
    render(args.folder, args.out, TURN if args.turn else args.angles, args.pixels, args.crown)
    if args.turn:
        movie(args.out)
