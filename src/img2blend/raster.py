"""Render orthographic technical views directly from mesh vertices.

No scene import, skinned mesh, armature, animation or material evaluation.
"""

import ctypes
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(None)
def rasterizer():
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work) / "inspect.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("mesh_raster.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).project
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2 + [ctypes.c_float, ctypes.c_void_p]
    fn.restype = None
    return fn


def normals(p, t):
    a, b, c = p[t].transpose(1, 0, 2)
    face = np.cross(c - a, b - a)
    n = np.zeros_like(p)
    for col in t.T:
        np.add.at(n, col, face)
    return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1.0e-8)


def render(
    mesh,
    angle=90,
    size=(430, 650),
    height=600,
    top=None,
    limit=2000,
    ox=0.0,
    wire=0.27,
    colors=None,
    aa=2,
    vertex_normals=None,
):
    p, tri = mesh
    t = math.radians(angle)
    right = np.array((-math.cos(t), math.sin(t), 0.0))
    eye = np.array((math.sin(t), math.cos(t), 0.0))
    up = np.array((0.0, 0.0, 1.0))
    w, h = (v * aa for v in size)
    if top is None:
        top = p[:, 2].max() + 26.0
    n = normals(p, tri) if vertex_normals is None else vertex_normals
    light = -0.39 * right + 0.47 * eye + 0.79 * up
    shade = (
        0.21
        + 0.58 * np.clip(n @ light, 0.0, 1.0)
        + 0.16 * np.clip(n @ eye, 0.0, 1.0)
        + 0.12 * (1.0 - np.abs(n @ eye)) ** 4
    )
    scale = h / height
    vertex = np.ascontiguousarray(
        np.column_stack(
            (
                (p @ right - ox) * scale + (w - 1) * 0.5,
                (top - p[:, 2]) * scale - 0.5,
                p @ eye,
                shade,
                np.zeros(len(p)) if colors is None else colors,
                p[:, 0],
            )
        ),
        np.float32,
    )
    tri = np.ascontiguousarray(tri, np.int32)
    pix = np.zeros((h, w, 4), np.float32)
    pix[:, :, 0] = -1.0e6
    rasterizer()(w, h, len(tri), vertex.ctypes.data, tri.ctypes.data, float(limit), pix.ctypes.data)
    mask = pix[:, :, 0] > -1.0e5
    img = np.zeros((h, w, 3), np.float32) + [21, 30, 39]
    shade = pix[:, :, 1][mask]
    shade *= 1.0 - wire * np.maximum(0.0, 1.0 - pix[:, :, 2][mask] / (0.55 * aa))
    color = np.array([176.0, 211.0, 231.0]) + pix[:, :, 3][mask, None] * np.array(
        [76.0, -14.0, -92.0]
    )
    img[mask] = np.array([6.0, 12.0, 18.0]) + shade[:, None] * color
    return Image.fromarray(np.clip(img, 0.0, 255.0).astype(np.uint8)).resize(
        size, Image.Resampling.LANCZOS
    )
