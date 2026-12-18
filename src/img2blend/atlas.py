"""Project one or two orthographic plates onto a packed UV atlas."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xatlas
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .rig import sections, smooth


def plate(path, rear):
    with Image.open(path) as source:
        rgba = np.asarray(source.convert("RGBA"))
    if rear:
        rgba = rgba[:, ::-1]
    valid = rgba[:, :, 3] > 115
    y, x = np.nonzero(valid)
    if not len(x) or min(np.ptp(x), np.ptp(y)) < 2:
        raise ValueError("Need a nonempty foreground")
    h = float(np.ptp(y))
    mid = (float(x.min()) + x.max()) * 0.5
    nearest = distance_transform_edt(~valid, return_indices=True, return_distances=False)
    rgb = rgba[tuple(nearest)][:, :, :3].copy()
    return rgb, ((x - mid) / h, (y.max() - y) / h, mid, y.max(), h)


def band(vals, y, mask, sigma=2.3, n=180):
    idx = np.clip(np.rint(y[mask] * n).astype(int), 0, n)
    lo, hi = np.full(n + 1, np.inf), np.full(n + 1, -np.inf)
    grid = np.arange(n + 1)
    np.minimum.at(lo, idx, vals[mask])
    np.maximum.at(hi, idx, vals[mask])
    ok = np.isfinite(lo)
    if not ok.any():
        raise ValueError("Empty projection region")

    def profile(arr):
        smooth_curve = gaussian_filter1d(np.interp(grid, grid[ok], arr[ok]), sigma)
        return np.interp(y[mask] * n, grid, smooth_curve)

    return profile(lo), profile(hi)


def project(v, metadata, normals):
    x, y, z = v.T
    sx, sy, mid, bottom, h = metadata
    chunks = sections(x, y)
    ids = sections(sx, sy)
    u = np.zeros(len(v))
    opacity = np.zeros(len(v))
    for section in range(5):
        m = chunks == section
        sm = ids == section
        lo, hi = band(x, y, m)
        # Use local width and center at each height, without projecting fingers onto clothing.
        left, right = band(sx, sy, sm)
        rank = np.argsort(sy[sm])
        sl, sr = [np.interp(y[m], sy[sm][rank], b[rank]) for b in (left, right)]
        scale = np.clip((sr - sl) / np.maximum(0.005, hi - lo), 0.73, 1.25)
        t = (x[m] - 0.5 * (lo + hi)) * scale + 0.5 * (sl + sr)
        u[m] = 0.13 * x[m] + 0.87 * t
        near, far = band(z, y, m)
        depth = (z[m] - 0.5 * (near + far)) / np.maximum(0.018, far - near)
        mix = depth + 0.12 * normals[m, 2]
        opacity[m] = smooth(-0.18, 0.18, mix)
    return np.stack((mid + u * h, bottom - y * h), axis=1), opacity


def bake(mesh, front, rear, size, body, output):
    # Keep vertex IDs for rig weights, split only UV corners at chart seams.
    atlas = xatlas.Atlas()
    receiver = np.array(mesh.vertices, dtype="f4")
    if body:
        extra = np.maximum(receiver[:, 1] - 0.85, 0)
        receiver[:, [0, 2]] *= 1.0 + 2.35 * smooth(0, 0.027, extra[:, None])
        receiver[:, 1] += 2.35 * extra
    atlas.add_mesh(receiver, mesh.faces.astype("u4"))
    pack = xatlas.PackOptions()
    pack.padding = 5
    pack.resolution = size
    atlas.generate(pack_options=pack)
    lookup, faces, uv = atlas[0]
    v = mesh.vertices

    def mapping(meta):
        if body:
            return project(v, meta, mesh.vertex_normals)
        _, _, middle, bottom, h = meta
        return np.column_stack((middle + v[:, 0] * h, bottom - v[:, 1] * h)), smooth(
            -0.25, 0.25, mesh.vertex_normals[:, 2]
        )

    a, meta = plate(front, False)
    xy, opacity = mapping(meta)
    if rear:
        b, meta = plate(rear, True)
        other, _ = mapping(meta)
    else:
        # With only a front view the back is a projection, not observed colour.
        b, other = a, xy
    attrs = np.ascontiguousarray(
        np.c_[xy, other, opacity, np.zeros((len(v), 9))][lookup], dtype="f4"
    )
    out = np.zeros((size, size, 4), "uint8")
    faces = np.ascontiguousarray(faces, dtype="u4")
    uv = np.ascontiguousarray(uv, dtype="f4")
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "raster.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                Path(__file__).with_name("raster.c"),
                "-o",
                lib,
                "-lm",
            ],
            check=True,
        )
        raster = ctypes.CDLL(str(lib)).bake
        raster.restype = None

        def ptr(a):
            return ctypes.c_void_p(a.ctypes.data)

        def image(a):
            return a.shape[1], a.shape[0], ptr(a)

        raster(
            len(faces),
            ptr(faces),
            ptr(uv),
            ptr(attrs),
            *image(a),
            *image(b),
            *image(a),
            *image(a),
            size,
            ptr(out),
        )
    valid = out[:, :, 3] > 0
    if not valid.any():
        raise ValueError("Empty texture atlas")
    nearest = distance_transform_edt(~valid, return_indices=True, return_distances=False)
    Image.fromarray(out[tuple(nearest)][:, :, :3]).save(output)
    uv[:, 1] = 1 - uv[:, 1]
    return lookup[faces], uv[faces]
