"""Fit a speaking mesh to a fixed, image-conditioned head.

The scan is the target, including the underside of its jaw. Only one
uniform scale and a translation are allowed on that target. All other
deformation applies to the actor's animated topology. Distances in the
solver use millimetres at a reference pupil spacing of 63 mm.
"""

from __future__ import annotations

import hashlib

import igl
import numpy as np
from numpy.linalg import norm
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu

from .head_condition import load_points
from .rig import smooth as ramp

TARGET = "fixed-face.npz"
ORIGIN = np.array([0.0, 89.0, 108.0])
CENTRE = np.array([0.0, 50.0, 33.0])
RENDER_SIZE = 880


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registration(data, clay, low, high):
    """Recover the common face scale from a frontal render of the raw shape.

    The bounding box also contains the hair and truncated neck. Scaling by
    it alone placed the lips nearly a centimetre too high on the sixth study.
    Exclude the irises. The clay has closed eyelids and no eyeballs.
    """
    from .review import framing

    size, top = framing(low, high)
    xy = (clay - [(RENDER_SIZE - 1) * 0.5, -0.5]) * [1.0, -1.0] * (size / RENDER_SIZE)
    xy[:, 1] += top
    source = data["matrix"]
    generated = xy * source[0, 0] + source[:2, 3]
    portrait = (data["landmarks"] - data["origin"]) * [data["pitch"], -data["pitch"]]
    corners = [33, 133, 362, 263]
    start = generated[corners].mean(0)
    end = portrait[corners].mean(0)
    ratios = []
    for group in ([1], [61, 291, 13, 14], [152], [172, 397]):
        span = generated[group, 1].mean() - start[1]
        if abs(span) > 0.005:
            ratios.append((portrait[group, 1].mean() - end[1]) / span)
    for group in (corners, [172, 397], [234, 454]):
        ratios.append(
            norm(np.ptp(portrait[group], axis=0)) / norm(np.ptp(generated[group], axis=0))
        )
    scale = np.median(ratios)
    if not 0.80 < scale < 1.28:
        raise ValueError("Check the scan and its portrait before fitting the animation rig")
    shift = np.zeros(3)
    shift[:2] = end - start * scale
    placed = data["v"] * scale + shift
    socket = []
    for pos in portrait[[468, 473]]:
        inside = norm(placed[:, :2] - pos, axis=1) < 0.005
        if not inside.any():
            raise ValueError("Missing surface at one or both eye sockets")
        socket.append(placed[inside, 2].max())
    shift[2] = data["eyes"][2] - np.mean(socket)
    matrix = source.copy()
    matrix[:3] *= scale
    matrix[:3, 3] += shift
    return matrix, placed + [0.0, 0.0, shift[2]]


def compact(v, f):
    ids, inverse = np.unique(f, return_inverse=True)
    return v[ids], inverse.reshape(-1, 3).astype(np.int64)


def outside(vertices, faces):
    """Index the exterior triangles, excluding the inner wall of a hollow scan.

    Check orientation, then visibility from beyond the head. A nearest point
    query on both walls often lands several millimetres inside the cheek.
    """
    x, y, z = vertices.T
    region = (y > -64.0) & (y < 157.0) & (z > 17.0) & (abs(x) < 90.0)
    v, f = compact(vertices, faces[region[faces].any(axis=1)])
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    sign = np.sign(np.einsum("ij,ij->", a, n))
    f = f[(np.einsum("ij,ij->i", n, a - CENTRE) * sign) > 0.0]
    mid = v[f].mean(axis=1)
    ray = mid - CENTRE
    tree = igl.AABB()
    tree.init(v, f)
    hit, distance, _ = tree.intersect_ray_first(v, f, mid + 0.37 * ray, -ray)
    # Some builds return uninitialised distances on a miss. Never use those.
    keep = (hit >= 0) & np.isfinite(distance) & (distance >= 0.364)
    if not keep.any():
        raise ValueError("Cannot identify a visible outer surface on the scan")
    return compact(v, f[keep])


def prepare(folder, measure):
    """Cache the high resolution exterior alongside its exact input and camera."""
    import trimesh

    from .review import render

    ply, output = folder / "shape.ply", folder / TARGET
    source_hash = digest(ply)
    pose_hash = digest(folder / "rest.npz")
    if output.exists():
        with np.load(output) as previous:
            if str(previous["ply"]) == source_hash and str(previous["pose"]) == pose_hash:
                return
    camera = folder / "fixed-camera"
    render(folder, camera, [0], RENDER_SIZE)
    measure(camera / "0.png", camera / "points.json")
    raw = trimesh.load(ply, process=False)
    with np.load(folder / "rest.npz") as data:
        transform, guides = registration(
            data, load_points(camera / "points.json"), *raw.bounds[:, 1]
        )
        centre = data["eyes"]
        pitch = norm(data["landmarks"][468] - data["landmarks"][473]) * data["pitch"]
        # Store the face in the same canonical frame as the articulated mesh.
        points = raw.vertices * transform[0, 0] + transform[:3, 3]
        v, f = outside((points - centre) * (63.0 / pitch) + ORIGIN, raw.faces)
    np.savez_compressed(
        output, v=v, f=f, matrix=transform, envelope=guides, ply=source_hash, pose=pose_hash
    )
    print("FIXED FACE", folder.name, len(f), "exterior triangles", flush=True)


def interpolation(points, mass, sigma):
    """Smooth a 3D displacement field in space, including across the nostril rim.

    Trilinear splatting followed by normalized convolution moves neighbouring
    points together regardless of the local number of loops on the rig.
    """
    pitch = sigma * 1.125
    local = (points - points.min(0)) / pitch + 2.0
    base = local.astype(int)
    span = base.max(0) + 4
    fract = local - base
    shift = np.array(list(np.ndindex(2, 2, 2)))
    corners = (base[:, None, :] + shift[None, :, :]).reshape(-1, 3)
    weight = np.where(shift[None, :, :] > 0, fract[:, None, :], 1.0 - fract[:, None, :]).prod(2)
    grid = np.ravel_multi_index(corners.T, span)
    samples = np.repeat(np.arange(len(points)), 8)
    matrix = coo_matrix((weight.ravel(), (grid, samples)), shape=(span.prod(), len(points))).tocsr()

    def field(delta):
        value = np.column_stack([mass, delta * mass[:, None]])
        img = (matrix @ value).reshape((*span, 4))
        img = gaussian_filter(img, (sigma / pitch,) * 3 + (0,), mode="constant", truncate=2.76)
        result = matrix.T @ img.reshape((-1, 4))
        return result[:, 1:] / np.maximum(result[:, :1], 1.0e-6)

    return field


def edges(points, faces, offset, confidence):
    """Continue the displacement under the ears and jaw toward the fixed neck.

    Relax the displacement at the edge of the observed area. Smoothing the
    final vertices directly would round off the corner of the jaw again.
    """
    x, y, z = points.T
    side = abs(x)
    lateral = ramp(63.0, 32.0, z) * ramp(38.0, 61.0, side)
    reach = np.maximum.reduce(
        [lateral, 0.7 * ramp(135.0, 154.0, y), ramp(46.0, 27.0, z), ramp(-28.0, -51.0, y)]
    )
    need = np.maximum(reach, ramp(0.67, 0.0, confidence) * ramp(44.0, 66.0, side))
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    weight = 1.0 / np.maximum(norm(points[a] - points[b], axis=1), 0.4)
    adj = coo_matrix((weight, (a, b)), shape=(len(points),) * 2).tocsr()
    adj = adj + adj.T
    total = np.asarray(adj.sum(axis=1)).ravel()
    laplace = eye(len(points), format="csr") - diags(1.0 / total) @ adj
    contact = ramp(0.55, 0.999, confidence) ** 2
    fixed = np.maximum.reduce(
        [
            ramp(-54.0, -66.0, y),
            ramp(4.0, -31.0, z),
            ramp(139.0, 161.0, y),
            ramp(43.0, 79.0, z) * ramp(49.0, 36.0, side),
        ]
    )
    hold = contact + fixed + 0.0001
    system = diags(hold) + 125.0 * (laplace.T @ laplace)
    relaxed = splu(system.tocsc()).solve(offset * hold[:, None])
    return (offset + (relaxed - offset) * need[:, None]) * ramp(-57.0, -45.0, y)[:, None]


def contact(points, channels, inside):
    """Exclude the eye and lip mechanisms, nose lining, ears and lower neck."""
    x, y, z = points.T
    u = abs(x)
    angle = np.arctan2(u, z - 18.0)
    radius = np.hypot(u, z - 18.0)
    use = ramp(146.0, 117.0, y) * ramp(1.45, 1.02, angle)
    use *= ramp(-51.0, -36.0, y) * ramp(39.0, 61.0, radius)
    use *= 1.0 - ramp(36.0, 60.0, u) * ramp(78.0, 106.0, y)
    use *= ramp(0.66, 1.38, channels["eye"]) * ramp(0.52, 1.04, channels["mouth"])
    use *= ramp(32.0, 66.0, z) + ramp(66.0, 32.0, z) * ramp(45.0, 63.0, u) * ramp(72.0, 39.0, y)
    use[inside] = 0.0
    return use


def triangle_vectors(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def register(points, faces, vertices, triangles, mask):
    """Drive the speaking mesh toward the immutable high-resolution surface."""
    active = mask > 0.001
    area = np.zeros(len(points))
    double = norm(triangle_vectors(points, faces), axis=1)
    for column in faces.T:
        np.add.at(area, column, double)
    mass = area[active].clip(0.7, 40.0) / 6.0
    rays = points - CENTRE
    outside_origins = points + 0.44 * rays
    target = igl.AABB()
    target.init(vertices, triangles)
    hit, distance, _ = target.intersect_ray_first(vertices, triangles, outside_origins, -rays)
    valid = (hit >= 0) & (distance > 0.18) & (distance < 0.70)
    radial = points + rays * (0.44 - np.where(valid, distance, 0.44))[:, None]

    # The internal nostril and lid surfaces follow motion on the exterior.
    # Never snap the lining to the nearest exposed point on the scan.
    rig = igl.AABB()
    rig.init(points, faces)
    hit, distance, _ = rig.intersect_ray_first(points, faces, outside_origins, -rays)
    visible = ramp(0.408, 0.437, np.where(hit >= 0, distance, 0.42))
    use = mask[active]
    trust = use**1.8 * (0.055 + 0.945 * visible[active])
    q = points[active].copy()
    for sigma, steps in ((11.0, 4), (6.0, 3), (3.2, 3), (1.8, 2)):
        field = interpolation(q, mass, sigma)
        for _ in range(steps):
            _, _, closest = target.squared_distance(vertices, triangles, q)
            if sigma > 8.0:
                closest += 0.38 * (radial[active] - closest)
            push = field((closest - q) * trust[:, None])
            limit = 0.45 * sigma
            push *= np.minimum(1.0, limit / np.maximum(norm(push, axis=1), 1.0e-7))[:, None]
            q += push * ramp(0.0, 0.62, use)[:, None]
    offset = np.zeros_like(points)
    offset[active] = q - points[active]
    result = points + edges(points, faces, offset, mask)
    before = triangle_vectors(points, faces)
    after = triangle_vectors(result, faces)
    flipped = (before * after).sum(1) <= 0.0
    if not np.isfinite(result).all() or flipped.any():
        raise ValueError(
            f"Check actor registration before packing. {flipped.sum()} reversed triangles"
        )
    return result


def fit_donor(folder, donor, output):
    """Bring an aligned, articulated donor to a registered head without changing topology."""
    from .speech import validate

    validate(donor)
    with np.load(donor, allow_pickle=False) as data:
        mesh = {k: data[k] for k in ("v", "f", "score", "fps", "delta") if k in data}
        mask = data["contact"].astype(float)
    if (
        mask.shape != (len(mesh["v"]),)
        or not np.isfinite(mask).all()
        or mask.min() < 0
        or mask.max() > 1
        or mask.max() <= 0.001
    ):
        raise ValueError("Need a nonempty contact weight in [0, 1] per donor vertex")
    with np.load(folder / "rest.npz") as scan:
        eye = scan["eyes"]
        ipd = norm(scan["landmarks"][468] - scan["landmarks"][473]) * float(scan["pitch"])
        scale = 63.0 / ipd
        target = (scan["v"] - eye) * scale + ORIGIN
        triangles = scan["f"]
    if (folder / TARGET).is_file():
        with np.load(folder / TARGET) as detail:
            if str(detail["ply"]) != digest(folder / "shape.ply") or str(detail["pose"]) != digest(
                folder / "rest.npz"
            ):
                raise ValueError("The detailed face was measured on another scan")
            target, triangles = detail["v"], detail["f"]
    else:
        target, triangles = outside(target, triangles)
    points = (mesh["v"] - eye) * scale + ORIGIN
    fitted = register(points, mesh["f"].astype(np.int64), target, triangles.astype(np.int64), mask)
    mesh["v"] = (fitted - ORIGIN) / scale + eye
    with output.open("xb") as file:
        np.savez(file, **mesh)
    print(
        "Fitted",
        len(fitted),
        "vertices. Maximum move (mm)",
        round(float(norm(fitted - points, axis=1).max() * 1000 / scale), 3),
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", type=Path, help="Directory created by img2blend register")
    cli.add_argument("donor", type=Path, help="Aligned NPZ with v, f, contact and optional speech")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    fit_donor(args.scan, args.donor, args.output)
