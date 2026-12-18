"""Register an original Hunyuan portrait with its conditioning plate and actor.

All dimensions here are metres relative to the actor's unrotated Head joint.
X points toward picture right in a frontal view and the actor faces along +Z.
"""

from pathlib import Path

import cv2
import numpy as np

from .head_condition import frame, load_points


def plate_bounds(plate):
    _, labels, stats, _ = cv2.connectedComponentsWithStats((plate[:, :, 3] > 115).astype("uint8"))
    y, x = np.nonzero(labels == 1 + np.argmax(stats[1:, 4]))
    return np.array([(x.min() + x.max()) / 2.0, (y.min() + y.max()) / 2.0]), np.ptp(y)


def pose(root, calibration=(0.063, 0.089, 0.108)):
    root = Path(root)
    from .mesh import clean

    mesh = clean(root / "shape.ply", 58000)
    plate = cv2.imread(str(root / "plate.png"), -1)
    record = root / "landmarks.json"
    markers = load_points(record)
    frame(markers, plate.shape[1], plate.shape[0])
    ipd, y, z = calibration
    if not np.isfinite(calibration).all() or ipd <= 0:
        raise ValueError("Expected a positive pupil distance and finite eye coordinates")
    centre, height = plate_bounds(plate)
    eye = markers[[468, 473]]
    # Match measured interpupillary distance. Share calibration between costumes.
    pitch = ipd / np.linalg.norm(eye[1] - eye[0])
    scale = pitch * height / mesh.extents[1]
    rest = np.eye(4)
    rest[:3, :3] *= scale
    rest[:2, 3] = (
        (centre - eye.mean(axis=0)) * (pitch, -pitch)
        + (0, y)
        - mesh.bounds.mean(axis=0)[:2] * scale
    )
    v = mesh.vertices * scale + rest[:3, 3]
    depths = []
    for side in (-1, 1):
        nearby = (v[:, 0] - side * ipd / 2) ** 2 + (v[:, 1] - y) ** 2 < 0.003**2
        if not nearby.any():
            raise ValueError("Missing surface at an eye socket. Check the mesh and camera")
        depths.append(v[nearby, 2].max())
    rest[2, 3] = z - np.mean(depths)
    v[:, 2] += rest[2, 3]
    origin = eye.mean(axis=0) + (0.0, y / pitch)
    xy = v[:, :2] / (pitch, -pitch) + origin
    print(
        root.name,
        len(v),
        "vertices, bounds",
        v.min(axis=0),
        v.max(axis=0),
        "nose",
        v[v[:, 2].argmax()],
        "eyes",
        (0, y, z),
        "pitch",
        pitch,
        flush=True,
    )
    np.savez(
        root / "rest.npz",
        v=v,
        f=mesh.faces.astype("int32"),
        xy=xy,
        matrix=rest,
        pitch=pitch,
        origin=origin,
        landmarks=markers,
        eyes=np.array([0.0, y, z]),
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def registration(root):
    image = cv2.imread(str(root / "plate.png"), cv2.IMREAD_UNCHANGED)
    check(image is not None and image.shape[2] == 4, "Missing RGBA conditioning image")
    with np.load(root / "rest.npz") as data:
        p, f, xy, marks = [data[k] for k in ("v", "f", "xy", "landmarks")]
        pitch = float(data["pitch"])
        origin = data["origin"]
        eye = data["eyes"]
    check(np.isfinite(p).all() and np.isfinite(xy).all(), "Non-finite source coordinates")
    error = float(np.max(abs((xy - origin) * (pitch, -pitch) - p[:, :2])))
    check(error < 1.0e-6, "Plate and geometry use different units")
    # The conditioning silhouette and the reprojected front of the same
    # scan must agree. Compression and decimation do not require equality.
    shape = np.asarray(image.shape[:2])
    scale = 480.0 / max(shape)
    h, w = np.rint(shape * scale).astype(int)
    target = cv2.resize(image[:, :, 3], (w, h), interpolation=cv2.INTER_AREA) > 127
    projected = np.zeros((h, w), dtype=np.uint8)
    corners = np.rint(xy * scale).astype(np.int32)
    for triangle in corners[f]:
        cv2.fillConvexPoly(projected, triangle, 1)
    iou = float((target & (projected > 0)).sum() / (target | (projected > 0)).sum())
    check(iou > 0.852, f"Plate and scan silhouettes disagree ({iou:.1%} overlap)")
    nose = p[np.argmax(p[:, 2])]
    nominal = (marks[1] - origin) * (pitch, -pitch)
    error_mm = 1000.0 * float(np.linalg.norm(nominal - nose[:2]))
    check(error_mm < 24.0, f"Check scale or camera. Tip {error_mm:.1f} mm from the measured nose")
    depth = float(nose[2] - eye[2])
    check(
        0.009 < depth < 0.051,
        "Scan faces away from the camera or includes headwear in front of the eyes",
    )
    check(
        0.128 < np.ptp(p[:, 0]) < 0.25 and 0.14 < np.ptp(p[:, 2]) < 0.30,
        "Inconsistent scan proportions",
    )
    return {
        "silhouette_iou": round(iou, 5),
        "tip_mm": round(error_mm, 2),
        "tip_depth_mm": round(depth * 1000, 2),
    }
