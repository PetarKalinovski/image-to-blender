"""Measure the full, separate hair study in a fitted head's frame.

The raw triangles are used here to measure a
front depth field and a continuous radial surface over the crown and back.
"""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter,
    median_filter,
)

# Radial coordinates follow a hemisphere over a cylinder. The polar
# coordinate below the ears continues in millimetres, so it never turns
# inward through the throat. The azimuth seam lies on the face.
R = 100.0
RIM = R * np.pi / 2
MAX_CAP_GAP = 0.06
COLS = 512
ROWS = 425
DEPTH_ORIGIN = np.array([-192.0, -152.0])
FILM = (432, 385)


def coordinates(points, centre):
    x, y, z = (points - centre).T
    radial = np.hypot(x, z)
    az = np.arctan2(x, -z)
    s = np.where(y > 0, R * np.arctan2(radial, y), RIM - y)
    return az, s, np.hypot(radial, np.maximum(y, 0.0))


def from_radial(az, s, r, centre):
    phi = np.minimum(s / R, np.pi / 2)
    flat = r * np.sin(phi)
    return centre + np.stack(
        (np.sin(az) * flat, r * np.cos(phi) - np.maximum(s - RIM, 0.0), -np.cos(az) * flat), axis=-1
    )


def crown_support(points, centre, radii):
    """Measure empty directions on the original cap, before filling or smoothing.

    The crest can be intact from the front even with a large hole behind it.
    Project only samples beyond the nominal skull onto a polar grid, with a
    bin every 0.01 radians. All longitudes share one cell at the pole.
    """
    upper = points[points[:, 1] > centre[1]] - centre
    x, y, z = upper[np.linalg.norm(upper / radii, axis=1) > 1.01].T
    flat = np.hypot(x, z)
    factor = R * np.arctan2(flat, y) / np.maximum(flat, 1.0e-6)
    ix, iz = np.rint([x * factor, z * factor]).astype(int)
    edge = int(np.ceil(RIM))
    empty = np.ones((2 * edge + 1, 2 * edge + 1), dtype=bool)
    empty[ix + edge, iz + edge] = False
    i, j = np.ogrid[-edge : edge + 1, -edge : edge + 1]
    distance = distance_transform_edt(empty)
    gap = float(distance[i * i + j * j <= (R * 0.95) ** 2].max()) / R
    if gap > MAX_CAP_GAP:
        raise ValueError(
            f"Unsupported crown in raw scan ({np.degrees(gap):.1f} degrees). "
            "Inspect the overhead view before fitting"
        )
    return round(float(np.degrees(gap)), 3)


def surface(points, centre):
    az, s, r = coordinates(points, centre)
    valid = (s < ROWS - 1) & (r > 52.0)
    row = np.rint(s[valid]).astype(int)
    col = np.rint((0.5 + az[valid] / (2 * np.pi)) * COLS).astype(int) % COLS
    scan = np.zeros((ROWS, COLS), np.float32)
    np.maximum.at(scan, (row, col), r[valid])
    end = np.max(np.where(scan > 0.0, np.arange(ROWS)[:, None], 0.0), axis=0)
    end = gaussian_filter1d(median_filter(end, 9, mode="wrap"), 3.0, mode="wrap")
    # Interpolate sub-pixel voids before smoothing. Keep a soft ridge field
    # for the outer fibres, a broader envelope for the covered undercoat.
    smooth = np.pad(scan, ((0, 0), (28, 28)), mode="wrap")
    near = distance_transform_edt(smooth == 0, return_distances=False, return_indices=True)
    smooth = smooth[tuple(near)]
    smooth = median_filter(smooth, (3, 3))
    field = gaussian_filter(smooth, (2.25, 1.5), mode="nearest")[:, 28:-28]
    # Several longitudes map to the same point at the pole.
    mix = np.clip((np.arange(ROWS)[:, None] - 2.0) / 18.0, 0.0, 1.0)
    field = (field * mix + (1.0 - mix) * np.median(field, axis=1)[:, None]).astype("float32")
    return field, end


def front_depth(points):
    x, y = np.rint(points[:, :2] - DEPTH_ORIGIN).astype(int).T
    ok = (x >= 0) & (x < FILM[1]) & (y >= 0) & (y < FILM[0])
    top = np.full(FILM, -np.inf, np.float32)
    np.maximum.at(top, (y[ok], x[ok]), points[ok, 2])
    near = distance_transform_edt(~np.isfinite(top), return_distances=False, return_indices=True)
    # The outer crest can be separated from the underlying mass by air.
    # Take a narrow upper envelope before smoothing. Avoid sampling the
    # back of the head through a thin lock.
    filled = top[tuple(near)]
    return gaussian_filter(maximum_filter(filled, 7), 2.2)


def unit(v):
    return v / np.maximum(1e-7, np.linalg.norm(v, axis=-1, keepdims=True))


def sample(image, xy):
    q = np.moveaxis(xy[..., ::-1], -1, 0)
    return map_coordinates(image, q, order=1, mode="nearest")


def direction(image, sigma):
    """Double-angle tangent field weighted by directional confidence."""
    v, h = np.gradient(gaussian_filter(image, sigma * 0.32))
    xx, xy, yy = [gaussian_filter(a, sigma) for a in (h * h, h * v, v * v)]
    d = xx + yy + np.percentile(xx + yy, 60) * 0.18 + 1.0e-7
    return (yy - xx) / d, -2 * xy / d


def relax(xy, field, strength):
    """Bend the stroke towards the most coherent highlights, keeping endpoints."""
    tangents = unit(np.gradient(xy, axis=0))
    a, b = (sample(component, xy) for component in field)
    dx, dy = tangents.T
    # sin(2*(fibre - stroke)), invariant to the sign of the image gradient.
    turn = b * (dx * dx - dy * dy) - 2 * a * dx * dy
    delta = np.stack((-dy, dx), axis=-1) * turn[:, None]
    delta *= np.linalg.norm(np.gradient(xy, axis=0), axis=1, keepdims=True)
    path = np.cumsum(delta, axis=0)
    drift = gaussian_filter1d(path, 3.6, axis=0, mode="nearest")
    t = np.linspace(0.0, 1.0, len(xy))
    return xy + (strength * np.sin(np.pi * t) ** 0.42)[:, None] * (path - drift)
