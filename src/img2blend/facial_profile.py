"""Match the exposed lower lip and chin, measured on the centre of the face.

The two surfaces can disagree in origin and resolution, including the spacing
between the eyes and the mouth. Use their own lip seal and chin as anchors.
Keep the throat, the inside of the mouth and the lip contact line intact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


def section(v, tri, x=0.0):
    """Return the frontmost triangle depth on a sagittal plane, at height y."""
    a, b = v[tri.ravel()], v[np.roll(tri, 1, axis=1).ravel()]
    hit = (a[:, 0] < x) != (b[:, 0] < x)
    c, d = a[hit], b[hit]
    intersections = c + (d - c) * ((x - c[:, 0]) / (d[:, 0] - c[:, 0]))[:, None]
    u, w = intersections[::2], intersections[1::2]

    def depth(y):
        cross = (u[:, 1] < y) != (w[:, 1] < y)
        l, r = u[cross], w[cross]
        z = l[:, 2] + (r[:, 2] - l[:, 2]) * (y - l[:, 1]) / (r[:, 1] - l[:, 1])
        return max(z, default=-np.inf)

    return depth


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Arc:
    seal: float
    end: float
    depth: np.ndarray
    fold: float
    tip: float
    prominence: float

    @property
    def length(self):
        return self.seal - self.end


def measure(v, tri, centre, seal, ipd):
    """Measure three neighbouring slices and reject a missing lip or noisy beard.

    The region ends where the profile rolls under the jaw. Do not sample
    the vertical jump from chin to neck as a feature on either surface.
    """
    dh = ipd / 248
    t = np.arange(-45, 227)
    samples = []
    for x in (-0.034, 0.0, 0.034):
        depth = section(v, tri, centre + x * ipd)
        samples.append([depth(y) for y in seal - dh * t])
    d = np.median(samples, axis=0)
    if not np.isfinite(d[:116]).all():
        return None
    d = np.maximum(d, d[45] - 0.59 * ipd)
    short = gaussian_filter1d(d, 2.4)
    # Find a lip closure bracketed by two protruding rounded edges.
    trough = (short[1:-1] <= short[2:]) & (short[1:-1] < short[:-2])
    candidates = np.flatnonzero(trough & (abs(t[1:-1]) < 32)) + 1
    if not len(candidates):
        return None

    def contrast(i):
        return min(max(short[max(0, i - 36) : i]), max(short[i : i + 34])) - short[i]

    at = max(candidates, key=lambda i: contrast(i) - 0.000036 * abs(t[i]))
    if contrast(at) < 0.006 * ipd:
        return None
    lip = np.max(short[at : at + 39])
    # The end of the mandible is usually obvious even if a scan has a
    # short neck. Use the last exposed point before the large depth jump.
    lower = np.nonzero((t > t[at] + 110) & (d < lip - 0.203 * ipd))[0]
    if not len(lower):
        return None
    end = lower[0]
    if not 112 < end - at < 215:
        return None
    u = np.arange(201) / 200.0
    profile = np.interp(u * float(end - at), np.arange(end - at + 1), short[at : end + 1])
    tip = int(np.argmax(profile[114:174])) + 114
    fold = int(np.argmin(profile[53:106])) + 53
    if fold + 10 >= tip:
        return None
    return Arc(
        seal - dh * t[at],
        seal - dh * t[end],
        profile,
        fold / 200.0,
        tip / 200.0,
        lip - profile[tip],
    )


def transfer(p, tri, scan):
    """Transport the source arc between its own anchors, in physical units."""
    eye, ipd = scan.eye, scan.ipd
    landmarks = eye[0], float(scan.anchors[[13, 14], 1].mean()), ipd
    source = measure(scan.v, scan.f, *landmarks)
    fit = measure(p, tri, *landmarks)
    if source is None or fit is None:
        return p
    u = np.arange(201) / 200.0
    # The distance from seal to crest often registers more accurately
    # than the underside of the chin, which is unseen in frontal photos.
    # Keep the measured lip height and gradually ease onto native length.
    ratio = np.clip(fit.length / source.length, 0.86, 1.18)
    mapped = u * (1.0 + (ratio - 1.0) * 0.89 * smooth(0.69, 0.32, u))

    # The reconstruction lies in a different depth frame. Pin the
    # correction at the lip summit and chin crest. Only their curvature
    # and the saddle in between them come from the measured arc.
    def crests(profile):
        return np.max(profile[:50]), np.max(profile[114:174])

    lip, tip = crests(fit.depth)
    lip0, tip0 = crests(source.depth)
    crest = lip - lip0
    anchor = crest + smooth(0.288, 0.71, u) * (tip - tip0 - crest)
    diff = np.interp(mapped, u, source.depth) + anchor - fit.depth
    # An ill-defined border or a possible beard must not cause an
    # indentation. There is no evidence after the roll under the chin.
    diff = np.clip(diff, -0.0034, 0.0022) * smooth(0.008, 0.149, u) * smooth(0.994, 0.89, u)
    change = gaussian_filter1d(diff, 9.0) * smooth(0.0, 0.08, u) * smooth(1.0, 0.919, u)
    x, y, z = p.T
    t = (fit.seal - y) / fit.length
    band = smooth(0.477, 0.089, abs(x - eye[0]) / ipd)
    # Use the fitted envelope so oral interiors keep their articulation.
    front = np.interp(t, u, fit.depth)
    surface = smooth(0.024, 0.003, front - z)
    strength = smooth(0.00005, 0.00084, np.max(abs(change))) * 0.87
    result = p.copy()
    result[:, 2] += np.interp(t, u, change, left=0.0, right=0.0) * strength * band * surface
    return result


def transfer_motion(p, tri, delta, scan, tissue):
    """Ease the change in speech motion between lower lip and mandible.

    A fitted cheek can have the same topology as its donor with a much
    shorter vertical distance across the fold. Directly copying each
    vertex's motion there made rows reverse order on a strong vowel.
    Interpolate the source movement on the fitted skin's own height
    coordinate. The seal, dental rig, lining and chin keep their keys.
    This is linear in the motion basis and adds no per-frame work.
    """
    from scipy.spatial import cKDTree

    ipd = scan.ipd
    arc = measure(p, tri, scan.eye[0], float(scan.anchors[[13, 14], 1].mean()), ipd)
    if arc is None:
        return delta
    x, y, z = p.T
    x = x - scan.eye[0]
    t = (arc.seal - y) / arc.length
    front = np.interp(t, np.arange(201) / 200.0, arc.depth)
    offset = front - z
    weight = smooth(0.43, 0.194, abs(x) / ipd) * smooth(0.27, 0.063, offset / ipd)
    weight *= smooth(0.044, 0.222, t) * smooth(0.71, 0.514, t)
    weight[tissue] = 0.0
    use = np.flatnonzero(weight > 0)
    if not len(use):
        return delta

    def motion(station):
        near = (abs(t - station) < 0.082) & (offset < 0.16 * ipd) & (abs(x) < 0.52 * ipd)
        near[tissue] = False
        ids = np.flatnonzero(near)
        if len(ids) < 4:
            return None
        tree = cKDTree(np.column_stack((x[ids], y[ids], offset[ids] * 0.72)))
        query = np.column_stack(
            (x[use], np.full(len(use), arc.seal - station * arc.length), np.zeros(len(use)))
        )
        d, i = tree.query(query, k=min(16, len(ids)))
        coeff = np.exp(-(d**2 - d[:, :1] ** 2) / (0.061 * ipd) ** 2)
        coeff /= coeff.sum(1, keepdims=True)
        return np.einsum("ij,ijab->iab", coeff, delta[ids[i]])

    low, high = 0.116, 0.664
    lip, chin = motion(low), motion(high)
    if lip is None or chin is None:
        return delta
    mix = smooth(low, high, t[use])[:, None, None]
    drive = (1.0 - mix) * lip + mix * chin
    # Most of the excess motion is vertical. Leave the side-to-side
    # shape of the phoneme and the protrusion of the lips largely intact.
    out = delta.copy()
    out[use] += (drive - out[use]) * weight[use, None, None] * np.array([0.16, 1.0, 0.39])
    return out
