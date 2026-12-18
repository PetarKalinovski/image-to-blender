"""Fit a scanned head to the actual boundary of a rigged body.

Coordinates are metres, +Y up and +Z forward, relative to the rest Head
joint unless stated otherwise. The joint lookup, skin tone, dimensions and
collar shape are parameters. No character or costume names are used here.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix


def unit(v):
    return v / np.maximum(1.0e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def ease(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def curve_length(points):
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def perimeter(points):
    length = curve_length(points)
    if np.any(length < 1.0e-10):
        raise ValueError("Coincident boundary vertices must be welded first")
    return np.r_[0.0, np.cumsum(length)] / np.sum(length)


def oriented(ids, points):
    """Keep the edge order, including concavities. Begin at the front."""
    x, z = points[ids][:, (0, 2)].T
    if np.sum(z * np.roll(x, -1) - x * np.roll(z, -1)) < 0.0:
        ids = ids[::-1]
    x, z = points[ids][:, (0, 2)].T
    first = np.argmin(abs(np.arctan2(x - np.mean(x), z - np.mean(z))))
    return np.roll(ids, -first)


@dataclass(frozen=True)
class Fit:
    """Dimensions at the narrow section and the identity's rigid placement."""

    width: float
    depth: float
    center: float = 0.0
    scale: float = 1.0
    drop: float = 0.0
    forward: float = 0.0

    def __post_init__(self):
        values = [self.width, self.depth, self.center, self.scale, self.drop, self.forward]
        if not np.isfinite(values).all() or min(self.width, self.depth, self.scale) <= 0.0:
            raise ValueError("Fit dimensions must be finite and positive")

    def place(self, points):
        return points * self.scale + np.array([0.0, -self.drop, self.forward])

    @classmethod
    def measured(cls, face_width, neck_ratio=0.70, depth_ratio=1.11, **options):
        width = face_width * neck_ratio
        return cls(width, width * depth_ratio, **options)


@dataclass
class Boundary:
    """Ordered, welded vertices shared by both sides in local joint space."""

    source: np.ndarray
    p: np.ndarray
    normal: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    color: np.ndarray
    tangent: np.ndarray | None = None

    def save(self, file, head):
        extra = {} if self.tangent is None else {"tangent": self.tangent}
        np.savez(
            file,
            source=self.source + head,
            p=self.p + head,
            normal=self.normal,
            joints=self.joints,
            weights=self.weights,
            color=self.color,
            **extra,
        )


def fitted_boundary(source, fit, albedo, neck_joint=12, head_joint=15, profile=None):
    """Refit a body that can be rebaked with matching boundary attributes.

    The skin weighting increases smoothly toward the head. The side of
    the neck follows a slightly longer arc than the throat. An already
    fitted body can pass its own Boundary directly to join_head_body.
    """
    n = len(source)
    arc = 2.0 * np.pi * perimeter(source)[:-1]
    s, c = np.sin(arc), np.cos(arc)
    y = np.mean(source[:, 1])
    rx, rz = 0.5 * fit.width, 0.5 * fit.depth
    taper = ease(-0.070, -0.029, y)
    rx += 0.0013 * (1.0 - taper)
    rz += 0.0009 * (1.0 - taper)
    x = rx * s * (1.0 - 0.029 * c)
    z = fit.center + rz * c
    p = np.column_stack((x, np.full(n, y), z))
    normal = unit(
        np.column_stack((s / rx, np.full(n, 0.031 / rx), (c - 0.029 * np.cos(2.0 * arc)) / rz))
    )
    if profile:
        p = profile(arc, y)
        normal = profile.normals(arc, y)
    head = np.clip(0.546 + (y + 0.036) * 10.1 + 0.044 * c, 0.18, 0.69)
    joints = np.tile(np.array([head_joint, neck_joint, 0, 0], int), (n, 1))
    weights = np.column_stack((head, 1.0 - head, np.zeros((n, 2))))
    tangent = (profile(arc, y + 0.0004) - profile(arc, y - 0.0004)) / 0.0008 if profile else None
    return Boundary(
        source, p, normal, joints, weights, np.broadcast_to(albedo, (n, 3)).copy(), tangent
    )


def boundary_edges(faces):
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key = edges.min(1).astype(np.int64) * (int(edges.max()) + 1) + edges.max(1)
    _, idx, count = np.unique(key, return_index=True, return_counts=True)
    return edges[idx[count == 1]]


def largest_ring(vertices, edges):
    links = {}
    for a, b in edges:
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    candidates, seen = [], set()
    for start, adjacent in links.items():
        if start in seen or len(adjacent) != 2:
            continue
        path = [start]
        seen.add(start)
        while True:
            step = next((j for j in links[path[-1]] if j not in seen), None)
            if step is None:
                break
            path.append(step)
            seen.add(step)
        if len(path) > 4 and start in links[path[-1]]:
            candidates.append(np.array(path))
    if not candidates:
        raise ValueError("No closed section exists on this mesh")
    ring = max(candidates, key=lambda q: np.ptp(vertices[q, 0]))
    return oriented(ring, vertices)


def section_head(vertices, triangles, ipd):
    """Open the scan below the ears and preserve the underside of its jaw.

    The section descends toward the projected chin. A saddle in a noisy
    scan can put four exposed edges at a vertex. Re-open the one-ring at
    those saddles until the neck is one unambiguous closed perimeter.
    """
    x, y, z = vertices.T / ipd
    section = 0.097 + 0.059 * ease(0.26, 0.81, abs(x)) - 0.844 * ease(0.779, 1.337, z)
    keep = y > section
    for _ in range(12):
        surface = triangles[keep[triangles].all(axis=1)]
        edges = boundary_edges(surface)
        pts, degree = np.unique(edges, return_counts=True)
        crossing = pts[degree > 2]
        if not len(crossing):
            break
        keep[crossing] = False
    ring = largest_ring(vertices, edges)
    if np.ptp(vertices[ring, 0]) < ipd:
        raise ValueError("Section missed the neck. Check head orientation and scale")
    ids, idx = np.unique(surface, return_inverse=True)
    return ids, idx.reshape(-1, 3), np.searchsorted(ids, ring)


def _zip_ends(a, b, ang_a, ang_b):
    # Merge the ordered event lists from independently sampled curves.
    # Each edge of each input occurs exactly once in this strip.
    ends = np.r_[ang_a[1:], 2.0 * np.pi, ang_b[1:], 2.0 * np.pi]
    left = np.argsort(ends, kind="stable") < len(a)
    i = np.cumsum(left) - left
    j = np.arange(len(i)) - i
    lo, hi = a[i % len(a)], b[j % len(b)]
    return np.column_stack((lo, np.where(left, a[(i + 1) % len(a)], b[(j + 1) % len(b)]), hi))


def _angle(p, center, radius):
    # Measured polar angle is biased toward arc length only when the
    # boundary doubles back on itself. Keep a positive step at every edge.
    x, z = p[:, 0], p[:, 2] - center
    theta = np.unwrap(np.arctan2(x / radius[0], z / radius[1]))
    step = np.diff(np.r_[theta, theta[0] + np.pi * 2.0])
    amount = np.maximum(0.025, step)
    return np.r_[0.0, np.cumsum(amount[:-1])] * (2.0 * np.pi / amount.sum())


def _adjacency(faces, n):
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    graph = graph + graph.T
    return graph.multiply(1.0 / np.maximum(1.0, graph.sum(axis=1))).tocsr()


def _fit_throat(v, f, edge, fit, profile=None):
    """Pull the scanned throat under the jaw with a constrained smooth warp.

    The native outer jaw is wider and more anterior than the upper neck.
    The side beneath each mastoid and the submental plane receive separate
    support. The remaining skull, lips and teeth stay in their own frame.
    """
    h, d = fit.width * 0.5, fit.depth * 0.5
    theta = _angle(v[edge], fit.center, (h, d))
    c, s = np.cos(theta), np.sin(theta)
    front = np.maximum(0.0, c)
    y0 = 0.074 * fit.width - fit.drop
    shape = np.column_stack(
        (
            h * s * (1.055 + 0.043 * s * s),
            y0 + fit.width * (0.026 * s * s - 0.212 * front**2.2),
            fit.center + d * c * (1.0 + 0.135 * front**2) - 0.002 * (1.0 - front),
        )
    )
    if profile:
        # Reconstruct the volume behind the mandible, then follow the
        # inclination of the measured, non-circular throat under each ear.
        shape[:, 1] += fit.width * (0.026 - 0.039 * front)
        weight = 0.31 + 0.25 * front
        measured = profile(theta, shape[:, 1])
        shape = measured + (shape - measured) * weight[:, None]
    # Avoid scalloping the contact line by keeping the smooth target and
    # extending displacement over the surrounding scan by graph distance.
    near = v[:, 1] < 0.44 * fit.width
    local = f[near[f].all(axis=1)]
    ids, idx = np.unique(local, return_inverse=True)
    ring = np.searchsorted(ids, edge)
    graph = _adjacency(idx.reshape(-1, 3), len(ids))
    p = v[ids].copy()
    q = p.copy()
    goal = shape - p[ring]
    dist = np.full(len(ids), 999)
    dist[ring] = 0
    for i in range(1, 11):
        next_row = graph @ (dist < i).astype(float) > 0.0
        dist[next_row & (dist == 999)] = i
    protect = ease(1.95, 1.30, q[:, 2] / d) * ease(0.49, 0.18, q[:, 1] / fit.width)
    free = protect * ease(10.0, 2.0, dist)
    delta = np.zeros_like(p)
    for _ in range(54):
        delta[ring] = goal
        delta = (graph @ delta) * free[:, None]
    q += delta
    q[ring] = shape
    # A curvature pass removes the staircase left by the triangular cut.
    blend = 0.49 * protect * ease(7.0, 1.0, dist)
    blend[ring] = 0.0
    for _ in range(10):
        q += (graph @ q - q) * blend[:, None]
    v[ids] = q
    return theta


@dataclass
class Join:
    vertices: np.ndarray
    faces: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    seam: np.ndarray
    support: np.ndarray
    lower: Boundary
    upper: np.ndarray


def _soften_junction(p, f, seam, opening, fit, graph):
    """Fair the underside of the jaw while leaving the chin and lips fixed."""
    x, y, z = p.T
    anterior = (abs(x) < fit.width * 0.17) & (z > fit.depth * 0.8) & (y < -0.16 * fit.width)
    if not np.any(anterior):
        return
    tip = np.quantile(z[anterior], 0.976)
    # The front plate carries little depth information in this area. Form
    # a shallow ascending plane behind the chin, ending under the tongue.
    fraction = (z - fit.depth * 0.445) / (tip - fit.depth * 0.445)
    chin = ease(0.0, 0.45, fraction) * ease(0.97, 0.41, fraction)
    chin *= ease(0.51, 0.16, abs(x) / fit.width) * ease(-0.061, -0.334, y / fit.width)
    chin[seam] = 0.0
    p[:, 1] += fit.width * 0.085 * chin
    # A constrained relaxation crosses the throat opening. Use the full
    # local neighbourhood rather than smoothing just one row of the patch.
    dist = np.full(len(p), 12)
    dist[opening] = 0
    for k in range(1, 10):
        shell = (graph @ (dist < k).astype(float)) > 0.0
        dist[(dist == 12) & shell] = k
    weight = ease(8.0, 1.0, dist) * ease(0.037, 0.014, y) * ease(0.116, 0.070, z)
    weight = np.maximum(weight, chin * 0.83)
    weight *= ease(0.0, 0.0075, y - np.mean(y[seam])) + ease(0.063, 0.084, z)
    weight = np.clip(weight, 0.0, 1.0)
    weight[seam] = 0.0
    start = p.copy()
    for _ in range(17):
        p += ((graph @ p - p) * 0.53 + (start - p) * 0.043) * weight[:, None]


def join_head_body(head, triangles, opening, boundary, fit, head_joint=15, profile=None):
    """Sew a fitted neck into an open scan and return its body-side weld.

    `head` and `opening` refer to the already registered scan. `boundary`
    is the measured body loop in the same frame. Set `fit` to the target
    dimensions. Result indices begin with every original scan vertex, so
    UVs and named face morphs can be retained at their original indices.
    `result.seam` is the exact index correspondence to `boundary.p`. To
    form a single mesh, map that loop directly to the body vertices. For
    a modular wardrobe, copy positions, normals, joint indices and weights
    from the same boundary to both surfaces.
    """
    head = np.asarray(head, dtype=float).copy()
    belt = boundary.p
    triangles = np.asarray(triangles, int)
    opening = oriented(np.asarray(opening, int), head)
    winding = _loop_winding(triangles, opening)
    top_angles = _fit_throat(head, triangles, opening, fit, profile)
    bottom_angles = 2.0 * np.pi * perimeter(boundary.source)[:-1]
    seam = len(head) + np.arange(len(belt))
    verts, faces = [head, belt], [triangles]
    joints, weights = [boundary.joints], [boundary.weights]
    support = [np.zeros(len(belt))]
    prev, arc = seam, bottom_angles
    offset = len(head) + len(belt)
    rows = max(7, int(np.ptp(np.r_[belt[:, 1], head[opening, 1]]) / 0.0031))
    n = int(np.clip(round(np.mean([len(opening), len(belt)])), 64, 208))
    theta = np.arange(n) * 2.0 * np.pi / n
    sample = lambda points, a: (
        np.array([np.interp(theta, a, col, period=2.0 * np.pi) for col in points.T]).T
    )
    lower, upper = sample(belt, bottom_angles), sample(head[opening], top_angles)
    # Preserve every lower joint slot, and interpolate head influence
    # smoothly so the nape yields under head pitch without pulling the jaw.
    near = np.argmin(abs(np.angle(np.exp(1j * (theta[:, None] - bottom_angles)))), axis=1)
    anchor_joints = boundary.joints[near].copy()
    anchor_weights = boundary.weights[near].copy()
    slot = np.argmax(anchor_joints == head_joint, axis=1)
    absent = anchor_joints[np.arange(n), slot] != head_joint
    slot[absent] = np.argmin(anchor_weights[absent], axis=1)
    anchor_joints[np.arange(n), slot] = head_joint
    radial = np.column_stack((np.sin(theta), np.zeros(n), np.cos(theta)))
    for k in range(1, rows):
        t = k / rows
        # Preserve the measured lower tangent before flaring under the jaw.
        v = lower + (upper - lower) * t * t
        v[:, 1] = (1.0 - t) * lower[:, 1] + t * upper[:, 1]
        line = np.sin(theta)
        mastoid = np.exp(-(((np.abs(line) - (0.825 + 0.144 * t)) / 0.141) ** 2))
        if profile:
            natural = profile(theta, v[:, 1])
            v = natural + (v - natural) * ease(0.22, 1.0, t)
        else:
            v += radial * (fit.width * (0.014 * mastoid - 0.011) * np.sin(np.pi * t))[:, None]
        ids = offset + np.arange(n)
        verts.append(v)
        faces.append(_zip_ends(prev, ids, arc, theta))
        prev, arc = ids, theta
        offset += n
        w = ease(0.0, 1.0, t)
        layer = anchor_weights * (1.0 - w)
        layer[np.arange(n), slot] += w
        weights.append(layer)
        joints.append(anchor_joints)
        support.append(np.full(n, t))
    faces.append(_zip_ends(prev, opening, arc, top_angles))
    p = np.vstack(verts)
    if winding < 0:
        faces[1:] = [strip[:, ::-1] for strip in faces[1:]]
    f = np.vstack(faces)
    blend = np.zeros(len(p))
    blend[opening] = 0.74
    graph = _adjacency(f, len(p))
    blend = np.maximum(blend, (graph @ blend) * 0.91)
    blend[seam] = 0.0
    for _ in range(7):
        p += (graph @ p - p) * blend[:, None]
    _soften_junction(p, f, seam, opening, fit, graph)
    if not np.array_equal(p[seam], belt):
        raise AssertionError("The join moved its shared body edge")
    return Join(
        p,
        f,
        np.vstack(joints),
        np.vstack(weights),
        seam,
        np.concatenate(support),
        boundary,
        opening,
    )


@dataclass
class Weld:
    """An indexed surface with a shared throat, plus maps for UVs and skin."""

    vertices: np.ndarray
    faces: np.ndarray
    head_indices: np.ndarray
    body_indices: np.ndarray
    seam: np.ndarray
    reversed_head: bool

    def attributes(self, on_head, on_body):
        """Scatter a per-vertex attribute. The body defines the common ring."""
        if len(on_head) != len(self.head_indices) or len(on_body) != len(self.body_indices):
            raise ValueError("Attribute lengths must match the original surfaces")
        result = np.empty(
            (len(self.vertices),) + on_body.shape[1:], np.result_type(on_head, on_body)
        )
        result[self.head_indices] = on_head
        result[self.body_indices] = on_body
        return result


def _loop_winding(faces, loop):
    """Prove exactly one triangle touches every directed contour edge."""
    if loop.ndim != 1 or len(loop) < 3 or len(np.unique(loop)) != len(loop):
        raise ValueError("The weld requires one uninterrupted, non-repeating loop")
    edges = boundary_edges(faces)
    directions = set(map(tuple, edges))
    a, b = loop, np.roll(loop, -1)
    if all(edge in directions for edge in zip(a, b)):
        return 1
    if all(edge in directions for edge in zip(b, a)):
        return -1
    raise ValueError("The loop has a missing, branched or inconsistently wound edge")


def weld_matching_loop(head, triangles, body, body_faces, seam, body_loop=None, tolerance=2.0e-6):
    """Weld only the selected throat into a **single**, indexed triangle mesh.

    Pass a Join's vertices, faces and seam, plus a body already conformed to
    the same boundary. All inputs use one rest space, in metres. Supply the
    body loop in seam correspondence or omit it for a spatial match. Matching
    never touches UV splits, garments or facial parts elsewhere. Unmatched
    boundaries, missing edges and inconsistent triangle winding raise.
    """
    from scipy.spatial import cKDTree

    head, body = np.asarray(head), np.asarray(body)
    triangles, body_faces = np.asarray(triangles, int), np.asarray(body_faces, int)
    seam = np.asarray(seam, int)
    if body_loop is None:
        # Search only open boundaries. An internal vertex at the same point
        # (for instance a button at the shirt opening) is not a valid weld.
        rim = np.unique(boundary_edges(body_faces))
        if not len(rim):
            raise ValueError("The body must have an open throat boundary")
        body_loop = rim[cKDTree(body[rim]).query(head[seam])[1]]
    body_loop = np.asarray(body_loop, int)
    if (
        body_loop.shape != seam.shape
        or not np.isfinite(head[seam]).all()
        or not np.isfinite(body[body_loop]).all()
    ):
        raise ValueError("Both rings must have the same number of finite points")
    gap = np.linalg.norm(head[seam] - body[body_loop], axis=1)
    if not len(gap) or np.max(gap) > tolerance:
        raise ValueError("The body does not match the requested throat within tolerance")
    reverse = _loop_winding(triangles, seam) == _loop_winding(body_faces, body_loop)
    keep = np.ones(len(head), bool)
    keep[seam] = False
    indices = np.empty(len(head), int)
    indices[seam] = body_loop
    indices[keep] = np.arange(np.sum(keep)) + len(body)
    return Weld(
        np.vstack((body, head[keep])),
        np.vstack((body_faces, indices[triangles[:, ::-1] if reverse else triangles])),
        indices,
        np.arange(len(body)),
        body_loop,
        reverse,
    )


def merge_head_body(
    head,
    triangles,
    opening,
    body,
    body_faces,
    body_loop,
    normal,
    joints,
    weights,
    color,
    fit,
    *,
    head_joint=15,
    profile=None,
):
    """Adapt a registered open head to an existing body and weld the two.

    Supply local Y-up joint-space body vertices and *body-sized* attributes.
    The body needs an ordered open perimeter, with one vertex per edge and
    no material split across that loop. The head and body loops can differ
    in both shape and vertex count. The result includes a fully indexed
    mesh and a Join for reconstructing every skin channel. Input arrays
    remain unmodified. Call fit.place(head) first for nonidentity placement.
    """
    body = np.asarray(body)
    ring = oriented(np.asarray(body_loop, int), body)
    boundary = Boundary(
        body[ring], body[ring], *(np.asarray(a)[ring] for a in (normal, joints, weights, color))
    )
    patch = join_head_body(head, triangles, opening, boundary, fit, head_joint, profile)
    return weld_matching_loop(
        patch.vertices, patch.faces, body, body_faces, patch.seam, ring
    ), patch
