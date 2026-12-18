"""Fit the HY-Motion skeleton to an A-stance. All model coordinates are Y-up, +Z forward."""

import numpy as np
from scipy.sparse import csr_matrix

BONES = [
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine1",
    "L_Knee",
    "R_Knee",
    "Spine2",
    "L_Ankle",
    "R_Ankle",
    "Spine3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3.0 - 2.0 * t)


def arm_boundary(y):
    return 0.096 + np.maximum(0.70 - y, 0) * 0.415


def sections(x, y):
    outer = np.abs(x) > arm_boundary(y)
    return np.where(
        outer & (y < 0.718) & (y > 0.32),
        1 + (x > 0).astype(int),
        np.where(y < 0.41, 3 + (x > 0).astype(int), 0),
    )


def fit(v):
    x, y, z = v.T
    parts = sections(x, y)
    J = np.zeros((22, 3))
    for i, h in [(0, 0.556), (3, 0.608), (6, 0.673), (9, 0.749), (12, 0.837), (15, 0.886)]:
        region = z[(np.abs(x) < 0.033) & (np.abs(y - h) < 0.012)]
        J[i] = [0, h, np.mean(np.percentile(region, [4, 96])) if len(region) else 0.0]
    J[15, 2] = J[12, 2] + 0.004
    for index, sign in enumerate((1, -1)):

        def sample(h, part, default):
            sel = (parts == part) & (np.abs(y - h) < 0.012)
            if sel.sum() < 6:
                return np.array(default)
            p = np.percentile(v[sel], [4, 96], axis=0).mean(axis=0)
            return np.array([p[0], h, p[2]])

        hip, knee, ankle, toe, col, sh, elbow, wrist = (
            np.array([1, 4, 7, 10, 13, 16, 18, 20]) + index
        )
        J[hip] = [0.051 * sign, 0.505, J[0, 2] - 0.002]
        J[knee] = sample(0.269, 4 - index, [0.065 * sign, 0.269, -0.015])
        J[ankle] = sample(0.062, 4 - index, [0.071 * sign, 0.062, -0.03])
        J[knee, 2] = max(J[knee, 2] + 0.008, (J[ankle, 2] + J[hip, 2]) * 0.5 + 0.006)
        J[toe] = [J[ankle, 0] + 0.004 * sign, 0.025, J[ankle, 2] + 0.08]
        J[elbow] = sample(0.658, 2 - index, [0.164 * sign, 0.658, -0.02])
        J[wrist] = sample(0.548, 2 - index, [0.235 * sign, 0.548, -0.01])
        J[col] = [0.036 * sign, 0.775, J[9, 2] - 0.007]
        J[sh] = [
            np.clip(abs(J[elbow, 0]) - 0.066, 0.091, 0.118) * sign,
            0.782,
            0.5 * (J[elbow, 2] + J[col, 2]),
        ]
    return J


def skin_weights(mesh, J):
    # Arm fields taper through the deltoid. Use the actual connected surface
    # for the final diffusion so the hands cannot pick up the tunic or hips.
    v = np.array(mesh.vertices)
    x, y, z = v.T
    w = np.zeros((len(x), 22))
    a = np.abs(x)
    arm = (
        smooth(-0.012, 0.014, a - arm_boundary(y)) * smooth(0.835, 0.784, y) * smooth(0.33, 0.38, y)
    )
    arm = np.where((y < 0.71) & (y > 0.32), np.where(a > arm_boundary(y), 1.0, 0.0), arm)
    leg = (1.0 - arm) * smooth(0.547, 0.421, y)
    # Hems remain with the pelvis at the centre line to avoid opening a polygon fan.
    leg *= 1.0 - smooth(0.048, 0.006, a) * smooth(0.325, 0.423, y)
    axial = 1.0 - leg - arm
    trunk = axial.copy()
    prev = 0
    for i, lo, hi in [
        (3, 0.534, 0.628),
        (6, 0.613, 0.707),
        (9, 0.68, 0.759),
        (12, 0.792, 0.861),
        (15, 0.837, 0.892),
    ]:
        new = trunk * smooth(lo, hi, y)
        w[:, prev] = axial - new
        prev, axial = i, new
    w[:, 15] = axial
    for index, sign in enumerate((1, -1)):
        hip, knee, ankle, toe, col, sh, elbow, wrist = (
            np.array([1, 4, 7, 10, 13, 16, 18, 20]) + index
        )
        lower = leg * (x * sign >= 0)
        bend = smooth(0.323, 0.222, y)
        foot = smooth(0.093, 0.033, y)
        tip = smooth(0.048, 0.104, z - J[ankle, 2])
        w[:, hip] = lower * (1 - bend)
        w[:, knee] = lower * (bend - foot)
        w[:, ankle] = lower * foot * (1 - tip)
        w[:, toe] = lower * foot * tip
        upper = arm * (x * sign >= 0)
        d_el = y - 0.658 - (a - abs(J[elbow, 0])) * 0.41
        d_wr = y - 0.548 - (a - abs(J[wrist, 0])) * 0.53
        bend = smooth(0.055, -0.055, d_el)
        palm = smooth(0.032, -0.038, d_wr)
        shoulder = smooth(0.031, -0.03, (a - abs(J[sh, 0])) * 0.80 + 0.80 * (0.786 - y))
        w[:, col] = upper * shoulder
        w[:, sh] = upper * np.maximum(0, 1 - bend - shoulder)
        w[:, elbow] = upper * np.maximum(0, bend - palm)
        w[:, wrist] = upper * palm
    i, j = mesh.edges_unique.T
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(x), len(x)))
    adj += adj.T
    adj = adj.multiply(1.0 / np.maximum(adj.sum(axis=1), 1)).tocsr()
    for _ in range(4):
        w = 0.42 * w + 0.58 * (adj @ w)
    idx = np.argsort(-w, axis=1)[:, :4]
    w = np.take_along_axis(w, idx, axis=1)
    w[w < 0.003] = 0
    w /= w.sum(1, keepdims=True)
    if not np.isfinite(w).all() or w.min() < 0:
        raise ValueError("Invalid skin influences")
    return idx, w
