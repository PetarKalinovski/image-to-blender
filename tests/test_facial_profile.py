"""Deterministic profile tests using only synthetic triangle strips."""

import unittest
from types import SimpleNamespace

import numpy as np

from img2blend.facial_profile import measure, section, transfer, transfer_motion


def surface(stretch=1.0, shift=0.0, flat=False):
    # x is left to right, y is up, z points out of the face. The join
    # between lips is at y=0. The last station lies behind the chin.
    h = np.arange(-15.0, 70.0, 0.25)
    x = np.linspace(-39.0, 39.0, 27)
    depth = np.interp(
        h,
        [-15, -7, -3, 0, 4, 7, 10, 13, 16, 21, 28, 33, 37, 39, 40, 45],
        [11, 16, 14, 9, 13, 14, 13, 8, 6, 7, 9, 8, 5, 1, -14, -39],
    )
    X, H = np.meshgrid(x, h)
    Z = (np.ones_like(depth) if flat else depth)[:, None] - X**2 * 0.012 + shift
    verts = 0.001 * np.column_stack((X.ravel(), -H.ravel() * stretch, Z.ravel()))
    idx = np.arange(len(verts)).reshape(H.shape)[:-1, :-1].ravel()
    w = len(x)
    f = np.vstack(
        (np.column_stack((idx, idx + w, idx + 1)), np.column_stack((idx + 1, idx + w, idx + w + 1)))
    )
    return verts, f


def identity(**kw):
    v, f = surface(**kw)
    return SimpleNamespace(
        v=v, f=f, eye=np.array([0.0, 0.064, 0.0]), ipd=0.064, anchors=np.zeros((478, 3))
    )


class Profile(unittest.TestCase):
    def test_section_excludes_interior_and_misses(self):
        a, t = surface()
        both = section(np.vstack([a, a - [0.0, 0.0, 0.01]]), np.vstack([t, t + len(a)]))
        self.assertAlmostEqual(both(-0.007), 0.014, places=6)
        self.assertEqual(both(1.0), -np.inf)

    def test_depth_translation_does_not_move_mouth(self):
        a, t = surface()
        b = transfer(a, t, identity(shift=5.0))
        np.testing.assert_allclose(a, b, atol=1.0e-10)

    def test_missing_or_ambiguous_seal_keeps_donor(self):
        a, t = surface(stretch=1.14)
        scan = identity(flat=True)
        self.assertIsNone(measure(scan.v, scan.f, 0.0, 0.0, 0.064))
        np.testing.assert_array_equal(transfer(a, t, scan), a)
        scan = identity()
        scan.f = scan.f[:3]
        np.testing.assert_array_equal(transfer(a, t, scan), a)

    def test_shape_changes_preserve_seal_and_throat(self):
        a, t = surface(stretch=1.14)
        b = transfer(a, t, identity())
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        lock = (a[:, 1] > 0.001) | (abs(a[:, 0]) > 0.032) | (a[:, 1] < -0.052)
        np.testing.assert_array_equal(a[lock], b[lock])
        change = a[:, 2] - b[:, 2]
        self.assertGreater(change.max(), 0.0004)
        self.assertLess(np.abs(change).max(), 0.0035)
        self.assertLess(section(b, t)(-0.013), section(a, t)(-0.013))

    def test_motion_transition_spares_lining_and_lip_edges(self):
        scan = identity()
        v, f = scan.v, scan.f
        drive = np.zeros((len(v), 2, 3))
        drive[:, 0, 1] = np.where(v[:, 1] > -0.014, -0.014, -0.008)
        drive[:, 1, 0] = 0.002
        tissue = np.flatnonzero(v[:, 0] < -0.009)
        out = transfer_motion(v, f, drive, scan, tissue)
        protected = (v[:, 1] > -0.001) | (v[:, 1] < -0.031) | (v[:, 0] < -0.009)
        np.testing.assert_array_equal(out[protected], drive[protected])
        np.testing.assert_allclose(out[:, 1], drive[:, 1], atol=1.0e-10)
        # Under a wide vowel no row of the central fold may turn upward.
        midline = v[:, 0] == 0.0
        baseline = v[midline, 1]
        self.assertGreater(np.max(np.diff(baseline + drive[midline, 0, 1])), 0.003)
        self.assertLess(np.max(np.diff(baseline + out[midline, 0, 1])), 0.00001)


if __name__ == "__main__":
    unittest.main()
