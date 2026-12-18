"""Asset-free regression tests for unequal loops, winding and exact binding."""

import unittest

import numpy as np

from img2blend.head_join import Fit, boundary_edges, merge_head_body, weld_matching_loop


def tube(n, y0, y1, rings):
    # Slightly asymmetric input with nonuniform tessellation.
    t = np.linspace(0.0, np.pi * 2.0, n, endpoint=False)
    t += np.sin(3.0 * t) * 0.065
    x = 0.046 * np.sin(t)
    z = 0.051 * np.cos(t) + 0.002 * np.sin(2.0 * t)
    vertices = np.vstack(
        [np.column_stack((x, np.full(n, y), z)) for y in np.linspace(y0, y1, rings)]
    )
    a = np.arange(n * (rings - 1))
    b = a + 1 - (a % n == n - 1) * n
    faces = np.vstack((np.column_stack((a, b, a + n)), np.column_stack((b, b + n, a + n))))
    return vertices, faces


class NeckJoin(unittest.TestCase):
    def setup_meshes(self, upper=73, lower=113, invert=False):
        self.upper, self.lower = upper, lower
        self.head, self.hf = tube(upper, -0.009, 0.097, 19)
        self.body, self.bf = tube(lower, -0.182, -0.046, 8)
        self.head_loop = np.roll(np.arange(upper), 13)[::-1]
        self.body_loop = np.roll(np.arange(len(self.body) - lower, len(self.body)), -17)
        if invert:
            self.hf = self.hf[:, ::-1]
        self.normal = self.body * [1.0, 0.0, 1.0]
        self.normal /= np.linalg.norm(self.normal, axis=1)[:, None]
        self.joints = np.tile([12, 15, 0, 0], (len(self.body), 1))
        self.weights = np.tile([0.67, 0.33, 0.0, 0.0], (len(self.body), 1))
        self.color = np.tile([0.43, 0.285, 0.18], (len(self.body), 1))

    def merge(self):
        return merge_head_body(
            self.head,
            self.hf,
            self.head_loop,
            self.body,
            self.bf,
            self.body_loop,
            self.normal,
            self.joints,
            self.weights,
            self.color,
            Fit.measured(0.133),
        )

    def test_unequal_order_and_orientation(self):
        for m, n, invert in [(73, 113, False), (139, 87, True), (72, 72, False)]:
            with self.subTest(upper=m, lower=n, invert=invert):
                self.setup_meshes(m, n, invert)
                rest_head = self.head.copy()
                rest_body = self.body.copy()
                mesh, join = self.merge()
                np.testing.assert_array_equal(self.head, rest_head)
                np.testing.assert_array_equal(self.body, rest_body)
                self.assertEqual(mesh.reversed_head, invert)
                self.assertEqual(len(mesh.vertices), len(join.vertices) + len(rest_body) - n)
                self.assertEqual(len(boundary_edges(mesh.faces)), m + n)
                np.testing.assert_array_equal(mesh.vertices[mesh.seam], join.vertices[join.seam])
                self.assertFalse(np.isin(boundary_edges(mesh.faces), mesh.seam).any())
                w = np.vstack((np.tile([1.0, 0.0, 0.0, 0.0], (len(self.head), 1)), join.weights))
                combined = mesh.attributes(w, self.weights)
                np.testing.assert_array_equal(combined[mesh.seam], self.weights[mesh.seam])
                np.testing.assert_allclose(combined.sum(axis=1), 1.0, atol=1.0e-8)
                tri = mesh.vertices[mesh.faces]
                area = np.linalg.norm(
                    np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
                )
                self.assertGreater(np.min(area), 1.0e-10)
                # Spatial matching also works with no explicit correspondence.
                rebuilt = weld_matching_loop(
                    join.vertices, join.faces, self.body, self.bf, join.seam
                )
                np.testing.assert_array_equal(mesh.faces, rebuilt.faces)

    def test_no_weld_across_a_gap_or_incomplete_ring(self):
        self.setup_meshes()
        _, join = self.merge()
        nudged = self.body.copy()
        nudged[self.body_loop[0], 0] += 0.0004
        with self.assertRaisesRegex(ValueError, "tolerance"):
            weld_matching_loop(join.vertices, join.faces, nudged, self.bf, join.seam)
        with self.assertRaisesRegex(ValueError, "edge"):
            weld_matching_loop(join.vertices, join.faces, self.body, self.bf, join.seam[:-1])
        repeated = np.r_[join.seam, join.seam[0]]
        with self.assertRaisesRegex(ValueError, "loop"):
            weld_matching_loop(join.vertices, join.faces, self.body, self.bf, repeated)

    def test_bad_scale(self):
        with self.assertRaises(ValueError):
            Fit.measured(-0.03)


if __name__ == "__main__":
    unittest.main()
