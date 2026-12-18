import unittest

import numpy as np

from img2blend.fitting import edges, interpolation, outside, registration
from img2blend.review import framing


class FaceFit(unittest.TestCase):
    def test_only_outer_wall_can_attract_the_rig(self):
        patch = np.array(
            [[-20.0, 35.0, 120.0], [20.0, 35.0, 120.0], [-20.0, 65.0, 120.0], [20.0, 65.0, 120.0]]
        )
        shell = np.vstack((patch, patch - [0.0, 0.0, 2.5]))
        front = np.array([[0, 1, 2], [2, 1, 3]])
        faces = np.vstack((front, front[:, ::-1] + 4))
        for indices in (faces, faces[:, ::-1]):
            points, tri = outside(shell, indices)
            self.assertEqual(tri.shape, (2, 3))
            np.testing.assert_array_equal(points, patch)

    def test_interpolation_keeps_rigid_motion(self):
        pts = np.random.default_rng(320).normal(size=(32, 3))
        mass = np.linspace(0.01, 13.0, len(pts))
        motion = np.tile([1.3, -0.15, 4.6], (len(pts), 1))
        for sigma in (1.8, 3.2, 11.0):
            np.testing.assert_allclose(interpolation(pts, mass, sigma)(motion), motion, atol=1.0e-7)

    def test_lower_neck_locked(self):
        points = np.array(
            [[0.0, 0.0, 117.0], [4.0, 0.0, 117.0], [2.0, -61.0, 92.0], [4.0, -61.0, 89.0]]
        )
        faces = np.array([[0, 1, 2], [2, 1, 3]])
        motion = np.full_like(points, 5.0)
        result = edges(points, faces, motion, np.ones(len(points)))
        np.testing.assert_array_equal(result[2:], 0.0)

    def test_camera_registration_can_only_scale_and_translate(self):
        desired = np.zeros((478, 2))
        desired[[33, 133, 362, 263], 0] = [-0.045, -0.015, 0.015, 0.045]
        desired[[468, 473], 0] = [-0.0315, 0.0315]
        desired[[1, 61, 291, 13, 14, 152], 1] = [-0.04, -0.07, -0.07, -0.07, -0.07, -0.11]
        desired[[172, 397, 234, 454], 0] = [-0.055, 0.055, -0.063, 0.063]
        desired[[172, 397, 234, 454], 1] = [-0.07, -0.07, -0.007, -0.007]
        model = (desired - [0.001, -0.003]) / 1.11
        size, top = framing(-0.14, 0.14)
        px = (model - [0.0, top]) * [880.0 / size, -880.0 / size] + [439.5, -0.5]
        verts = np.column_stack([model, np.full(len(model), 0.093)])
        data = {
            "matrix": np.eye(4),
            "landmarks": desired * [1.0, -1.0],
            "origin": np.zeros(2),
            "pitch": 1.0,
            "eyes": [0.0, 0.0, 0.108],
            "v": verts,
        }
        matrix, placed = registration(data, px, -0.14, 0.14)
        np.testing.assert_allclose(matrix[:3, :3], 1.11 * np.eye(3), atol=1.0e-9)
        np.testing.assert_allclose(placed[:, :2], desired, atol=1.0e-9)
        np.testing.assert_allclose(placed[:, 2], 0.108)


if __name__ == "__main__":
    unittest.main()
