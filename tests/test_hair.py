"""Coverage and strand direction on synthetic guides."""

import unittest

import numpy as np

from img2blend.hair import (
    COLS,
    DEPTH_ORIGIN,
    RIM,
    coordinates,
    crown_support,
    direction,
    from_radial,
    front_depth,
    relax,
    surface,
)


class SurfaceTest(unittest.TestCase):
    def test_hole_behind_an_intact_crest_fails_before_interpolation(self):
        x, z = np.mgrid[-99:100, -99:100]
        y = np.sqrt(np.maximum(0.0, 110.0**2 - x * x - z * z))
        scalp = np.array([1.0, 71.0, 5.0])
        cap = np.stack((x, y, z), axis=-1)[y > 0]
        self.assertLess(crown_support(scalp + cap, scalp, [92.0] * 3), 1.0)
        cut = cap[(cap[:, 0] - 27.0) ** 2 + (cap[:, 2] + 39.0) ** 2 > 17.0**2]
        # A second, internal surface must not conceal a hole either.
        with self.assertRaisesRegex(ValueError, "Unsupported crown"):
            crown_support(scalp + np.vstack((cut, cap * 0.68)), scalp, [92.0] * 3)

    def test_pole_to_lower_nape_round_trip(self):
        rng = np.random.default_rng(1808)
        centre = [-2.0, 103.0, 19.0]
        ray = rng.uniform(-np.pi, np.pi, 4096)
        distance = np.r_[0.0, RIM, rng.uniform(0.0, 380.0, 4094)]
        radius = rng.uniform(75.0, 163.0, 4096)
        points = from_radial(ray, distance, radius, centre)
        projected = from_radial(*coordinates(points, centre), centre)
        np.testing.assert_allclose(points, projected, atol=1.0e-9)
        self.assertLess(points[distance > RIM + 180.0, 1].max(), -75.0)

    def test_measure_outer_shell_and_leave_room_for_ridges(self):
        a, s = np.meshgrid(np.arange(COLS) * 2.0 * np.pi / COLS - np.pi, np.arange(361.0))
        r = 122.0 + 8.0 * np.cos(a) * np.sin(s * 0.051)

        def shell(radius):
            return from_radial(a.ravel(), s.ravel(), radius.ravel(), np.zeros(3))

        both = np.concatenate([shell(r), shell(r - 13.0)])
        field, ends = surface(both, np.zeros(3))
        np.testing.assert_allclose(field[25:350], r[25:350], atol=0.2)
        np.testing.assert_allclose(ends, 360.0, atol=1.0e-5)
        self.assertLess(np.ptp(field[0]), 1.0e-5)

    def test_depth_uses_outer_front_instead_of_back_wall(self):
        points = np.array([[11.0, 42.0, z] for z in (18.0, 43.0, -103.0)])
        x, y = (points[0, :2] - DEPTH_ORIGIN).astype(int)
        self.assertAlmostEqual(front_depth(points)[y, x], 43.0, places=4)

    def test_follow_lit_strands_without_moving_the_endpoints(self):
        y, x = np.indices((160, 160))
        photo = 92.0 + 51.0 * np.sin(0.26 * x + 0.81 * np.sin(0.103 * y))
        stroke = np.stack((np.full(41, 92.0), np.linspace(11.0, 146.0, 41)), axis=1)
        steered = relax(stroke, direction(photo, 4.0), 0.82)
        np.testing.assert_allclose(steered[[0, -1]], stroke[[0, -1]], atol=1.0e-5)
        self.assertGreater(np.ptp(steered[:, 0]), 1.0)
        np.testing.assert_allclose(
            relax(stroke, direction(np.zeros_like(photo), 4.0), 0.82), stroke
        )
