import unittest

import numpy as np

from img2blend.strands import StrandDynamics


class Hair(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, 0.025, 0.01),
                (0.0, 0.04, 0.008),
                (0.0, 0.07, 0.0),
                (0.01, 0.0, 0.0),
                (0.01, 0.02, 0.003),
                (0.01, 0.04, 0.002),
            ],
            dtype=np.float32,
        )
        self.index = [0, 4, 7]

    def test_pinned_and_inextensible(self):
        sim = StrandDynamics(self.p, self.index, frequency=[1.9, 3.1], travel=[0.019, 0.012])
        steps = np.array([1, 2, 3, 5, 6])

        def lengths(x):
            return np.linalg.norm(x[steps] - x[steps - 1], axis=1)

        for _ in range(50):
            sim.step(1 / 60, [[5, 1, -0.5], [-10, -2, 0]])
            q = sim.positions()
            np.testing.assert_array_equal(q[[0, 4]], self.p[[0, 4]])
            np.testing.assert_allclose(lengths(self.p), lengths(q), atol=1e-7)
            self.assertTrue((np.linalg.norm(sim.offset, axis=1) <= [0.019001, 0.012001]).all())
        self.assertGreater(q[3, 0], 0.001)
        self.assertLess(q[6, 0], self.p[6, 0])

    def test_loose_strand_settles_while_bound_strand_stays_put(self):
        sim = StrandDynamics(self.p, self.index, travel=[0.02, 0.0])
        sim.step(0.1, [6, 0, 0])
        self.assertGreater(sim.positions()[3, 0], 0.005)
        np.testing.assert_array_equal(sim.positions()[4:], self.p[4:])
        for _ in range(120):
            sim.step(1 / 60, [0, 0, 0])
        np.testing.assert_allclose(sim.positions(), self.p, atol=1e-6)

    def test_neighbors_share_motion_without_unpinning_roots(self):
        sim = StrandDynamics(self.p, self.index, travel=[0.04, 0.04])
        sim.step(0.08, [[4, 0, 0], [0, 0, 0]])
        independent = sim.positions()
        sim.group(strength=[0, 0.7], radius=0.06)
        coupled = sim.positions()
        np.testing.assert_array_equal(coupled[:5], independent[:5])
        self.assertGreater(coupled[-1, 0], independent[-1, 0])
        np.testing.assert_array_equal(sim.positions(), coupled)
        sim = StrandDynamics(self.p[:4], [0, 4])
        sim.group()
        np.testing.assert_array_equal(sim.positions(), self.p[:4])

    def test_validation_and_duplicate_samples(self):
        for offsets in [[1, 4, 7], [0, 5], [0, 1, 7], [0, 5, 4, 7], [0, 3.2, 7]]:
            with self.assertRaises(ValueError):
                StrandDynamics(self.p, offsets)
        with self.assertRaises(ValueError):
            StrandDynamics(self.p, self.index, frequency=0.0)
        p = self.p.copy()
        p[2] = p[1]
        sim = StrandDynamics(p, self.index)
        for a in [[0, 1], [0, np.nan, 0]]:
            with self.assertRaises(ValueError):
                sim.step(0.1, a)
        sim.step(0.2, [3, 1, 0])
        np.testing.assert_array_equal(sim.positions()[1], sim.positions()[2])
