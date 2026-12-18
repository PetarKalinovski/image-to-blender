"""Damped first bending mode for a groom made of variable-length polylines."""

import math

import numpy as np


class StrandDynamics:
    """Integrate one spring per strand, then reconstruct its inextensible curve.

    Store hair points in metres from root to tip, concatenated into (N, 3).
    offsets[i]:offsets[i+1] selects strand i. Frequencies in Hz, damping ratios
    and maximum tip travel in metres may each be scalar or one value per hair.
    """

    def __init__(self, points, offsets, frequency=2.8, damping=0.48, travel=0.02):
        self.rest = np.array(points, np.float32, copy=True)
        if self.rest.ndim != 2 or self.rest.shape[1] != 3 or not np.isfinite(self.rest).all():
            raise ValueError("Expected finite XYZ points")
        offsets = np.asarray(offsets)
        if (
            offsets.ndim != 1
            or len(offsets) < 2
            or offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or offsets[-1] != len(points)
            or np.any(np.diff(offsets.astype(np.int64)) < 2)
        ):
            raise ValueError("Provide consecutive ranges with at least two points each")
        offsets = offsets.astype(np.intp)
        self.roots = offsets[:-1]
        self.tips = offsets[1:] - 1
        self.coupling = None
        self.ids = np.repeat(np.arange(len(self.roots), dtype=np.int32), np.diff(offsets))
        self.edges = np.diff(self.rest, axis=0, prepend=self.rest[:1])
        self.edges[self.roots] = 0
        self.lengths = np.linalg.norm(self.edges, axis=1)
        arc = self._accumulate(self.lengths)
        total = arc[offsets[1:] - 1]
        if np.any(total < 1e-7):
            raise ValueError("Each strand needs positive length")
        # The derivative of the mode vanishes at the root. Its integral
        # reaches one at the tip regardless of the number of input samples.
        u = (arc / total[self.ids]).astype(np.float32)
        mode = u * u * (1.5 - 0.5 * u)
        self.bend = np.diff(mode, prepend=mode[:1])
        self.bend[self.roots] = 0

        def column(x):
            return np.broadcast_to(np.asarray(x, dtype=np.float32), (len(self.roots),)).copy()[
                :, None
            ]

        self.omega = column(frequency) * (2 * math.pi)
        self.drag = 2 * column(damping) * self.omega
        self.limit = column(travel)
        if not all(np.isfinite(x).all() for x in (self.omega, self.drag, self.limit)):
            raise ValueError("Non-finite spring settings")
        if self.omega.min() <= 0 or self.drag.min() < 0 or self.limit.min() < 0:
            raise ValueError("Expected positive frequency and nonnegative damping and travel")
        self.offset = np.zeros((len(self.roots), 3), np.float32)
        self.velocity = np.zeros_like(self.offset)

    def group(self, strength=0.6, radius=0.016, neighbors=18, directions=None):
        """Blend nearby responses at reconstruction time, retaining independent springs.

        Build this sparse matrix once per groom. Compare the ends, directions
        and upper sections of the curves, so crossing locks can move apart.
        """
        from scipy.sparse import csr_matrix, diags
        from scipy.spatial import cKDTree

        n = len(self.tips)
        strength = np.broadcast_to(np.asarray(strength, dtype=np.float32), (n,))
        if not np.all((0 <= strength) & (strength <= 1)):
            raise ValueError("Use a coupling strength between zero and one")
        if (
            not math.isfinite(radius)
            or radius <= 0
            or not isinstance(neighbors, int)
            or neighbors < 1
        ):
            raise ValueError("Use a positive radius and neighbor count")
        ends = self.rest[self.tips]
        if directions is None:
            directions = self.edges[self.tips]
        directions = np.asarray(directions, dtype=np.float32)
        if directions.shape != ends.shape or not np.isfinite(directions).all():
            raise ValueError("Expected one finite tip direction per strand")
        directions = directions / np.maximum(
            np.linalg.norm(directions, axis=1, keepdims=True), 1e-9
        )
        mid = self.roots + ((self.tips + 1 - self.roots) * 0.6).astype(np.intp)
        features = np.column_stack((ends, self.rest[mid] * 0.7, directions * 0.012))
        k = min(n, neighbors)
        dist, idx = cKDTree(features).query(features, k=list(range(1, k + 1)))
        weight = np.exp(-np.square(dist / radius))
        weight[idx == np.arange(n)[:, None]] = 0.7
        weight /= weight.sum(axis=1, keepdims=True)
        mixed = csr_matrix(
            (weight.ravel(), (np.arange(n).repeat(k), idx.ravel())), shape=(n, n), dtype=np.float32
        )
        self.coupling = diags(1 - strength) + diags(strength) @ mixed

    def _accumulate(self, increments):
        # Subtract each root's running sum in double precision, even for large grooms.
        total = np.cumsum(increments, dtype=np.float64, axis=0)
        return total - total[self.roots][self.ids]

    def step(self, dt, acceleration):
        """Apply net acceleration in the rest frame (m/s²) for dt seconds.

        Include head inertia, relative gravity and airflow in this input.
        Pass one XYZ vector or an (S, 3) array for S strands.
        """
        a = np.asarray(acceleration, dtype=np.float32)
        if a.shape not in {(3,), self.offset.shape} or not np.isfinite(a).all():
            raise ValueError("Expected one acceleration vector or one per strand")
        if not math.isfinite(dt) or not 0 < dt <= 1:
            raise ValueError("Use a time step in (0, 1] seconds")
        steps = math.ceil(dt * max(120, float(self.omega.max()) * 4))
        h = dt / steps
        retain = np.exp(-self.drag * h)
        spring = self.omega**2
        for _ in range(steps):
            self.velocity += h * (a - spring * self.offset)
            self.velocity *= retain
            self.offset += h * self.velocity
            radius = np.linalg.norm(self.offset, axis=1, keepdims=True)
            excess = radius[:, 0] > self.limit[:, 0]
            if excess.any():
                normal = self.offset[excess] / radius[excess]
                self.offset[excess] = normal * self.limit[excess]
                speed = (normal * self.velocity[excess]).sum(axis=1, keepdims=True)
                self.velocity[excess] -= normal * np.maximum(speed, 0)

    def positions(self):
        """Project deformed edges to their rest lengths and integrate from fixed roots."""
        offset = self.offset
        if self.coupling is not None:
            offset = self.coupling @ offset
            size = np.linalg.norm(offset, axis=1, keepdims=True)
            offset *= np.minimum(1, self.limit / np.maximum(size, 1e-9))
        edges = self.edges + self.bend[:, None] * offset[self.ids]
        norm = np.linalg.norm(edges, axis=1)
        valid = norm > 1e-9
        edges[~valid] = self.edges[~valid]
        scale = np.divide(self.lengths, norm, out=np.ones_like(norm), where=valid)
        edges *= scale[:, None]
        return self.rest + self._accumulate(edges - self.edges).astype(np.float32)
