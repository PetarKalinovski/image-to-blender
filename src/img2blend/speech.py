"""Compress measured point displacement into morph targets and animation curves."""

import numpy as np


def compress(deltas, landmarks, rank=24):
    """Use PCA on facial landmarks, then regress modes for every original vertex."""
    if deltas.ndim != 3 or deltas.shape[-1] != 3 or not np.isfinite(deltas).all():
        raise ValueError("Need finite frames x vertices x 3 offsets in metres")
    if rank < 1 or not len(landmarks) or min(landmarks) < 0 or max(landmarks) >= deltas.shape[1]:
        raise ValueError("Invalid rank or landmark indices")
    samples = deltas[:, landmarks].reshape(len(deltas), -1).astype(float)
    # SVD avoids constructing a large square matrix for short clips.
    u, s, _ = np.linalg.svd(samples, full_matrices=False)
    if not s.size or not s[0]:
        raise ValueError("No motion at the selected landmarks")
    count = min(rank, int((s > s[0] * 1e-8).sum()))
    score = u[:, :count] / np.abs(u[:, :count]).max(axis=0)
    modes = np.linalg.pinv(score) @ deltas.reshape(len(deltas), -1)
    error = (samples - score @ (score.T @ samples / np.square(score).sum(0)[:, None])).reshape(
        -1, 3
    )
    return (
        modes.reshape(count, -1, 3),
        score,
        {
            "modes": count,
            "retained": float(np.square(s[:count]).sum() / np.square(s).sum()),
            "p95_mm": float(np.percentile(np.linalg.norm(error, axis=1), 95) * 1000),
        },
    )


def validate(path):
    with np.load(path, allow_pickle=False) as obj:
        v, f = obj["v"], obj["f"]
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError("Invalid positions or triangle indices")
        if "delta" in obj or "score" in obj:
            d, s = obj["delta"], obj["score"]
            if (
                d.ndim != 3
                or d.shape[1:] != v.shape
                or s.ndim != 2
                or s.shape[1] != len(d)
                or not len(s)
                or not len(d)
                or not 1 <= int(obj["fps"]) <= 240
                or not np.isfinite(d).all()
                or not np.isfinite(s).all()
                or abs(s).max() > 1.00001
            ):
                raise ValueError("Invalid voice modes, scores or frame rate")
