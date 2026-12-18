"""Build a Hunyuan conditioning silhouette in the neutral camera's coordinates.

Inputs are a front-on, unobstructed, neutral adult portrait (hair tied back,
shoulders visible) and the matching 478 MediaPipe landmarks in pixels.
All thresholds are fractions of the distance between the eyes. No actor
names or image-specific polygons are used. RGB values stay untouched.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Ordered face perimeter. Exclude the pinna, hair and throat from the
# high-confidence face region. The same perimeter gates texture projection.
OVAL = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]


def load_points(path):
    record = json.loads(Path(path).read_text())
    return np.asarray(record["points"] if isinstance(record, dict) else record, dtype=float)[:, :2]


def frame(points, width, height):
    p = np.asarray(points, dtype=float)[:, :2]
    if p.shape != (478, 2) or not np.isfinite(p).all():
        raise ValueError("Need 478 finite face and iris landmarks")
    distance = np.linalg.norm(p[473] - p[468])
    if distance < 102:
        raise ValueError("Use a larger neutral portrait with at least 102 pixels between the eyes")
    left, right = p[[33, 133]].mean(0), p[[362, 263]].mean(0)
    axis = right - left
    axis /= np.linalg.norm(axis)
    centre = (left + right) / 2.0
    if axis[0] < 0.9945:
        raise ValueError("Face the camera upright. Eye-line tilt exceeds six degrees")
    basis = np.array([axis, [-axis[1], axis[0]]])
    q = (p - centre) @ basis.T / distance
    if abs(q[1, 0]) > 0.18 or abs(q[234, 0] + q[454, 0]) > 0.32:
        raise ValueError("Use a frontal plate. Nose or cheek landmarks indicate a turned head")
    if abs(q[13, 1] - q[14, 1]) > 0.067:
        raise ValueError(
            "Close the mouth for the neutral head. Use an expressive portrait for the optional art reference"
        )
    if not 1.28 < q[152, 1] < 2.22 or not 0.81 < -q[234, 0] < 1.42:
        raise ValueError("Face proportions are outside the usable calibration range")
    if min(centre[0], width - centre[0]) < 1.24 * distance or centre[1] < 1.55 * distance:
        raise ValueError("Frame the full head, including the crown and both ears")
    if height - p[152, 1] < 0.38 * distance:
        raise ValueError("Leave some uncovered neck visible below the jaw")
    return centre, basis, distance, q


def silhouette(picture, landmarks):
    """Return an RGBA PIL image with exactly one component and a rounded neck.

    The crown, ears and neck use probable labels. GrabCut chooses hairline and
    skin edges using the actual picture. Hard seeds protect facial features,
    enforce a clear background and prevent shirt material entering the scan.
    An existing alpha mask, when available, limits the admissible region.
    """
    rgba = np.asarray(picture.convert("RGBA"))
    height, width = rgba.shape[:2]
    centre, axes, ipd, q = frame(landmarks, width, height)
    # Bound solve cost for large source plates. Apply the cleaned result
    # at full resolution with the original projection and colours intact.
    zoom = min(1.0, 1390.0 / max(width, height))
    size = (round(width * zoom), round(height * zoom))
    rgb = cv2.resize(rgba[:, :, :3], size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(rgba[:, :, 3], size, interpolation=cv2.INTER_AREA)
    yy, xx = np.indices(rgb.shape[:2], dtype=np.float32)
    xx = (xx - centre[0] * zoom) / (ipd * zoom)
    yy = (yy - centre[1] * zoom) / (ipd * zoom)
    x, y = axes[0, 0] * xx + axes[0, 1] * yy, axes[1, 0] * xx + axes[1, 1] * yy
    height_chin = q[152, 1]
    width_cheek = 0.5 * (q[454, 0] - q[234, 0])
    # At a neutral hairline, the top of the forehead is roughly halfway
    # from the eyes to the crown. Keep the uncertain band deliberately wide.
    crown = float(np.clip(-q[10, 1] + 1.11, 1.69, 2.06))
    centre_line = np.clip(q[152, 0], -0.08, 0.08)
    xa = abs(x - centre_line * np.clip(y / height_chin, 0.0, 1.0))
    vault = (x / (width_cheek + 0.109)) ** 2 + ((y + 0.043) / (crown - 0.043)) ** 2
    ears = ((xa - 1.01 * width_cheek) / 0.252) ** 2 + ((y - 0.213) / 0.514) ** 2
    neck_half = np.clip(0.5 * (q[397, 0] - q[172, 0]) - 0.031, 0.64, 0.943)
    throat = height_chin + 0.63 - 0.145 * xa**2
    flare = np.clip((y - height_chin - 0.12) * 0.38, 0.0, 0.142)
    neck = (xa < neck_half + flare) & (y > 0.405) & (y < throat)
    likely = (vault < 1.0) | (ears < 1.0) | neck
    possible = (
        (vault < 1.396) | (ears < 2.23) | ((xa < neck_half + 0.19 + flare) & (y > 0.12))
    ) & (y < throat + 0.05)
    certain = (vault < 0.59) | ((xa < neck_half - 0.208) & (y > 0.2) & (y < throat - 0.08))
    inside = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.rint(landmarks[OVAL, :2] * zoom).astype(np.int32)], 1)
    certain |= cv2.erode(inside, np.ones((7, 7), np.uint8)).astype(bool)
    labels = np.where(
        certain,
        cv2.GC_FGD,
        np.where(likely, cv2.GC_PR_FGD, np.where(possible, cv2.GC_PR_BGD, cv2.GC_BGD)),
    ).astype(np.uint8)
    labels[alpha < 120] = cv2.GC_BGD
    has_alpha = np.mean(alpha < 120) > 0.05
    if has_alpha:
        # Use supplied transparency where the original hair met the sky.
        # Reclassifying nearly black hair against transparent black loses
        # most of the crown. Existing fabric still needs to be removed.
        keep = (alpha >= 120) & (y < throat)
        samples = keep & (xa < 0.43) & (y > height_chin + 0.027) & (y < height_chin + 0.144)
        if np.count_nonzero(samples) > 12:
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            base = np.median(lab[samples], axis=0)
            chroma = np.linalg.norm(lab[:, :, 1:] - base[1:], axis=2)
            material = (chroma > 15.0) | (abs(lab[:, :, 0] - base[0]) > 58.0)
            # Only classify rows below the mandible. A beard is allowed.
            keep &= ~((y > height_chin + 0.066 - 0.28 * xa**2) & material)
    else:
        cv2.setRNGSeed(42)
        cv2.grabCut(rgb, labels, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
        keep = ((labels & 1) != 0) & (y < throat) & (alpha >= 120)
    # Stop a matching shirt or backdrop becoming an accidental pedestal.
    keep &= (y < height_chin - 0.25) | (xa < neck_half + 0.111 + flare)
    _, ids = cv2.connectedComponents(keep.astype(np.uint8))
    label = ids[round(centre[1] * zoom), round(centre[0] * zoom)]
    if label == 0:
        raise ValueError("No connected silhouette through the bridge of the nose")
    keep = (ids == label).astype(np.uint8)
    contours = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(keep, contours, -1, 1, cv2.FILLED)
    if np.any(keep[[0, -1]]) or np.any(keep[:, [0, -1]]):
        raise ValueError("Cropped crown, ear or neck. Widen the frame around the head")
    if keep.sum() / ((ipd * zoom) ** 2) < 6.15:
        raise ValueError("Incomplete head silhouette. Use even light and a plain background")
    matte = cv2.resize(keep * 255, (width, height), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(np.dstack((rgba[:, :, :3], matte)))


def condition(plate, record, target):
    with Image.open(plate) as picture:
        result = silhouette(picture, load_points(record))
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    result.save(target)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("neutral", type=Path)
    parser.add_argument("landmarks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(condition(args.neutral, args.landmarks, args.output).getbbox())
