"""Measure frontal reference and in-engine face proportions at equal eye spacing.

Run python -m img2blend.measure paths... with MediaPipe 0.10.21 on Python 3.12.

The scores are a geometric diagnostic. Different expressions, eye focus and
camera lenses change them. Use a matched frontal pose for regression checks.
"""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def landmarks(detector, image, strict=False):
    height, width = image.shape[:2]
    result = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks:
        raise ValueError("No detectable face")
    if strict and len(result.multi_face_landmarks) != 1:
        raise ValueError("Use a single portrait. Multiple people detected")
    face = result.multi_face_landmarks[0]
    return np.array([[p.x * width, p.y * height, p.z * width] for p in face.landmark])


def report(p):
    centre = p[[468, 473], :2].mean(axis=0)
    mag = np.linalg.norm(p[473, :2] - p[468, :2])
    v = (p[:, :2] - centre) / mag

    def length(a, b):
        return float(np.linalg.norm(v[a] - v[b]))

    record = {
        "eye_l": length(159, 145),
        "eye_r": length(386, 374),
        "width": length(234, 454),
        "jaw": length(172, 397),
        "mouth": length(61, 291),
        "lip": length(0, 17),
        "nose": length(98, 327),
        "brow": length(105, 159),
        "chin": float(v[152, 1]),
        "mouth_y": float(v[13, 1]),
    }
    for key, corners in {"L": [33, 133, 468], "R": [362, 263, 473]}.items():
        l, r, i = corners
        record["iris_" + key] = float((v[i, 0] - v[l, 0]) / (v[r, 0] - v[l, 0]))
    return {k: round(x, 4) for k, x in record.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pictures", nargs="+", type=Path)
    ap.add_argument("--records", type=Path)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    if args.records:
        args.records.mkdir(parents=True, exist_ok=True)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=2 if args.strict else 1,
        refine_landmarks=True,
        min_detection_confidence=0.48,
    ) as detector:
        for path in args.pictures:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            try:
                points = landmarks(detector, image, args.strict)
            except ValueError:
                if args.strict:
                    raise
                print(path.stem, "no face")
                continue
            props = report(points)
            if args.records:
                record = {"points": points.tolist(), "metrics": props, "image": str(path)}
                (args.records / (path.stem + ".json")).write_text(json.dumps(record))
            print(path.stem, " ".join(f"{k}={v:.3f}" for k, v in props.items()))


if __name__ == "__main__":
    main()
