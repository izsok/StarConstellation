"""Convert real photos (e.g. the Kaggle datasets) into star maps with the app's own pipeline.

Expected layout: one sub-folder per class anywhere below --src, e.g.
    data/kaggle/StarConstellation2/train/orion/*.jpg
Folder names are matched case-insensitively via ALIASES; unknown folders are skipped.

    python preprocess.py --src data/kaggle --out data/real.npz
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from constellation_ml import catalog
from constellation_ml.dataset import save
from constellation_ml.detect import detect_stars
from constellation_ml.render import render_star_map

ALIASES = {
    "orion": "orion",
    "ursa major": "ursa_major", "ursa_major": "ursa_major", "ursamajor": "ursa_major",
    "big dipper": "ursa_major", "big_dipper": "ursa_major", "bigdipper": "ursa_major",
    "plough": "ursa_major", "goncolszeker": "ursa_major",
    "cassiopeia": "cassiopeia", "kassziopeia": "cassiopeia",
    "sagittarius": "sagittarius", "nyilas": "sagittarius", "teapot": "sagittarius",
    "none": "none", "other": "none", "random": "none",
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def class_of(path: Path):
    for part in reversed(path.parent.parts):
        key = ALIASES.get(part.lower().replace("-", " "))
        if key:
            return key
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/kaggle"))
    p.add_argument("--out", type=Path, default=Path("data/real.npz"))
    a = p.parse_args()

    xs, ys, skipped = [], [], 0
    for img_path in sorted(a.src.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXT:
            continue
        key = class_of(img_path)
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if key is None or img is None:
            skipped += 1
            continue
        stars = detect_stars(img)
        xs.append(render_star_map(stars, img.shape[1], img.shape[0]))
        ys.append(catalog.LABELS.index(key))
    if not xs:
        raise SystemExit(f"No usable images under {a.src} (skipped {skipped}).")
    save(a.out, np.stack(xs), np.array(ys))
    counts = {k: int((np.array(ys) == i).sum()) for i, k in enumerate(catalog.LABELS)}
    print(f"Saved {len(xs)} real star maps to {a.out}: {counts} (skipped {skipped})")


if __name__ == "__main__":
    main()
