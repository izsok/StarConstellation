"""Generate the synthetic train / validation / test star-map datasets.

    python generate_synthetic.py --per-class 1500
"""
import argparse
from pathlib import Path

from constellation_ml import catalog
from constellation_ml.dataset import make_synthetic, save

DATA = Path(__file__).parent / "data"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    splits = {"train": a.per_class, "val": max(50, a.per_class // 6), "test": max(50, a.per_class // 6)}
    for i, (name, n) in enumerate(splits.items()):
        x, y = make_synthetic(n, seed=a.seed + 1000 * i)
        save(DATA / f"synthetic_{name}.npz", x, y)
        print(f"{name}: {len(x)} images, classes={list(catalog.LABELS)}")


if __name__ == "__main__":
    main()
