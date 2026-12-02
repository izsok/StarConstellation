"""Dataset building: synthetic star lists -> rendered star maps (+ optional real photos)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from . import catalog
from .render import SIZE, render_star_map
from .synth import synth_star_list


def make_synthetic(per_class: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = per_class * len(catalog.LABELS)
    x = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    y = np.zeros((n,), dtype=np.int64)
    i = 0
    for label, key in enumerate(catalog.LABELS):
        for _ in range(per_class):
            stars, w, h = synth_star_list(key, rng)
            x[i] = render_star_map(stars, w, h)
            y[i] = label
            i += 1
    return x, y


def save(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, y=y)


def load(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["x"], data["y"]
