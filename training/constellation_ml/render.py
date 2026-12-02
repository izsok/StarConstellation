"""Star-map renderer: turns a list of detected stars into the classifier's input image.

This is a *specification* shared with the Android app
(`app/src/main/java/.../vision/StarMapRenderer.kt`). Both implementations must
produce byte-identical images; `tests/test_render.py` writes a golden fixture that
the Kotlin unit test checks against. Change both sides together.

Rules:
  1. Centre-crop the frame to a square of side min(width, height).
  2. Keep stars inside the crop, sort by brightness (descending, stable), keep MAX_STARS.
  3. Normalise brightness by the brightest kept star -> b in (0, 1].
  4. Map to SIZE x SIZE pixels and draw a filled white disk of radius 1 + 3 * sqrt(b):
     pixel (col, row) is lit iff (col - cx)^2 + (row - cy)^2 <= r^2.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

SIZE = 224
MAX_STARS = 25
MIN_RADIUS = 1.0
RADIUS_GAIN = 3.0

Star = Tuple[float, float, float]  # (x, y, brightness) in frame pixels


def render_star_map(stars: Sequence[Star], width: int, height: int, size: int = SIZE,
                    max_stars: int = MAX_STARS) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.uint8)
    side = float(min(width, height))
    ox = (width - side) / 2.0
    oy = (height - side) / 2.0

    inside = [s for s in stars if ox <= s[0] < ox + side and oy <= s[1] < oy + side and s[2] > 0]
    inside.sort(key=lambda s: -s[2])  # Python sort is stable, like Kotlin's sortedByDescending
    kept = inside[:max_stars]
    if not kept:
        return out

    b_max = kept[0][2]
    scale = size / side
    for x, y, brightness in kept:
        cx = (x - ox) * scale
        cy = (y - oy) * scale
        r = MIN_RADIUS + RADIUS_GAIN * math.sqrt(brightness / b_max)
        c0 = max(0, int(math.floor(cx - r)))
        c1 = min(size - 1, int(math.ceil(cx + r)))
        r0 = max(0, int(math.floor(cy - r)))
        r1 = min(size - 1, int(math.ceil(cy + r)))
        if c0 > c1 or r0 > r1:
            continue
        cols = np.arange(c0, c1 + 1, dtype=np.float64)
        rows = np.arange(r0, r1 + 1, dtype=np.float64)
        dx2 = (cols[None, :] - cx) ** 2
        dy2 = (rows[:, None] - cy) ** 2
        mask = dx2 + dy2 <= r * r
        out[r0:r1 + 1, c0:c1 + 1][mask] = 255
    return out
