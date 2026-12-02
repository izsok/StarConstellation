"""Synthetic training data.

Two generators:
  * `synth_star_list` – a list of (x, y, brightness) as the OpenCV detector would report
    it for a camera frame. This is what the classifier is trained on (after rendering).
    All augmentations from the README happen here: rotation, scale, translation, mild
    perspective/shear, star dropout, extra background stars, brightness noise.
    Mirroring is deliberately NOT applied – a mirrored constellation is a different shape.
  * `synth_photo` – a realistic-ish grayscale night-sky photo (Gaussian star blobs, sky
    gradient, sensor noise, hot pixels), used to test the detector end to end.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import catalog
from .render import Star

FRAME_SIZES = ((640, 480), (480, 640), (720, 720))


def _flux(mag: np.ndarray) -> np.ndarray:
    return np.power(10.0, -0.4 * mag)


def _random_affine(rng: np.random.Generator) -> np.ndarray:
    """Rotation x small anisotropic scale x small shear; determinant always > 0 (no mirror)."""
    theta = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    sx, sy = rng.uniform(0.9, 1.1, size=2)
    shear = rng.uniform(-0.08, 0.08)
    return rot @ np.array([[sx, shear], [0.0, sy]])


def place_constellation(key: str, width: int, height: int, rng: np.random.Generator,
                        scale_range=(0.35, 0.85)) -> Tuple[np.ndarray, np.ndarray]:
    """Return (points (N,2) in frame pixels, magnitudes (N,)) for a randomly placed constellation."""
    c = catalog.by_key(key)
    pts = catalog.project(c) - 0.5
    pts = pts @ _random_affine(rng).T
    side = min(width, height)
    pts *= side * rng.uniform(*scale_range)

    # Translate so the figure lies inside the centred square crop (with a small margin).
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    margin = 0.04 * side
    crop_lo = np.array([(width - side) / 2 + margin, (height - side) / 2 + margin])
    crop_hi = crop_lo + side - 2 * margin
    min_t = crop_lo - lo
    max_t = crop_hi - hi
    t = np.where(max_t > min_t, rng.uniform(np.minimum(min_t, max_t), np.maximum(min_t, max_t)),
                 (min_t + max_t) / 2)
    return pts + t, catalog.magnitudes(c)


def _background_stars(rng: np.random.Generator, width: int, height: int, count: int,
                      bright: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.stack([rng.uniform(0, width, count), rng.uniform(0, height, count)], axis=1)
    if bright:
        mags = rng.uniform(0.3, 5.0, count)
    else:
        mags = 2.6 + 2.9 * np.sqrt(rng.uniform(0, 1, count))  # mostly faint
    return pts, mags


def synth_star_list(key: str, rng: np.random.Generator,
                    frame: Optional[Tuple[int, int]] = None) -> Tuple[List[Star], int, int]:
    width, height = frame or FRAME_SIZES[rng.integers(len(FRAME_SIZES))]

    if key == catalog.NONE_KEY:
        pts, mags = _background_stars(rng, width, height, int(rng.integers(4, 40)), bright=True)
    else:
        pts, mags = place_constellation(key, width, height, rng)
        n = len(pts)
        keep = rng.uniform(0, 1, n) >= rng.uniform(0, 0.2)
        min_keep = int(np.ceil(0.7 * n))
        if keep.sum() < min_keep:
            keep[rng.permutation(np.flatnonzero(~keep))[: min_keep - keep.sum()]] = True
        pts, mags = pts[keep], mags[keep]
        pts = pts + rng.normal(0, 1.5, pts.shape)
        bg_pts, bg_mags = _background_stars(rng, width, height, int(rng.integers(0, 26)))
        pts = np.concatenate([pts, bg_pts])
        mags = np.concatenate([mags, bg_mags])

    mags = mags + rng.normal(0, 0.25, len(mags))
    gamma = rng.uniform(0.4, 1.0)  # camera / detector non-linearity (saturation)
    brightness = _flux(mags) ** gamma
    stars = [(float(x), float(y), float(b)) for (x, y), b in zip(pts, brightness)]
    return stars, width, height


def synth_photo(key: str, rng: np.random.Generator, width: int = 640, height: int = 480
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (uint8 grayscale image, (N,2) true positions of the constellation's stars)."""
    if key == catalog.NONE_KEY:
        true_pts = np.zeros((0, 2))
        pts, mags = _background_stars(rng, width, height, 25, bright=True)
    else:
        true_pts, true_mags = place_constellation(key, width, height, rng, scale_range=(0.5, 0.8))
        bg_pts, bg_mags = _background_stars(rng, width, height, 15)
        pts = np.concatenate([true_pts, bg_pts])
        mags = np.concatenate([true_mags, bg_mags])

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Light-pollution gradient towards the bottom edge + dark sky floor.
    img = 12.0 + 30.0 * (yy / height) ** 2
    flux = _flux(mags)
    for (x, y), f in zip(pts, flux):
        peak = 235.0 * min(1.0, (f / _flux(np.array(2.0))) ** 0.5)
        sigma = 1.2 + 1.3 * min(1.0, f / _flux(np.array(0.5)))
        x0, x1 = int(max(0, x - 8)), int(min(width, x + 9))
        y0, y1 = int(max(0, y - 8)), int(min(height, y + 9))
        img[y0:y1, x0:x1] += peak * np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2)
                                           / (2 * sigma ** 2))
    img += rng.normal(0, 4.0, img.shape)
    hot = rng.integers(0, width * height, 30)  # single-pixel hot pixels
    img.reshape(-1)[hot] = 255
    return np.clip(img, 0, 255).astype(np.uint8), true_pts
