"""Step 1 – OpenCV star detector.

Python twin of `app/src/main/java/.../vision/StarDetector.kt`. Used to turn real photos
(e.g. the Kaggle datasets) into star lists with exactly the same processing the app
applies to camera frames, and to test the parameters on synthetic photos.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .render import Star

BLUR_KERNEL = 5
TOPHAT_KERNEL = 15
AUTO_SIGMA = 3.0
AUTO_MIN = 28.0
AUTO_MAX = 200.0
MIN_AREA = 2.0
MAX_AREA_FRACTION = 0.002
MAX_STARS = 30
# Star-shape filter: a (blurred) star is a small, compact, filled disk. Drawn rings, lines and
# text (e.g. the app's own saved snapshots) fail at least one of these.
MAX_ASPECT = 2.0        # longer / shorter bounding-box side
MIN_FILL = 0.45         # lit pixels / bounding-box area (a disk is ~0.79, a thin ring ~0.25)
MIN_CENTER_RATIO = 0.6  # brightness at the centroid / blob peak: stars peak in the middle,
                        # letters like 'e', 'o', 's' have their centroid in a gap
MAX_SIDE = 15           # = top-hat kernel; larger structures are not point sources


def auto_threshold(tophat: np.ndarray) -> float:
    mean, std = cv2.meanStdDev(tophat)
    return float(np.clip(mean[0][0] + AUTO_SIGMA * std[0][0], AUTO_MIN, AUTO_MAX))


def is_star_shaped(w: int, h: int, lit_pixels: int) -> bool:
    return (max(w, h) <= MAX_SIDE
            and max(w, h) <= MAX_ASPECT * min(w, h)
            and lit_pixels >= MIN_FILL * w * h)


def detect_stars(image: np.ndarray, threshold: Optional[float] = None,
                 max_stars: int = MAX_STARS) -> List[Star]:
    """Return up to `max_stars` (x, y, brightness) tuples sorted by brightness (desc).

    threshold=None -> automatic (mean + 3·std of the background-subtracted image).
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_KERNEL, TOPHAT_KERNEL))
    tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, k_tophat)

    t = auto_threshold(tophat) if threshold is None else float(threshold)
    _, binary = cv2.threshold(tophat, t, 255, cv2.THRESH_BINARY)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = MAX_AREA_FRACTION * gray.shape[0] * gray.shape[1]
    stars: List[Star] = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if w * h < MIN_AREA or area > max_area:
            continue
        mask = binary[y:y + h, x:x + w]
        if not is_star_shaped(w, h, cv2.countNonZero(mask)):
            continue
        weighted = cv2.bitwise_and(tophat[y:y + h, x:x + w], tophat[y:y + h, x:x + w], mask=mask)
        m = cv2.moments(weighted, binaryImage=False)
        if m["m00"] <= 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        peak = float(weighted.max())
        if weighted[min(h - 1, int(round(cy))), min(w - 1, int(round(cx)))] < MIN_CENTER_RATIO * peak:
            continue
        stars.append((x + cx, y + cy, float(m["m00"])))

    stars.sort(key=lambda s: -s[2])
    return stars[:max_stars]
