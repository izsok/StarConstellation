"""Constellation catalog: the single source of truth for training data and app templates.

Coordinates are J2000 right ascension / declination in degrees with visual magnitudes
(approximate values from the Yale Bright Star Catalogue / HYG database).
`lines` are index pairs into `stars` describing the classic stick figure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class CatalogStar:
    name: str
    ra_deg: float
    dec_deg: float
    mag: float


@dataclass(frozen=True)
class Constellation:
    key: str
    name_hu: str
    name_latin: str
    stars: Tuple[CatalogStar, ...]
    lines: Tuple[Tuple[int, int], ...]


def _hms(h: float, m: float, s: float) -> float:
    return (h + m / 60.0 + s / 3600.0) * 15.0


ORION = Constellation(
    key="orion",
    name_hu="Orion",
    name_latin="Orion",
    stars=(
        CatalogStar("Betelgeuse", _hms(5, 55, 10.3), 7.407, 0.50),   # 0
        CatalogStar("Rigel", _hms(5, 14, 32.3), -8.202, 0.13),       # 1
        CatalogStar("Bellatrix", _hms(5, 25, 7.9), 6.350, 1.64),     # 2
        CatalogStar("Mintaka", _hms(5, 32, 0.4), -0.299, 2.23),      # 3
        CatalogStar("Alnilam", _hms(5, 36, 12.8), -1.202, 1.69),     # 4
        CatalogStar("Alnitak", _hms(5, 40, 45.5), -1.943, 1.77),     # 5
        CatalogStar("Saiph", _hms(5, 47, 45.4), -9.670, 2.06),       # 6
        CatalogStar("Meissa", _hms(5, 35, 8.3), 9.934, 3.39),        # 7
    ),
    lines=((7, 0), (7, 2), (0, 2), (0, 5), (2, 3), (3, 4), (4, 5), (5, 6), (3, 1), (1, 6)),
)

URSA_MAJOR = Constellation(
    key="ursa_major",
    name_hu="Göncölszekér",
    name_latin="Ursa Major",
    stars=(
        CatalogStar("Dubhe", _hms(11, 3, 43.7), 61.751, 1.79),   # 0
        CatalogStar("Merak", _hms(11, 1, 50.5), 56.382, 2.37),   # 1
        CatalogStar("Phecda", _hms(11, 53, 49.8), 53.695, 2.44), # 2
        CatalogStar("Megrez", _hms(12, 15, 25.6), 57.033, 3.31), # 3
        CatalogStar("Alioth", _hms(12, 54, 1.7), 55.960, 1.77),  # 4
        CatalogStar("Mizar", _hms(13, 23, 55.5), 54.925, 2.27),  # 5
        CatalogStar("Alkaid", _hms(13, 47, 32.4), 49.313, 1.86), # 6
    ),
    lines=((0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 6)),
)

CASSIOPEIA = Constellation(
    key="cassiopeia",
    name_hu="Kassziopeia",
    name_latin="Cassiopeia",
    stars=(
        CatalogStar("Caph", _hms(0, 9, 10.7), 59.150, 2.27),     # 0
        CatalogStar("Schedar", _hms(0, 40, 30.4), 56.537, 2.24), # 1
        CatalogStar("Navi", _hms(0, 56, 42.5), 60.717, 2.47),    # 2
        CatalogStar("Ruchbah", _hms(1, 25, 49.0), 60.235, 2.68), # 3
        CatalogStar("Segin", _hms(1, 54, 23.7), 63.670, 3.37),   # 4
    ),
    lines=((0, 1), (1, 2), (2, 3), (3, 4)),
)

SAGITTARIUS = Constellation(
    key="sagittarius",
    name_hu="Nyilas",
    name_latin="Sagittarius",
    stars=(
        CatalogStar("Kaus Australis", _hms(18, 24, 10.3), -34.385, 1.85), # 0
        CatalogStar("Kaus Media", _hms(18, 20, 59.6), -29.828, 2.70),     # 1
        CatalogStar("Kaus Borealis", _hms(18, 27, 58.2), -25.422, 2.81),  # 2
        CatalogStar("Nunki", _hms(18, 55, 15.9), -26.297, 2.05),          # 3
        CatalogStar("Ascella", _hms(19, 2, 36.7), -29.880, 2.60),         # 4
        CatalogStar("Alnasl", _hms(18, 5, 48.5), -30.424, 2.99),          # 5
        CatalogStar("Phi Sgr", _hms(18, 45, 39.4), -26.991, 3.17),        # 6
        CatalogStar("Tau Sgr", _hms(19, 6, 56.4), -27.670, 3.32),         # 7
    ),
    # Teapot: spout (5-1-0), lid (1-2-6), body (1-6-4-0), handle (6-3-7-4)
    lines=((5, 1), (5, 0), (1, 0), (1, 2), (2, 6), (1, 6), (6, 4), (4, 0), (6, 3), (3, 7), (7, 4)),
)

CONSTELLATIONS: Tuple[Constellation, ...] = (ORION, URSA_MAJOR, CASSIOPEIA, SAGITTARIUS)

NONE_KEY = "none"
# Class order of the classifier output. Must match labels.txt in the app.
LABELS: Tuple[str, ...] = tuple(c.key for c in CONSTELLATIONS) + (NONE_KEY,)


def by_key(key: str) -> Constellation:
    for c in CONSTELLATIONS:
        if c.key == key:
            return c
    raise KeyError(key)


def project(constellation: Constellation) -> np.ndarray:
    """Gnomonic projection onto the image plane as seen looking *up* at the sky.

    Returns an (N, 2) array normalised so the longer side spans [0, 1] and the
    shape keeps its aspect ratio. Image convention: x grows right, y grows down,
    north is up and east is left (as the sky appears to an observer).
    """
    ra = np.radians([s.ra_deg for s in constellation.stars])
    dec = np.radians([s.dec_deg for s in constellation.stars])

    # Tangent point = mean direction of all stars.
    vec = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    mean = vec.mean(axis=0)
    mean /= np.linalg.norm(mean)
    ra0 = np.arctan2(mean[1], mean[0])
    dec0 = np.arcsin(mean[2])

    d_ra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(d_ra)
    xi = np.cos(dec) * np.sin(d_ra) / cos_c                   # east positive
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(d_ra)) / cos_c

    pts = np.stack([-xi, -eta], axis=1)                       # east-left, north-up
    pts -= pts.min(axis=0)
    pts /= pts.max()
    return pts


def magnitudes(constellation: Constellation) -> np.ndarray:
    return np.array([s.mag for s in constellation.stars], dtype=np.float64)
