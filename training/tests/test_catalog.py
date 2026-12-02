import numpy as np

from constellation_ml import catalog


def test_labels_cover_all_constellations_plus_none():
    assert catalog.LABELS == ("orion", "ursa_major", "cassiopeia", "sagittarius", "none")


def test_lines_reference_existing_stars():
    for c in catalog.CONSTELLATIONS:
        for a, b in c.lines:
            assert 0 <= a < len(c.stars) and 0 <= b < len(c.stars) and a != b


def test_projection_is_normalised():
    for c in catalog.CONSTELLATIONS:
        pts = catalog.project(c)
        assert pts.shape == (len(c.stars), 2)
        assert np.isclose(pts.min(), 0.0) and np.isclose(pts.max(), 1.0)


def test_orion_orientation_matches_the_sky():
    # Seen from the ground: Betelgeuse upper-left, Rigel lower-right (east is left, north up).
    pts = catalog.project(catalog.ORION)
    betelgeuse, rigel = pts[0], pts[1]
    assert betelgeuse[0] < rigel[0]
    assert betelgeuse[1] < rigel[1]


def test_cassiopeia_wraps_ra_correctly():
    # Cassiopeia straddles RA 0h; the W must be ~2-3x wider than tall, not stretched.
    pts = catalog.project(catalog.CASSIOPEIA)
    span = pts.max(axis=0) - pts.min(axis=0)
    assert 1.5 < span[0] / span[1] < 4.0
