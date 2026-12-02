import numpy as np

from constellation_ml import catalog, synth


def test_random_affine_never_mirrors():
    rng = np.random.default_rng(0)
    assert all(np.linalg.det(synth._random_affine(rng)) > 0 for _ in range(500))


def test_constellation_placed_inside_centre_crop():
    rng = np.random.default_rng(1)
    for key in catalog.LABELS[:-1]:
        for w, h in synth.FRAME_SIZES:
            pts, _ = synth.place_constellation(key, w, h, rng)
            side = min(w, h)
            assert pts[:, 0].min() >= (w - side) / 2 - 1e-6 and pts[:, 0].max() <= (w + side) / 2 + 1e-6
            assert pts[:, 1].min() >= (h - side) / 2 - 1e-6 and pts[:, 1].max() <= (h + side) / 2 + 1e-6


def test_star_list_keeps_most_constellation_stars():
    rng = np.random.default_rng(2)
    for _ in range(50):
        stars, w, h = synth.synth_star_list("orion", rng)
        assert len(stars) >= int(np.ceil(0.7 * len(catalog.ORION.stars)))
        assert all(b > 0 for _, _, b in stars)
