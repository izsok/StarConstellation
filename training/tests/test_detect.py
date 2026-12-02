import numpy as np

from constellation_ml import catalog, synth
from constellation_ml.detect import detect_stars


def _recall(true_pts, stars, tol=2.5):
    if len(true_pts) == 0:
        return 1.0
    det = np.array([(x, y) for x, y, _ in stars])
    d = np.linalg.norm(true_pts[:, None, :] - det[None, :, :], axis=2).min(axis=1)
    return float((d <= tol).mean())


def test_detector_finds_constellation_stars_on_synthetic_photos():
    rng = np.random.default_rng(3)
    recalls = []
    for key in catalog.LABELS[:-1]:
        for _ in range(3):
            img, true_pts = synth.synth_photo(key, rng)
            recalls.append(_recall(true_pts, detect_stars(img)))
    assert np.mean(recalls) >= 0.9, recalls


def test_hot_pixels_and_gradient_are_not_stars():
    rng = np.random.default_rng(4)
    img = np.clip(20 + 30 * np.linspace(0, 1, 480)[:, None] ** 2 + rng.normal(0, 4, (480, 640)), 0, 255)
    img = img.astype(np.uint8)
    img.reshape(-1)[rng.integers(0, img.size, 40)] = 255
    assert detect_stars(img) == []


def test_results_sorted_by_brightness_and_capped():
    rng = np.random.default_rng(5)
    img, _ = synth.synth_photo("none", rng)
    stars = detect_stars(img, max_stars=10)
    assert len(stars) <= 10
    assert all(a[2] >= b[2] for a, b in zip(stars, stars[1:]))


def test_higher_manual_threshold_finds_fewer_stars():
    rng = np.random.default_rng(6)
    img, _ = synth.synth_photo("orion", rng)
    assert len(detect_stars(img, threshold=150)) <= len(detect_stars(img, threshold=20))


def _dark_sky(rng, h=480, w=640):
    return np.clip(15 + rng.normal(0, 3, (h, w)), 0, 255).astype(np.uint8)


def test_drawn_rings_and_lines_are_not_stars():
    """Overlay graphics (the app's own saved snapshots) must not be detected as stars."""
    import cv2
    rng = np.random.default_rng(7)
    img = _dark_sky(rng)
    for i in range(6):
        cv2.circle(img, (80 + 90 * i, 120), 18, 230, 3, cv2.LINE_AA)              # rings
    cv2.line(img, (60, 250), (580, 330), 220, 3, cv2.LINE_AA)                       # lines
    cv2.line(img, (300, 200), (330, 460), 220, 3, cv2.LINE_AA)
    assert detect_stars(img) == []


def test_drawn_labels_leave_only_the_dots_of_the_letter_i():
    """Text at the size the app draws it (title ~58 px, star names ~28 px cap height) is rejected.
    Only the four dots of the letter 'i' survive: they are genuinely star-shaped, and handling
    them is the job of the matcher's chance check, not the detector."""
    import cv2
    rng = np.random.default_rng(9)
    img = _dark_sky(rng)
    cv2.putText(img, "Kassziopeia 94%", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 230, 5, cv2.LINE_AA)
    cv2.putText(img, "Betelgeuse Rigel", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 230, 2, cv2.LINE_AA)
    cv2.putText(img, "Schedar Caph Navi", (40, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 230, 2, cv2.LINE_AA)
    assert len(detect_stars(img)) <= 4


def test_real_stars_survive_next_to_graphics():
    import cv2
    rng = np.random.default_rng(8)
    img = _dark_sky(rng).astype(np.float32)
    yy, xx = np.mgrid[0:480, 0:640]
    truth = [(100.0, 400.0), (500.0, 80.0), (320.0, 240.0)]
    for x, y in truth:
        img += 200 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.circle(img, (450, 350), 20, 230, 3, cv2.LINE_AA)
    found = detect_stars(img)
    assert len(found) == 3
    for x, y in truth:
        assert min(np.hypot(sx - x, sy - y) for sx, sy, _ in found) < 1.0
