import hashlib
import json
from pathlib import Path

import numpy as np

from constellation_ml.render import MAX_STARS, SIZE, render_star_map

GOLDEN = Path(__file__).resolve().parents[2] / "app" / "src" / "test" / "resources" / "starmap_golden.json"


def test_empty_input_gives_black_image():
    img = render_star_map([], 640, 480)
    assert img.shape == (SIZE, SIZE) and img.max() == 0


def test_single_star_is_a_disk_of_radius_four():
    img = render_star_map([(112.0, 112.0, 5.0)], SIZE, SIZE)
    # brightest star -> r = 1 + 3 = 4, centred on an integer pixel: 49 lattice points
    assert int((img == 255).sum()) == 49
    assert img[112, 112] == 255 and img[112, 116] == 255 and img[112, 117] == 0


def test_stars_outside_centre_crop_are_ignored():
    # 640x480 -> crop x in [80, 560)
    img = render_star_map([(10.0, 240.0, 1.0), (600.0, 240.0, 1.0)], 640, 480)
    assert img.max() == 0


def test_only_brightest_stars_are_kept():
    stars = [(float(10 + 7 * i), 100.0, float(i + 1)) for i in range(MAX_STARS + 5)]
    img = render_star_map(stars, SIZE, SIZE)
    assert img[100, 10] == 0           # dimmest dropped
    assert img[100, 10 + 7 * 29] == 255


def golden_cases():
    rng = np.random.default_rng(1234)
    cases = []
    for w, h, n in ((640, 480, 12), (480, 640, 40), (300, 300, 1), (1280, 720, 30)):
        stars = [(float(rng.uniform(-20, w + 20)), float(rng.uniform(-20, h + 20)), float(rng.uniform(0.01, 500)))
                 for _ in range(n)]
        cases.append({"width": w, "height": h, "stars": stars})
    return cases


def test_write_golden_fixture_for_kotlin():
    """Kotlin's StarMapRendererTest must reproduce these exact bytes."""
    out = []
    for case in golden_cases():
        img = render_star_map([tuple(s) for s in case["stars"]], case["width"], case["height"])
        out.append({**case, "stars": [list(s) for s in case["stars"]],
                    "litPixels": int((img == 255).sum()),
                    "sha256": hashlib.sha256(img.tobytes()).hexdigest()})
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps({"size": SIZE, "cases": out}, indent=1))
    assert all(c["litPixels"] > 0 for c in out)
