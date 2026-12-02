"""End-to-end check of steps 1+2 on synthetic night-sky *photos* (not star lists):
photo -> detect_stars -> render_star_map -> TFLite model, exactly like the app.

    python evaluate_e2e.py --per-class 60
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from constellation_ml import catalog
from constellation_ml.detect import detect_stars
from constellation_ml.render import render_star_map
from constellation_ml.synth import synth_photo
from train import print_report

ASSETS = Path(__file__).resolve().parent.parent / "app" / "src" / "main" / "assets"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ASSETS / "constellation_classifier.tflite")
    p.add_argument("--per-class", type=int, default=60)
    p.add_argument("--seed", type=int, default=99)
    a = p.parse_args()

    interp = tf.lite.Interpreter(model_path=str(a.model))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    rng = np.random.default_rng(a.seed)
    y_true, y_pred = [], []
    for label, key in enumerate(catalog.LABELS):
        for _ in range(a.per_class):
            img, _ = synth_photo(key, rng, *((640, 480) if rng.uniform() < 0.5 else (480, 640)))
            star_map = render_star_map(detect_stars(img), img.shape[1], img.shape[0])
            interp.set_tensor(inp["index"], star_map[None, ..., None].astype(inp["dtype"]))
            interp.invoke()
            y_true.append(label)
            y_pred.append(int(interp.get_tensor(out["index"])[0].argmax()))
    print_report("end-to-end (synthetic photos -> detector -> TFLite)", np.array(y_true), np.array(y_pred))


if __name__ == "__main__":
    main()
