"""Convert the trained Keras model to an int8 TFLite model and write all app assets.

    python export_tflite.py --out ../app/src/main/assets/
Writes: constellation_classifier.tflite, labels.txt, constellations.json
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from constellation_ml import catalog
from constellation_ml.dataset import load

ROOT = Path(__file__).parent


def representative_data():
    x, _ = load(ROOT / "data" / "synthetic_val.npz")
    for img in x[np.random.default_rng(0).permutation(len(x))[:300]]:
        yield [img[None, ..., None].astype(np.float32)]


def convert(model: tf.keras.Model, int8: bool) -> bytes:
    # from_keras_model() crashes on Keras 3 BatchNorm variables in TF 2.16 ("missing attribute
    # 'value'"); converting from an exported SavedModel avoids it.
    saved = tempfile.mkdtemp(prefix="constellation_savedmodel_")
    model.export(saved)
    converter = tf.lite.TFLiteConverter.from_saved_model(saved)
    if int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_data
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
    return converter.convert()


def evaluate_tflite(blob: bytes) -> float:
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    x, y = load(ROOT / "data" / "synthetic_test.npz")
    correct = 0
    for img, label in zip(x, y):
        interp.set_tensor(inp["index"], img[None, ..., None].astype(inp["dtype"]))
        interp.invoke()
        correct += int(interp.get_tensor(out["index"])[0].argmax() == label)
    return correct / len(y)


def templates_json() -> dict:
    out = []
    for c in catalog.CONSTELLATIONS:
        pts = catalog.project(c)
        out.append({
            "key": c.key,
            "nameHu": c.name_hu,
            "nameLatin": c.name_latin,
            "stars": [{"name": s.name, "x": round(float(x), 5), "y": round(float(y), 5), "mag": s.mag}
                      for s, (x, y) in zip(c.stars, pts)],
            "lines": [list(l) for l in c.lines],
        })
    return {"version": 1, "constellations": out}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "models" / "constellation_cnn.keras")
    p.add_argument("--out", type=Path, default=ROOT.parent / "app" / "src" / "main" / "assets")
    p.add_argument("--int8", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    blob = convert(tf.keras.models.load_model(a.model), a.int8)
    (a.out / "constellation_classifier.tflite").write_bytes(blob)
    (a.out / "labels.txt").write_text("\n".join(catalog.LABELS) + "\n")
    (a.out / "constellations.json").write_text(json.dumps(templates_json(), ensure_ascii=False, indent=2))
    print(f"TFLite model: {len(blob) / 1024:.1f} KiB, test accuracy after conversion: {evaluate_tflite(blob):.3f}")
    print(f"Assets written to {a.out}")


if __name__ == "__main__":
    main()
