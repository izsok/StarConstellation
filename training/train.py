"""Train the lightweight CNN on synthetic (+ optional real) star maps.

    python train.py --epochs 15
Writes models/constellation_cnn.keras and prints a confusion matrix on the test set.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from constellation_ml import catalog
from constellation_ml.dataset import load
from constellation_ml.model import build_model

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def print_report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(catalog.LABELS)
    m = confusion(y_true, y_pred, n)
    acc = float((y_true == y_pred).mean())
    print(f"\n== {name}: accuracy {acc:.3f} (n={len(y_true)}) ==")
    print("rows = true, cols = predicted:", list(catalog.LABELS))
    for i, k in enumerate(catalog.LABELS):
        recall = m[i, i] / max(1, m[i].sum())
        precision = m[i, i] / max(1, m[:, i].sum())
        print(f"{k:>12} {m[i]}  P={precision:.2f} R={recall:.2f}")
    return acc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    tf.keras.utils.set_random_seed(a.seed)

    x_tr, y_tr = load(DATA / "synthetic_train.npz")
    x_va, y_va = load(DATA / "synthetic_val.npz")
    x_te, y_te = load(DATA / "synthetic_test.npz")

    real = DATA / "real.npz"
    if real.exists():  # real photos: 70% into training, rest held out as a real-only test set
        x_r, y_r = load(real)
        idx = np.random.default_rng(a.seed).permutation(len(x_r))
        cut = int(0.7 * len(idx))
        x_tr, y_tr = np.concatenate([x_tr, x_r[idx[:cut]]]), np.concatenate([y_tr, y_r[idx[:cut]]])
        x_real_test, y_real_test = x_r[idx[cut:]], y_r[idx[cut:]]
        print(f"Using {cut} real images for training, {len(idx) - cut} for testing")
    else:
        x_real_test = y_real_test = None

    model = build_model(len(catalog.LABELS))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(
        x_tr[..., None], y_tr,
        validation_data=(x_va[..., None], y_va),
        epochs=a.epochs, batch_size=a.batch, shuffle=True,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
        ],
    )

    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / "constellation_cnn.keras")
    pred = model.predict(x_te[..., None].astype(np.float32), verbose=0).argmax(1)
    print_report("synthetic test", y_te, pred)
    if x_real_test is not None and len(x_real_test):
        pred = model.predict(x_real_test[..., None].astype(np.float32), verbose=0).argmax(1)
        print_report("real test", y_real_test, pred)


if __name__ == "__main__":
    main()
