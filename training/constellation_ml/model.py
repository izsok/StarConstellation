"""Step 2 – the lightweight CNN classifier (see README: "A választott MI-modell").

Design notes:
  * The input is sparse (a few white dots on black). A 2x2 max-pool up front halves the
    resolution without losing any dot and makes the network ~4x cheaper.
  * Five conv stages bring the receptive field to the size of a whole constellation
    (~150 px of the 224 px map) – a shape classifier must see all stars at once.
  * BatchNorm momentum 0.9 (instead of 0.99): with sparse inputs the moving statistics
    otherwise lag far behind and validation accuracy stays at chance level.
"""
from __future__ import annotations

import tensorflow as tf

from .render import SIZE


def build_model(num_classes: int, input_size: int = SIZE) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_size, input_size, 1), dtype=tf.float32, name="star_map")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = tf.keras.layers.MaxPooling2D(2)(x)                       # 224 -> 112
    for filters in (16, 32, 64, 96, 128):                        # 112 -> 56 -> 28 -> 14 -> 7 -> 3
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization(momentum=0.9)(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name="constellation_cnn")
