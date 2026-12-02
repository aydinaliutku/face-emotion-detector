"""Check the OpenCV DNN conversion against the same weights in a Keras reference graph."""

import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from detector import MODEL_DIR
from expression_model import FACE_SIZE, load_expression_model, read_weights

ATOL = 1e-5
RTOL = 1e-4


def build_reference(weights):
    layers = [keras.Input(shape=(*FACE_SIZE, 1))]
    for index, filters in enumerate((32, 64, 128, 128)):
        layers.append(keras.layers.Conv2D(filters, 3, activation="relu"))
        if index > 0:
            layers.append(keras.layers.MaxPooling2D(2))
    layers.extend([
        keras.layers.Flatten(),
        keras.layers.Dense(1024, activation="relu"),
        keras.layers.Dense(7, activation="softmax"),
    ])
    model = keras.Sequential(layers)
    model.set_weights([tensor for layer in weights for tensor in layer])
    return model


def main():
    root = Path(__file__).resolve().parent
    path = MODEL_DIR / "emotion_detection_model.h5"
    image = cv2.imread(str(root / "examples" / "astronaut.jpg"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError("Could not read the astronaut example")
    # Two fixed photographic crops (a face and a background patch), plus a
    # constant crop and seeded noise to exercise channel and flatten ordering.
    rng = np.random.default_rng(42)
    crops = np.stack([
        cv2.resize(image[58:125, 169:237], FACE_SIZE),
        cv2.resize(image[230:310, 230:310], FACE_SIZE),
        np.full(FACE_SIZE, 128, dtype=np.uint8),
        rng.integers(0, 256, FACE_SIZE, dtype=np.uint8),
    ]).astype(np.float32) / 255.0
    reference = np.asarray(build_reference(read_weights(path))(crops[..., None], training=False))
    net = load_expression_model(path)
    net.setInput(crops[:, None, :, :])
    actual = net.forward()
    np.testing.assert_allclose(actual, reference, atol=ATOL, rtol=RTOL)
    np.testing.assert_array_equal(actual.argmax(axis=1), reference.argmax(axis=1))
    print(json.dumps({
        "opencv": cv2.__version__, "tensorflow": tf.__version__,
        "crops": len(crops), "atol": ATOL, "rtol": RTOL,
        "max_absolute_score_difference": float(np.max(np.abs(actual - reference))),
        "matching_top_labels": int(len(crops)),
    }, indent=2))


if __name__ == "__main__":
    main()
