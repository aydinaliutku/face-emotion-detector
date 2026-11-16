"""Run the published FER-2013 Keras checkpoint with OpenCV DNN."""

from pathlib import Path

import cv2
import h5py
import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

FACE_SIZE = (48, 48)
EXPRESSION_LABELS = ("Angry", "Disgusted", "Fearful", "Happy", "Neutral", "Sad", "Surprised")


def read_weights(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    expected = [
        (3, 3, 1, 32), (3, 3, 32, 64), (3, 3, 64, 128), (3, 3, 128, 128),
        (2048, 1024), (1024, 7),
    ]
    weights = []
    with h5py.File(path, "r") as checkpoint:
        for name in checkpoint.attrs.get("layer_names", ()):
            layer = checkpoint[name]
            tensors = layer.attrs.get("weight_names", ())
            if len(tensors) == 2:
                kernel, bias = (np.asarray(layer[tensor], dtype=np.float32) for tensor in tensors)
                weights.append((kernel, bias))
    if [kernel.shape for kernel, _ in weights] != expected or any(
        bias.shape != (kernel.shape[-1],) for kernel, bias in weights
    ):
        raise ValueError(f"{path} does not match the supported FER-2013 CNN checkpoint")
    return weights


def load_expression_model(path: Path):
    weights = read_weights(path)
    nodes, parameters = [], []
    current = "faces"

    def weighted_node(op: str, name: str, kernel: np.ndarray, bias: np.ndarray, **options) -> str:
        weight, offset = f"{name}_weight", f"{name}_bias"
        parameters.extend([numpy_helper.from_array(kernel, weight), numpy_helper.from_array(bias, offset)])
        nodes.append(helper.make_node(op, [current, weight, offset], [name], **options))
        return name

    for index, (kernel, bias) in enumerate(weights[:4], start=1):
        # Keras stores convolution filters as HWIO. ONNX expects OIHW.
        current = weighted_node("Conv", f"conv{index}", kernel.transpose(3, 2, 0, 1), bias, kernel_shape=[3, 3])
        activation = f"relu{index}"
        nodes.append(helper.make_node("Relu", [current], [activation]))
        current = activation
        if index > 1:
            pool = f"pool{index}"
            nodes.append(helper.make_node("MaxPool", [current], [pool], kernel_shape=[2, 2], strides=[2, 2]))
            current = pool

    nodes.append(helper.make_node("Flatten", [current], ["features"], axis=1))
    # Reorder the dense input weights to match the channel-first feature flattening.
    first_dense, first_bias = weights[4]
    first_dense = first_dense.reshape(4, 4, 128, 1024).transpose(2, 0, 1, 3).reshape(2048, 1024)
    current = "features"
    current = weighted_node("Gemm", "dense", first_dense.T, first_bias, transB=1)
    nodes.append(helper.make_node("Relu", [current], ["activated"]))
    current = "activated"
    last_dense, last_bias = weights[5]
    current = weighted_node("Gemm", "logits", last_dense.T, last_bias, transB=1)
    nodes.append(helper.make_node("Softmax", [current], ["probabilities"], axis=1))

    graph = helper.make_graph(
        nodes,
        "FER2013",
        [helper.make_tensor_value_info("faces", TensorProto.FLOAT, ["batch", 1, *FACE_SIZE])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch", len(EXPRESSION_LABELS)])],
        parameters,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    checker.check_model(model)
    return cv2.dnn.readNetFromONNX(np.frombuffer(model.SerializeToString(), dtype=np.uint8))
