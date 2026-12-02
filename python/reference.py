"""Bit-exact integer model of the FPGA accelerator: the "golden" reference.

Every line below has a one-to-one equivalent in hls/accel.cpp:

    hidden = clamp((pixels @ W1 + B1) >> SHIFT, 0, 255)    # uint8, ReLU included
    scores = hidden @ W2 + B2                               # int32, one per digit

Only integer arithmetic is used, so the hardware must match it bit for bit.
"""

import numpy as np


def load_model(path):
    return dict(np.load(path))


def requantize(acc, shift):
    """ReLU, then scale the 32-bit sum back to an 8-bit activation."""
    return np.minimum(np.maximum(acc, 0) >> shift, 255)


def infer(model, images):
    """(N, 784) uint8 images -> (N, 10) int32 scores."""
    x = images.astype(np.int64)
    acc = x @ model["w1"].astype(np.int64) + model["b1"]
    hidden = requantize(acc, int(model["shift"]))
    scores = hidden @ model["w2"].astype(np.int64) + model["b2"]
    return scores.astype(np.int32)


def predict(model, images):
    """(N, 784) uint8 images -> (N,) predicted digits."""
    return infer(model, images).argmax(axis=1)
