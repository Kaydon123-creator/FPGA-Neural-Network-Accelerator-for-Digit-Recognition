"""FPGA vs ARM CPU on the 10,000 MNIST test images, run on the PYNQ-Z2.

    sudo python3 pynq/benchmark.py

Checks that the FPGA scores are bit-for-bit identical to the NumPy
reference, then measures the inference time of both.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import mnist  # noqa: E402
import reference  # noqa: E402
from digit_accel import DigitAccelerator  # noqa: E402

SINGLE_IMAGE_RUNS = 1000


def ms_per_image(function, images):
    """Classify the images one at a time, like a real-time application."""
    start = time.perf_counter()
    for image in images:
        function(image[np.newaxis])
    return 1000 * (time.perf_counter() - start) / len(images)


def main():
    model = reference.load_model(ROOT / "model" / "mnist_int8.npz")
    images, labels = mnist.load("test")
    accel = DigitAccelerator()

    # 1. Correctness on the full test set
    fpga_scores = accel.scores(images)
    numpy_scores = reference.infer(model, images)
    bit_exact = np.all(fpga_scores == numpy_scores, axis=1).sum()
    accuracy = np.mean(fpga_scores.argmax(axis=1) == labels)

    # 2. Latency, one image at a time
    sample = images[:SINGLE_IMAGE_RUNS]
    fpga_ms = ms_per_image(accel.scores, sample)
    cpu_ms = ms_per_image(lambda image: reference.infer(model, image), sample)

    print(f"Bit-exact vs NumPy : {bit_exact} / {len(images)} images")
    print(f"Accuracy           : {accuracy:.2%}")
    print(f"ARM CPU (NumPy)    : {cpu_ms:.3f} ms per image")
    print(f"FPGA accelerator   : {fpga_ms:.3f} ms per image")
    print(f"Speedup            : {cpu_ms / fpga_ms:.1f}x")


if __name__ == "__main__":
    main()
