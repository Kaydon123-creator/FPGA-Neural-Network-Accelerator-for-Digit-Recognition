"""Write the test vectors read by the C++ (HLS) and VHDL testbenches.

build/vectors/
    test_images.bin    10,000 x 784 uint8    MNIST test images
    test_labels.bin    10,000       uint8    true digits
    test_scores.bin    10,000 x 10  int32    expected scores (reference.py)
    mac_inputs.txt     "pixel weight first last", one line per clock cycle
    mac_expected.txt   expected dot product, one line per hidden neuron
"""

from pathlib import Path

import numpy as np

import mnist
import reference

ROOT = Path(__file__).resolve().parent.parent
VECTOR_DIR = ROOT / "build" / "vectors"
VHDL_IMAGES = 4  # 4 images x 64 neurons = 256 dot products of 784 terms


def write_mac_vectors(model, images):
    """Hidden-layer dot products (pixels . W1[:, neuron]) for the VHDL MAC."""
    w1 = model["w1"].astype(np.int64)
    last = images.shape[1] - 1
    with open(VECTOR_DIR / "mac_inputs.txt", "w") as inputs, \
         open(VECTOR_DIR / "mac_expected.txt", "w") as expected:
        for image in images:
            for neuron in range(w1.shape[1]):
                weights = w1[:, neuron]
                for i, (pixel, weight) in enumerate(zip(image, weights)):
                    inputs.write(f"{pixel} {weight} {int(i == 0)} {int(i == last)}\n")
                expected.write(f"{image.astype(np.int64) @ weights}\n")


def main():
    model = reference.load_model(ROOT / "build" / "model_int8.npz")
    images, labels = mnist.load("test")
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    images.tofile(VECTOR_DIR / "test_images.bin")
    labels.tofile(VECTOR_DIR / "test_labels.bin")
    reference.infer(model, images).astype("<i4").tofile(VECTOR_DIR / "test_scores.bin")
    write_mac_vectors(model, images[:VHDL_IMAGES])

    print(f"Wrote test vectors for {len(images)} images to {VECTOR_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
