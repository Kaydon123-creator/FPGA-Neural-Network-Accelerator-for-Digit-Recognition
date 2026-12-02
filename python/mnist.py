"""Download and load the MNIST dataset as NumPy arrays.

Images are returned as uint8 arrays of shape (N, 784): one row per image,
pixels in row-major order, exactly as they are streamed to the FPGA.
"""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(filename):
    path = DATA_DIR / filename
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(MIRROR + filename, path)
    return path


def _read_idx(path, header_bytes):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=header_bytes)


def load(split):
    """Return (images, labels) for split = "train" or "test"."""
    images = _read_idx(_download(FILES[f"{split}_images"]), header_bytes=16)
    labels = _read_idx(_download(FILES[f"{split}_labels"]), header_bytes=8)
    return images.reshape(-1, 28 * 28), labels


if __name__ == "__main__":
    for split in ("train", "test"):
        images, labels = load(split)
        print(f"{split}: {images.shape[0]} images of {images.shape[1]} pixels")
