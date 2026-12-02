"""Draw the figures of the README (docs/images/) from the int8 model."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import mnist  # noqa: E402
import reference  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
GREEN, RED = "#1a7f37", "#cf222e"


def predictions(images, labels, predicted):
    """A grid of test digits with the predicted label (red = mistake)."""
    # 30 consecutive test images, plus a few mistakes to be honest about errors
    wrong = np.flatnonzero(predicted[30:] != labels[30:])[:6] + 30
    picks = np.concatenate([np.arange(30), wrong])

    fig, axes = plt.subplots(3, 12, figsize=(12, 3.4))
    for ax, i in zip(axes.flat, picks):
        ok = predicted[i] == labels[i]
        ax.imshow(images[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"{predicted[i]}" if ok else f"{predicted[i]} (true {labels[i]})",
                     color=GREEN if ok else RED, fontsize=11 if ok else 8)
        ax.axis("off")
    fig.suptitle("Digits classified by the int8 accelerator model", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "predictions.png", dpi=120)


def confusion_matrix(labels, predicted):
    matrix = np.zeros((10, 10), int)
    np.add.at(matrix, (labels, predicted), 1)

    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.imshow(np.log1p(matrix), cmap="Blues")
    for t in range(10):
        for p in range(10):
            if matrix[t, p]:
                ax.text(p, t, matrix[t, p], ha="center", va="center", fontsize=8,
                        color="white" if t == p else "black")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(f"Confusion matrix - {np.trace(matrix) / matrix.sum():.2%} on 10,000 test images")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=120)


def hidden_weights(model):
    """What each of the 64 hidden neurons looks for (one column of W1 each)."""
    w1 = model["w1"].astype(float)
    fig, axes = plt.subplots(4, 16, figsize=(12, 3.3))
    for neuron, ax in enumerate(axes.flat):
        ax.imshow(w1[:, neuron].reshape(28, 28), cmap="RdBu_r", vmin=-127, vmax=127)
        ax.axis("off")
    fig.suptitle("The 64 hidden neurons: int8 weights (red = positive, blue = negative)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "hidden_neurons.png", dpi=120)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = reference.load_model(ROOT / "model" / "mnist_int8.npz")
    images, labels = mnist.load("test")
    predicted = reference.predict(model, images)

    predictions(images, labels, predicted)
    confusion_matrix(labels, predicted)
    hidden_weights(model)
    print(f"Figures written to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
