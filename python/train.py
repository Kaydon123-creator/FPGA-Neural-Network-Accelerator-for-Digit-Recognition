"""Train a small fully-connected network on MNIST using only NumPy.

    784 pixels  ->  64 hidden neurons (ReLU)  ->  10 digit scores

The float weights are saved to build/model_float.npz and quantized to
8 bits afterwards by quantize.py.
"""

from pathlib import Path

import numpy as np

import mnist

INPUTS, HIDDEN, OUTPUTS = 784, 64, 10
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
BUILD_DIR = Path(__file__).resolve().parent.parent / "build"


def forward(params, x):
    """Return (hidden activations, output scores) for a batch of images in [0, 1]."""
    hidden = np.maximum(0, x @ params["w1"] + params["b1"])
    scores = hidden @ params["w2"] + params["b2"]
    return hidden, scores


def gradients(params, x, labels):
    """Backpropagation of the softmax cross-entropy loss."""
    hidden, scores = forward(params, x)

    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    d_scores = probs
    d_scores[np.arange(len(labels)), labels] -= 1
    d_scores /= len(labels)

    d_hidden = (d_scores @ params["w2"].T) * (hidden > 0)
    return {
        "w2": hidden.T @ d_scores,
        "b2": d_scores.sum(axis=0),
        "w1": x.T @ d_hidden,
        "b1": d_hidden.sum(axis=0),
    }


def accuracy(params, x, labels):
    return np.mean(forward(params, x)[1].argmax(axis=1) == labels)


def train():
    rng = np.random.default_rng(0)
    train_images, train_labels = mnist.load("train")
    test_images, test_labels = mnist.load("test")
    x_train = train_images.astype(np.float32) / 255
    x_test = test_images.astype(np.float32) / 255

    # He initialisation
    params = {
        "w1": rng.normal(0, np.sqrt(2 / INPUTS), (INPUTS, HIDDEN)).astype(np.float32),
        "b1": np.zeros(HIDDEN, np.float32),
        "w2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, OUTPUTS)).astype(np.float32),
        "b2": np.zeros(OUTPUTS, np.float32),
    }

    # Adam optimizer state
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            grads = gradients(params, x_train[batch], train_labels[batch])
            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                m_hat = m[k] / (1 - beta1 ** step)
                v_hat = v[k] / (1 - beta2 ** step)
                params[k] -= LEARNING_RATE * m_hat / (np.sqrt(v_hat) + eps)

        print(f"epoch {epoch:2d}  test accuracy {accuracy(params, x_test, test_labels):.2%}")

    BUILD_DIR.mkdir(exist_ok=True)
    np.savez(BUILD_DIR / "model_float.npz", **params)
    print(f"Saved float model to {BUILD_DIR / 'model_float.npz'}")


if __name__ == "__main__":
    train()
