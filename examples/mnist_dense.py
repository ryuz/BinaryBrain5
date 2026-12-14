"""CPU MNIST classification with BinaryBrain5 Sequential and Adam."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from binarybrain5 import (
    FrameBuffer,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
    MnistDataset,
    Sequential,
)


MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def ensure_mnist(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, filename in MNIST_FILES.items():
        path = root / filename
        if not path.exists():
            print(f"download: {path}")
            urllib.request.urlretrieve(f"{MNIST_URL}/{filename}", path)
        paths[key] = path
    return paths


def make_model() -> Sequential:
    model = Sequential()
    model.add_dense(784, 128, 1)
    model.add_relu()
    model.add_dense(128, 10, 2)
    return model


def one_hot(labels: list[int], classes: int = 10) -> FrameBuffer:
    target = np.zeros((len(labels), classes), dtype=np.float32)
    target[np.arange(len(labels)), labels] = 1.0
    return FrameBuffer.from_numpy(target, host_only=True)


def run_epoch(
    model: Sequential,
    dataset: MnistDataset,
    indices: np.ndarray,
    batch_size: int,
    training: bool,
) -> tuple[float, float]:
    loss = LossSoftmaxCrossEntropy()
    metrics = MetricsCategoricalAccuracy()
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size].tolist()
        inputs, labels = dataset.batch(batch_indices)
        targets = one_hot([int(label) for label in labels])
        if training:
            model.zero_grad()
        output = model.forward(inputs)
        gradient = loss.calculate(output, targets)
        if training:
            model.backward(gradient)
            model.step_adam(0.001)
        metrics.calculate(output, targets)
    return loss.get(), metrics.get()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=Path("./data/MNIST/raw"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--test-limit", type=int, default=256)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.train_limit, args.test_limit) < 1:
        parser.error("epochs, batch-size, and limits must be positive")

    paths = ensure_mnist(args.data_path)
    train = MnistDataset(str(paths["train_images"]), str(paths["train_labels"]))
    test = MnistDataset(str(paths["test_images"]), str(paths["test_labels"]))
    model = make_model()
    train_indices = np.arange(min(args.train_limit, train.len))
    test_indices = np.arange(min(args.test_limit, test.len))

    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(
            model, train, train_indices, args.batch_size, training=True
        )
        test_loss, test_accuracy = run_epoch(
            model, test, test_indices, args.batch_size, training=False
        )
        print(
            f"epoch {epoch + 1}: "
            f"train loss={train_loss:.5f} accuracy={train_accuracy:.4f}; "
            f"test loss={test_loss:.5f} accuracy={test_accuracy:.4f}"
        )


if __name__ == "__main__":
    main()
