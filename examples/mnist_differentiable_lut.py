"""MNIST training example equivalent to BinaryBrain4's MnistDifferentiableLutSimple.

The preferred data source is torchvision. If torchvision is unavailable, the
same IDX files are downloaded into ``--data-path/MNIST/raw`` and parsed with
the Python standard library. It runs on CPU for smoke tests and uses CUDA when
the extension is built with ``--features cuda`` on a CUDA-capable machine.
"""

from __future__ import annotations

import argparse
import gzip
import struct
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np

from binarybrain5 import (
    BinaryToReal,
    DifferentiableLut,
    FrameBuffer,
    AverageLut,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
    OptimizerAdam,
    RealToBinary,
)


MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_mnist(root: Path) -> Path:
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for filename in MNIST_FILES.values():
        destination = raw / filename
        if not destination.exists():
            print(f"download: {destination}")
            urllib.request.urlretrieve(f"{MNIST_URL}/{filename}", destination)
    return raw


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, = struct.unpack(">I", stream.read(4))
        if magic == 0x00000803:
            count, rows, columns = struct.unpack(">III", stream.read(12))
            return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, rows, columns)
        if magic == 0x00000801:
            count, = struct.unpack(">I", stream.read(4))
            return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count)
    raise ValueError(f"unsupported MNIST IDX header in {path}")


def _fallback_mnist(data_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = _download_mnist(data_path)
    train_images = _read_idx(raw / MNIST_FILES["train_images"]).astype(np.float32) / 255.0
    train_labels = _read_idx(raw / MNIST_FILES["train_labels"])
    test_images = _read_idx(raw / MNIST_FILES["test_images"]).astype(np.float32) / 255.0
    test_labels = _read_idx(raw / MNIST_FILES["test_labels"])
    return train_images, train_labels, test_images, test_labels


def load_mnist(data_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real MNIST data, preferring torchvision and using a local IDX cache."""
    try:
        import torch
        import torchvision
        from torchvision import transforms

        transform = transforms.ToTensor()
        train = torchvision.datasets.MNIST(data_path, train=True, transform=transform, download=True)
        test = torchvision.datasets.MNIST(data_path, train=False, transform=transform, download=True)
        train_images = train.data.numpy().astype(np.float32) / 255.0
        test_images = test.data.numpy().astype(np.float32) / 255.0
        return train_images, train.targets.numpy(), test_images, test.targets.numpy()
    except (ImportError, RuntimeError, OSError) as error:
        print(f"torchvision unavailable ({error}); using the IDX download/cache fallback")
        return _fallback_mnist(data_path)


def batches(
    images: np.ndarray,
    labels: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    frame_modulation: int,
    limit: int | None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    indices = np.arange(len(images))
    if shuffle:
        np.random.shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        batch_images = images[selected].reshape(len(selected), -1)
        batch_labels = labels[selected]
        yield batch_images, batch_labels, targets[selected]


def prefetched_batches(
    images: np.ndarray,
    labels: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    frame_modulation: int,
    limit: int | None,
) -> Iterator[tuple[FrameBuffer, FrameBuffer]]:
    source = iter(
        batches(
            images,
            labels,
            targets,
            batch_size,
            shuffle,
            frame_modulation,
            limit,
        )
    )

    def prepare(
        existing: tuple[FrameBuffer, FrameBuffer] | None,
        batch_images: np.ndarray,
        batch_targets: np.ndarray,
    ) -> tuple[FrameBuffer, FrameBuffer]:
        if (
            existing is not None
            and existing[0].frame_size == len(batch_images)
            and existing[1].frame_size == len(batch_targets)
        ):
            inputs, target_buffer = existing
            inputs.copy_from_numpy(batch_images)
            target_buffer.copy_from_numpy(batch_targets)
        else:
            inputs = FrameBuffer.from_numpy(batch_images, host_only=False)
            target_buffer = FrameBuffer.from_numpy(batch_targets, host_only=False)
        inputs.prefetch_device()
        target_buffer.prefetch_device()
        return inputs, target_buffer

    try:
        first_images, _, first_targets = next(source)
    except StopIteration:
        return
    current = prepare(None, first_images, first_targets)
    try:
        next_images, _, next_targets = next(source)
    except StopIteration:
        yield current
        return
    pending = prepare(None, next_images, next_targets)
    yield current

    for batch_images, _, batch_targets in source:
        current = prepare(current, batch_images, batch_targets)
        yield pending
        current, pending = pending, current
    yield pending


class MnistLutNetwork:
    """The six LUT stages used by BinaryBrain4's MnistDifferentiableLutSimple."""

    def __init__(self, frame_modulation_size: int) -> None:
        self.real_to_binary = RealToBinary(
            threshold=0.0, frame_modulation_size=frame_modulation_size
        )
        self.luts = [
            DifferentiableLut(64 * 4 * 2, lut_input_size=4, connection="random"),
            DifferentiableLut(64 * 4, lut_input_size=4, connection="serial"),
            DifferentiableLut(64, lut_input_size=4, connection="serial"),
            DifferentiableLut(10 * 4 * 4, lut_input_size=4, connection="random"),
            DifferentiableLut(10 * 4, lut_input_size=4, connection="serial"),
        ]
        self.average_lut = AverageLut(10)
        self.binary_to_real = BinaryToReal(
            negative=-1.0,
            positive=1.0,
            frame_integration_size=frame_modulation_size,
        )
        self.states: list[FrameBuffer] = []

    def forward(self, inputs: FrameBuffer) -> FrameBuffer:
        self.states = [inputs, self.real_to_binary(inputs)]
        value = self.states[-1]
        for lut in self.luts:
            value = lut(value)
            self.states.append(value)
        value = self.average_lut(value)
        self.states.append(value)
        value = self.binary_to_real(value)
        self.states.append(value)
        return value

    def backward(self, gradient: FrameBuffer) -> None:
        gradient = self.binary_to_real.backward(self.states[-2], gradient)
        gradient = self.average_lut.backward(self.states[-3], gradient)
        for index in range(len(self.luts) - 1, -1, -1):
            self.luts[index].zero_grad()
            gradient = self.luts[index].backward(self.states[index + 1], gradient)
        self.real_to_binary.backward(self.states[0], gradient)


def train(args: argparse.Namespace) -> None:
    probe = FrameBuffer.from_numpy(np.zeros((1, 784), dtype=np.float32), host_only=False)
    print(f"BinaryBrain5 device_available={probe.device_available}")
    if args.require_cuda and not probe.device_available:
        raise RuntimeError(
            "CUDA is required: no CUDA device is available. "
            "Build BinaryBrain5 with `maturin develop --features cuda` "
            "and run on a CUDA-capable machine."
        )

    train_images, train_labels, test_images, test_labels = load_mnist(args.data_path)
    train_images = np.ascontiguousarray(train_images.reshape(len(train_images), -1), dtype=np.float32)
    test_images = np.ascontiguousarray(test_images.reshape(len(test_images), -1), dtype=np.float32)
    train_targets = np.eye(10, dtype=np.float32)[train_labels]
    test_targets = np.eye(10, dtype=np.float32)[test_labels]
    if args.smoke:
        args.epochs = min(args.epochs, 1)
        train_limit = min(args.smoke_samples, len(train_images))
        test_limit = min(args.smoke_samples, len(test_images))
    else:
        train_limit = test_limit = None

    network = MnistLutNetwork(args.frame_modulation)
    optimizers = [OptimizerAdam(learning_rate=args.learning_rate) for _ in network.luts]
    loss = LossSoftmaxCrossEntropy()
    metrics = MetricsCategoricalAccuracy()

    for epoch in range(args.epochs):
        started = time.perf_counter()
        print(
            f"epoch {epoch + 1}: training {train_limit or len(train_images)} samples "
            f"(batch={args.batch_size}, frame_modulation={args.frame_modulation})",
            flush=True,
        )
        loss.clear()
        metrics.clear()
        for inputs, target_buffer in prefetched_batches(
            train_images,
            train_labels,
            train_targets,
            args.batch_size,
            True,
            args.frame_modulation,
            train_limit,
        ):
            output = network.forward(inputs)
            gradient = loss.calculate(output, target_buffer)
            network.backward(gradient)
            for optimizer, lut in zip(optimizers, network.luts):
                optimizer.update(lut)
            metrics.calculate(output, target_buffer)
        elapsed = time.perf_counter() - started
        print(
            f"epoch {epoch + 1}: train loss={loss.get():.5f} "
            f"accuracy={metrics.get():.4f} elapsed={elapsed:.1f}s"
        )

        loss.clear()
        metrics.clear()
        for inputs, target_buffer in prefetched_batches(
            test_images,
            test_labels,
            test_targets,
            args.batch_size,
            False,
            args.frame_modulation,
            test_limit,
        ):
            output = network.forward(inputs)
            loss.calculate(output, target_buffer)
            metrics.calculate(output, target_buffer)
        print(f"epoch {epoch + 1}: test  loss={loss.get():.5f} accuracy={metrics.get():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=Path("./data"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frame-modulation", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="train/evaluate a small real-data subset")
    parser.add_argument("--smoke-samples", type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.frame_modulation < 1:
        parser.error("epochs, batch-size, and frame-modulation must be positive")
    train(args)


if __name__ == "__main__":
    main()
