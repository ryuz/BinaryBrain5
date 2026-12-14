"""BinaryBrain5 MNIST LUT training using torchvision and DataLoader workers.

This is the torchvision/DataLoader variant of ``mnist_differentiable_lut.py``.
It keeps dataset loading in PyTorch while executing the BinaryBrain5 network.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from binarybrain5 import (
    FrameBuffer,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
    OptimizerAdam,
)
from mnist_differentiable_lut import MnistLutNetwork


def make_loader(
    data_path: str,
    batch_size: int,
    train: bool,
    workers: int,
):
    try:
        import torch
        import torchvision
        from torchvision import transforms
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "This example requires working torch and torchvision installations."
        ) from error

    dataset = torchvision.datasets.MNIST(
        root=data_path,
        train=train,
        transform=transforms.ToTensor(),
        download=True,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )


def train(args: argparse.Namespace) -> None:
    train_loader = make_loader(args.data_path, args.batch_size, True, args.workers)
    test_loader = make_loader(args.data_path, args.batch_size, False, args.workers)

    probe = FrameBuffer.from_numpy(
        np.zeros((1, 784), dtype=np.float32),
        host_only=False,
    )
    print(f"BinaryBrain5 device_available={probe.device_available}")
    if args.require_cuda and not probe.device_available:
        raise RuntimeError("CUDA is required; build with `--features cuda`.")

    network = MnistLutNetwork(args.frame_modulation)
    optimizers = [OptimizerAdam(learning_rate=args.learning_rate) for _ in network.luts]
    loss = LossSoftmaxCrossEntropy()
    metrics = MetricsCategoricalAccuracy()

    for epoch in range(args.epochs):
        started = time.perf_counter()
        loss.clear()
        metrics.clear()
        seen = 0
        for images, labels in train_loader:
            if args.smoke and seen >= args.smoke_samples:
                break
            remaining = args.smoke_samples - seen if args.smoke else len(labels)
            if args.smoke and len(labels) > remaining:
                images = images[:remaining]
                labels = labels[:remaining]
            image_values = np.ascontiguousarray(images.numpy().reshape(len(labels), -1))
            target_values = np.eye(10, dtype=np.float32)[labels.numpy()]
            inputs = FrameBuffer.from_numpy(image_values, host_only=False)
            targets = FrameBuffer.from_numpy(target_values, host_only=False)
            inputs.prefetch_device()
            targets.prefetch_device()
            output = network.forward(inputs)
            gradient = loss.calculate(output, targets)
            network.backward(gradient)
            for optimizer, lut in zip(optimizers, network.luts):
                optimizer.update(lut)
            metrics.calculate(output, targets)
            seen += len(labels)
        print(
            f"epoch {epoch + 1}: train loss={loss.get():.5f} "
            f"accuracy={metrics.get():.4f} elapsed={time.perf_counter() - started:.1f}s"
        )

        loss.clear()
        metrics.clear()
        seen = 0
        for images, labels in test_loader:
            if args.smoke and seen >= args.smoke_samples:
                break
            remaining = args.smoke_samples - seen if args.smoke else len(labels)
            if args.smoke and len(labels) > remaining:
                images = images[:remaining]
                labels = labels[:remaining]
            image_values = np.ascontiguousarray(images.numpy().reshape(len(labels), -1))
            target_values = np.eye(10, dtype=np.float32)[labels.numpy()]
            inputs = FrameBuffer.from_numpy(image_values, host_only=False)
            targets = FrameBuffer.from_numpy(target_values, host_only=False)
            inputs.prefetch_device()
            targets.prefetch_device()
            output = network.forward(inputs)
            loss.calculate(output, targets)
            metrics.calculate(output, targets)
            seen += len(labels)
        print(f"epoch {epoch + 1}: test loss={loss.get():.5f} accuracy={metrics.get():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frame-modulation", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=128)
    parser.add_argument("--require-cuda", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
