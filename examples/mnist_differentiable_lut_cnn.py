"""MNIST CNN training sample corresponding to BinaryBrain4's LUT-CNN example.

BinaryBrain5 currently exposes regular FP32 convolution layers rather than
BinaryBrain4's nested LUT-convolution container, so this sample uses the
available convolution, pooling, reshape, and affine layers.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from binarybrain5 import (
    FrameBuffer,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
    Sequential,
)
from mnist_differentiable_lut_torchvision import make_loader


def make_model() -> Sequential:
    model = Sequential()
    model.add_convolution(1, 16, 3, 3, padding="valid", seed=1)
    model.add_relu()
    model.add_max_pooling(2, 2)
    model.add_convolution(16, 32, 3, 3, padding="valid", seed=2)
    model.add_relu()
    model.add_max_pooling(2, 2)
    model.add_reshape([32 * 6 * 6])
    model.add_dense(32 * 6 * 6, 10, seed=7)
    return model


def train(args: argparse.Namespace) -> None:
    train_loader = make_loader(args.data_path, args.batch_size, True, args.workers)
    test_loader = make_loader(args.data_path, args.batch_size, False, args.workers)
    probe = FrameBuffer.from_numpy(
        np.zeros((1, 1, 28, 28), dtype=np.float32),
        host_only=False,
    )
    print(f"BinaryBrain5 device_available={probe.device_available} device={args.device}")
    if (args.require_cuda or args.device == "cuda") and not probe.device_available:
        raise RuntimeError("CUDA is required; build with `--features cuda`.")
    host_only = args.device == "cpu"

    model = make_model()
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
            image_values = np.ascontiguousarray(images.numpy(), dtype=np.float32)
            target_values = np.eye(10, dtype=np.float32)[labels.numpy()]
            inputs = FrameBuffer.from_numpy(image_values, host_only=host_only)
            targets = FrameBuffer.from_numpy(target_values, host_only=host_only)
            if not host_only:
                inputs.prefetch_device()
                targets.prefetch_device()
            output = model.forward(inputs)
            gradient = loss.calculate(output, targets)
            metrics.calculate(output, targets)
            model.zero_grad()
            model.backward(gradient)
            model.step_adam(args.learning_rate, 0.9, 0.999)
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
            inputs = FrameBuffer.from_numpy(
                np.ascontiguousarray(images.numpy(), dtype=np.float32),
                host_only=host_only,
            )
            targets = FrameBuffer.from_numpy(
                np.eye(10, dtype=np.float32)[labels.numpy()],
                host_only=host_only,
            )
            if not host_only:
                inputs.prefetch_device()
                targets.prefetch_device()
            output = model.forward(inputs)
            loss.calculate(output, targets)
            metrics.calculate(output, targets)
            seen += len(labels)
        print(f"epoch {epoch + 1}: test loss={loss.get():.5f} accuracy={metrics.get():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=128)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
