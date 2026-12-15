"""MNIST LUT-Network CNN (BinaryBrain4 MnistDifferentiableLutCnn compatible).

This sample trains the same network and with the same settings as
BinaryBrain4's ``samples/python/mnist/MnistDifferentiableLutCnn.ipynb``:

- RealToBinary with frame_modulation_size=7
- 5 LUT convolutions built from DifferentiableLut (6-input LUT + BN +
  binarize) and AverageLut (majority vote), 2 binary max poolings
- BinaryToReal, softmax cross entropy, Adam(lr=0.001), mini batch 64,
  8 epochs

Every layer is a LUT, so the trained network maps directly to FPGA LUTs.
See ``lut_cnn_model.py`` for the network definition.

Usage::

    python examples/mnist_lut_cnn.py --data-path ../data               # GPU
    python examples/mnist_lut_cnn.py --data-path ../data --device cpu  # CPU
    python examples/mnist_lut_cnn.py --smoke                           # quick check
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5.lut as lut  # noqa: E402
from binarybrain5 import (  # noqa: E402
    FrameBuffer,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
)
from lut_cnn_model import make_lut_cnn  # noqa: E402
from mnist_differentiable_lut_torchvision import make_loader  # noqa: E402


def batches(loader, limit: int | None, host_only: bool):
    seen = 0
    for images, labels in loader:
        if limit is not None:
            if seen >= limit:
                return
            images = images[: limit - seen]
            labels = labels[: limit - seen]
        seen += len(labels)
        x = FrameBuffer.from_numpy(
            np.ascontiguousarray(images.numpy(), dtype=np.float32), host_only=host_only
        )
        t = FrameBuffer.from_numpy(
            np.eye(10, dtype=np.float32)[labels.numpy()], host_only=host_only
        )
        if not host_only:
            x.prefetch_device()
            t.prefetch_device()
        yield x, t, len(labels)


def train(args: argparse.Namespace) -> None:
    train_loader = make_loader(args.data_path, args.batch_size, True, args.workers)
    test_loader = make_loader(args.data_path, args.batch_size, False, args.workers)
    limit = args.smoke_samples if args.smoke else None
    host_only = args.device == "cpu"
    if not host_only:
        probe = FrameBuffer.from_numpy(np.zeros((1, 1), dtype=np.float32))
        if not probe.device_available:
            raise RuntimeError("CUDA is not available; build with --features cuda or use --device cpu")
    print(f"device={args.device}", flush=True)

    net, _ = make_lut_cnn(args.frame_modulation_size)
    loss = LossSoftmaxCrossEntropy()
    metrics = MetricsCategoricalAccuracy()
    optimizer = lut.OptimizerAdam(learning_rate=args.learning_rate)
    optimizer.set_model(net)

    for epoch in range(args.epochs):
        started = time.perf_counter()
        loss.clear()
        metrics.clear()
        steps = 0
        for x, t, size in batches(train_loader, limit, host_only):
            y = net.forward(x, train=True)
            dy = loss.calculate(y, t, mini_batch_size=size)
            metrics.calculate(y, t)
            net.backward(dy)
            optimizer.update()
            steps += 1
            if args.progress and steps % args.progress == 0:
                rate = steps / (time.perf_counter() - started)
                print(
                    f"  step {steps}: loss={loss.get():.4f} acc={metrics.get():.4f} "
                    f"({rate:.2f} it/s)",
                    flush=True,
                )
        train_loss, train_acc = loss.get(), metrics.get()
        train_time = time.perf_counter() - started

        loss.clear()
        metrics.clear()
        for x, t, _ in batches(test_loader, limit, host_only):
            y = net.forward(x, train=False)
            loss.calculate(y, t)
            metrics.calculate(y, t)
        print(
            f"epoch[{epoch}] : train loss={train_loss:.6f} acc={train_acc:.6f} "
            f"test loss={loss.get():.6f} accuracy={metrics.get():.6f} "
            f"train_time={train_time:.1f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--progress", type=int, default=0, help="print every N steps")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=256)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
