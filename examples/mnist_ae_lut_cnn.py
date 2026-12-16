# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST LUT-Network CNN autoencoder (BinaryBrain4 MnistAeDifferentiableLutCnn compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistAeDifferentiableLutCnn.ipynb``:

- encoder: LUT convolutions (``padding="same"``) and max poolings down to a
  32 node code
- decoder: LUT layers back to ``[64, 7, 7]``, ``UpSampling`` and LUT
  convolutions up to a 1 channel 28x28 image
- frame modulation 7, BIT frame buffers, mean squared error between the
  output and the input, Adam(lr=0.001), mini batch 32, 4 epochs

``--image FILE`` writes 10 test images (top) and their reconstructions
(bottom) as a PGM file.

Usage::

    python examples/mnist_ae_lut_cnn.py --data-path ../data
    python examples/mnist_ae_lut_cnn.py --smoke
    python examples/mnist_ae_lut_cnn.py --save-path ./runs/ae --image ae.pgm
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, check_device, load_mnist  # noqa: E402


def make_net(frame_modulation_size=7, bin_mode=True) -> bb.Sequential:
    # BIT frame buffers in the binary mode (1/32 of the FP32 memory).
    bin_dtype = bb.DType.BIT if bin_mode else bb.DType.FP32

    def conv(hidden, output):
        return bb.Convolution2d(
            bb.Sequential([
                bb.DifferentiableLut([hidden], bin_dtype=bin_dtype),
                bb.DifferentiableLut([output], bin_dtype=bin_dtype),
            ]),
            filter_size=(3, 3), padding="same", fw_dtype=bin_dtype)

    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size, bin_dtype=bin_dtype),

        # Encoder
        bb.Sequential([
            conv(192, 32),
            conv(192, 32),
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),
            conv(384, 64),
            conv(384, 64),
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),
            bb.DifferentiableLut([1152], bin_dtype=bin_dtype),
            bb.DifferentiableLut([192], bin_dtype=bin_dtype),
            bb.DifferentiableLut([32], bin_dtype=bin_dtype),
        ]),

        # Decoder
        bb.Sequential([
            bb.DifferentiableLut([125], bin_dtype=bin_dtype),
            bb.DifferentiableLut([1024], bin_dtype=bin_dtype),
            bb.DifferentiableLut([64, 7, 7], bin_dtype=bin_dtype),
            bb.UpSampling(filter_size=(2, 2), fw_dtype=bin_dtype),
            conv(384, 64),
            conv(384, 64),
            bb.UpSampling(filter_size=(2, 2), fw_dtype=bin_dtype),
            conv(192, 32),
            bb.Convolution2d(
                bb.Sequential([
                    bb.DifferentiableLut([216], bin_dtype=bin_dtype),
                    bb.DifferentiableLut([36], batch_norm=True, bin_dtype=bin_dtype),
                    bb.DifferentiableLut([6], batch_norm=False, bin_dtype=bin_dtype),
                    bb.DifferentiableLut([1], batch_norm=False, bin_dtype=bin_dtype),
                ]),
                filter_size=(3, 3), padding="same", fw_dtype=bin_dtype),
        ]),

        bb.BinaryToReal(frame_integration_size=frame_modulation_size, bin_dtype=bin_dtype),
    ])

    net.set_input_shape([1, 28, 28])

    if bin_mode:
        net.send_command("binary true")
    else:
        net.send_command("binary false")
    return net


def write_pgm(path, x: np.ndarray, y: np.ndarray, count: int = 10) -> None:
    """Inputs (top row) and reconstructions (bottom row) as an 8-bit PGM."""
    top = np.concatenate([x[i, 0] for i in range(count)], axis=1)
    bottom = np.concatenate([y[i, 0] for i in range(count)], axis=1)
    image = (np.clip(np.concatenate([top, bottom], axis=0), 0.0, 1.0) * 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (image.shape[1], image.shape[0]))
        f.write(image.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4, batch_size=32)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--image", default=None, help="PGM file of test reconstructions")
    args = parser.parse_args()

    host_only = check_device(args.device)
    print(f"device={args.device}", flush=True)
    train_x, _, test_x, _ = load_mnist(args.data_path)
    if args.smoke:
        train_x, test_x = train_x[: args.smoke_samples], test_x[: args.smoke_samples]
    rng = np.random.default_rng(args.seed)

    net = make_net(args.frame_modulation_size)
    loss = bb.LossMeanSquaredError()
    metrics = bb.MetricsMeanSquaredError()
    optimizer = bb.OptimizerAdam(learning_rate=args.learning_rate)
    optimizer.set_variables(net.get_parameters(), net.get_gradients())
    if args.load and args.save_path and bb.load_networks(args.save_path, net):
        print(f"loaded : {bb.get_latest_path(args.save_path)}", flush=True)

    def frames(images):
        x = bb.FrameBuffer.from_numpy(np.ascontiguousarray(images), host_only=host_only)
        if not host_only:
            x.prefetch_device()
        return x

    for epoch in range(args.epochs):
        started = time.perf_counter()
        loss.clear()
        metrics.clear()
        order = rng.permutation(len(train_x))
        for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
            x = frames(train_x[order[start : start + args.batch_size]])
            y = net.forward(x, train=True)
            dy = loss.calculate(y, x)
            net.backward(dy)
            optimizer.update()
            if args.progress and step % args.progress == 0:
                print(f"  step {step}: loss={loss.get():.6f}", flush=True)
        train_loss = loss.get()
        train_time = time.perf_counter() - started

        loss.clear()
        metrics.clear()
        for start in range(0, len(test_x), args.batch_size):
            x = frames(test_x[start : start + args.batch_size])
            y = net.forward(x, train=False)
            loss.calculate(y, x)
            metrics.calculate(y, x)
        print(f"epoch[{epoch}] : train loss(MSE)={train_loss:.6f} "
              f"test loss(MSE)={loss.get():.6f} train_time={train_time:.1f}s", flush=True)
        if args.save_path:
            bb.save_networks(args.save_path, net)

    if args.image:
        x = test_x[:10]
        y = net.forward(frames(x), train=False).to_numpy()
        print(f"write : {args.image}")
        write_pgm(args.image, x, y)


if __name__ == "__main__":
    main()
