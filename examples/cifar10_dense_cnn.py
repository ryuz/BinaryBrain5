# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""CIFAR-10 FP32 / binary CNN (BinaryBrain4 Cifar10DenseCnn compatible).

The network and settings of BinaryBrain4's
``samples/python/cifar10/Cifar10DenseCnn.ipynb``: six ``Convolution2d``
layers whose filter is ``DenseAffine`` + ``BatchNormalization`` + ``ReLU``
(32, 64, pool, 64, 128, pool, 512 (5x5), 10 (1x1)), softmax cross entropy,
Adam(lr=0.001), mini batch 32, 8 epochs.

In the binary patterns the network is wrapped by ``RealToBinary`` /
``BinaryToReal``, the frame buffers are BIT and ``send_command("binary
true")`` turns every ``ReLU`` into a binarizer (``x > 0``); a ``DenseAffine``
reads the binary input as -1 / +1, as BinaryBrain4.

Patterns (``--pattern``, repeatable; default all, as the notebook):

- ``real``: FP32 network without binarization
- ``frame=M``: frame modulation ``M`` (1, 3, 7, 15)
- ``depth=D``: depth (channel) modulation ``D`` (3, 7, 15). The notebook's
  ``depth=`` patterns pass only ``frame_modulation_size``; here they use
  ``depth_modulation_size=D`` with ``frame_modulation_size=1``.

Usage::

    python examples/cifar10_dense_cnn.py --data-path ../data --pattern frame=7
    python examples/cifar10_dense_cnn.py --smoke --pattern real --pattern depth=3
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from cifar10_data import load_cifar10  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402

PATTERNS = {
    "real": dict(bin_mode=False),
    "frame=1": dict(frame_modulation_size=1),
    "frame=3": dict(frame_modulation_size=3),
    "frame=7": dict(frame_modulation_size=7),
    "frame=15": dict(frame_modulation_size=15),
    "depth=3": dict(depth_modulation_size=3),
    "depth=7": dict(depth_modulation_size=7),
    "depth=15": dict(depth_modulation_size=15),
}


def make_conv_layer(output_shape, filter_size, bin_dtype):
    return bb.Convolution2d(
        bb.Sequential([
            bb.DenseAffine(output_shape),
            bb.BatchNormalization(),
            bb.ReLU(bin_dtype=bin_dtype),
        ]),
        filter_size=filter_size,
        fw_dtype=bin_dtype)


def make_net(frame_modulation_size=1, depth_modulation_size=1, bin_mode=True) -> bb.Sequential:
    # BIT frame buffers in the binary mode (1/32 of the FP32 memory).
    bin_dtype = bb.DType.BIT if bin_mode else bb.DType.FP32

    net = bb.Sequential([
        make_conv_layer([32], filter_size=(3, 3), bin_dtype=bin_dtype),   # 32x32 -> 30x30
        make_conv_layer([64], filter_size=(3, 3), bin_dtype=bin_dtype),   # 30x30 -> 28x28
        bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),            # 28x28 -> 14x14
        make_conv_layer([64], filter_size=(3, 3), bin_dtype=bin_dtype),   # 14x14 -> 12x12
        make_conv_layer([128], filter_size=(3, 3), bin_dtype=bin_dtype),  # 12x12 -> 10x10
        bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),            # 10x10 -> 5x5
        make_conv_layer([512], filter_size=(5, 5), bin_dtype=bin_dtype),  # 5x5 -> 1x1
        make_conv_layer([10], filter_size=(1, 1), bin_dtype=bin_dtype),   # 1x1 -> 1x1
    ])

    if bin_mode:
        net = bb.Sequential([
            bb.RealToBinary(frame_modulation_size=frame_modulation_size,
                            depth_modulation_size=depth_modulation_size, bin_dtype=bin_dtype),
            net,
            bb.BinaryToReal(frame_integration_size=frame_modulation_size, bin_dtype=bin_dtype),
        ])

    net.set_input_shape([3, 32, 32])

    if bin_mode:
        net.send_command("binary true")
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8, batch_size=32)
    parser.add_argument("--pattern", action="append", choices=list(PATTERNS),
                        help="learning pattern (repeatable, default: all)")
    parser.add_argument("--result-file", default=None,
                        help="JSON file collecting the test accuracies of every pattern")
    args = parser.parse_args()
    save_path = args.save_path
    results = {}
    if args.result_file and os.path.exists(args.result_file):
        with open(args.result_file) as f:
            results = json.load(f)
    for name in args.pattern or list(PATTERNS):
        print(f"--- {name}", flush=True)
        if save_path:
            args.save_path = os.path.join(save_path, name.replace("=", ""))
        results[name] = fit(make_net(**PATTERNS[name]), args, dataset=load_cifar10)
        if args.result_file:
            with open(args.result_file, "w") as f:
                json.dump(results, f, indent=1)
    for name, history in results.items():
        print(f"{name:10s} : " + " ".join(f"{v:.4f}" for v in history))


if __name__ == "__main__":
    main()
