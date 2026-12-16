# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST FP32 CNN (based on BinaryBrain4's MnistDenseCnn).

A plain floating point CNN in BinaryBrain4 style: each convolution is a
``Convolution2d`` whose filter is ``DenseAffine`` + ``BatchNormalization`` +
``ReLU``. The layer configuration follows
``samples/cpp/mnist/MnistDenseCnn.cpp`` (conv 32, 32, pool, conv 64, 64,
pool, dense 256, dense 10; BinaryBrain4's default DenseAffine
initialization).

This network uses no LUTs; see ``mnist_lut_cnn.py`` for the LUT-Network CNN.

Usage::

    python examples/mnist_dense_cnn.py --data-path ../data
    python examples/mnist_dense_cnn.py --device cpu --smoke
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def make_net() -> bb.Sequential:
    def conv(channels: int, seed: int):
        return bb.Convolution2d(
            bb.Sequential([
                bb.DenseAffine([channels], seed=seed),
                bb.BatchNormalization(),
                bb.ReLU(),
            ]),
            filter_size=(3, 3),
        )

    net = bb.Sequential([
        conv(32, 1),
        conv(32, 2),
        bb.MaxPooling(filter_size=(2, 2)),
        conv(64, 3),
        conv(64, 4),
        bb.MaxPooling(filter_size=(2, 2)),
        bb.DenseAffine([256], seed=5),
        bb.ReLU(),
        bb.DenseAffine([10], seed=6),
    ])
    net.set_input_shape([1, 28, 28])
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4)
    args = parser.parse_args()
    fit(make_net(), args)


if __name__ == "__main__":
    main()
