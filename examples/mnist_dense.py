# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST FP32 MLP (BinaryBrain4 MnistDenseAffine compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDenseAffine.ipynb``: DenseAffine(1024) - ReLU -
DenseAffine(512) - ReLU - DenseAffine(10), Adam, mini batch 64, 4 epochs.

Usage::

    python examples/mnist_dense.py --data-path ../data
    python examples/mnist_dense.py --device cpu --smoke
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def make_net() -> bb.Sequential:
    net = bb.Sequential([
        bb.DenseAffine([1024]),
        bb.ReLU(),
        bb.DenseAffine([512]),
        bb.ReLU(),
        bb.DenseAffine([10]),
    ])
    net.set_input_shape([28, 28])
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4)
    args = parser.parse_args()
    fit(make_net(), args)


if __name__ == "__main__":
    main()
