"""MNIST LUT-Network MLP (BinaryBrain4 MnistDifferentiableLutSimple compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDifferentiableLutSimple.py``: frame modulation 15,
six DifferentiableLut layers (6-input LUT + BN + binarize), frame
integration, Adam, mini batch 64, 4 epochs.

Usage::

    python examples/mnist_differentiable_lut_simple.py --data-path ../data
    python examples/mnist_differentiable_lut_simple.py --device cpu --smoke
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def make_net(frame_modulation_size: int = 15) -> bb.Sequential:
    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size),
        bb.DifferentiableLut([6 * 6 * 64]),
        bb.DifferentiableLut([6 * 64]),
        bb.DifferentiableLut([64]),
        bb.DifferentiableLut([6 * 6 * 10]),
        bb.DifferentiableLut([6 * 10]),
        bb.DifferentiableLut([10]),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size),
    ])
    net.set_input_shape([1, 28, 28])
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4)
    parser.add_argument("--frame-modulation-size", type=int, default=15)
    args = parser.parse_args()
    fit(make_net(args.frame_modulation_size), args)


if __name__ == "__main__":
    main()
