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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lut_cnn_model import make_lut_cnn  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    args = parser.parse_args()
    net, _ = make_lut_cnn(args.frame_modulation_size)
    fit(net, args)


if __name__ == "__main__":
    main()
