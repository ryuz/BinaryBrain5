# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST LUT-Network CNN (BinaryBrain4 MnistDifferentiableLutCnn compatible).

This sample trains the same network and with the same settings as
BinaryBrain4's ``samples/python/mnist/MnistDifferentiableLutCnn.ipynb``:

- RealToBinary with frame_modulation_size=7
- 5 LUT convolutions built from DifferentiableLut (6-input LUT + BN +
  binarize) and AverageLut (majority vote), 2 binary max poolings
- BinaryToReal, softmax cross entropy, Adam(lr=0.001), mini batch 64,
  8 epochs

Every layer is a LUT, so the trained network maps directly to FPGA LUTs.
See ``lut_cnn_model.py`` for the network definition; ``--variant script``
builds the network of BinaryBrain4's ``MnistDifferentiableLutCnn.py``
(DifferentiableLut with default connections instead of AverageLut). ``--verilog`` writes the
three convolution blocks as AXI4-Stream Verilog modules (``<name>Cnv0`` ..
``<name>Cnv2``), as the BinaryBrain4 sample.

Usage::

    python examples/mnist_lut_cnn.py --data-path ../data               # GPU
    python examples/mnist_lut_cnn.py --data-path ../data --device cpu  # CPU
    python examples/mnist_lut_cnn.py --smoke                           # quick check
    python examples/mnist_lut_cnn.py --save-path ./runs/lut_cnn --verilog MnistLutCnn.v
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from lut_cnn_model import make_lut_cnn  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutCnn")
    parser.add_argument("--variant", choices=["notebook", "script"], default="notebook",
                        help="network of MnistDifferentiableLutCnn.ipynb (default) or "
                             "MnistDifferentiableLutCnn.py (DifferentiableLut only)")
    args = parser.parse_args()
    net, _ = make_lut_cnn(args.frame_modulation_size, variant=args.variant)
    fit(net, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            for i in range(3):
                bb.dump_verilog_lut_cnv_layers(f, f"{args.module_name}Cnv{i}", net[i + 1])


if __name__ == "__main__":
    main()
