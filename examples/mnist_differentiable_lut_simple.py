# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST LUT-Network MLP (BinaryBrain4 MnistDifferentiableLutSimple compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDifferentiableLutSimple.py``: frame modulation 15,
six DifferentiableLut layers (6-input LUT + BN + binarize), frame
integration, Adam, mini batch 64, 4 epochs.

After training, ``--verilog`` writes the LUT layers as Verilog and
``--readmemb`` the test set as ``$readmemb`` data for RTL simulation, as the
BinaryBrain4 sample does.

Usage::

    python examples/mnist_differentiable_lut_simple.py --data-path ../data
    python examples/mnist_differentiable_lut_simple.py --device cpu --smoke
    python examples/mnist_differentiable_lut_simple.py --save-path ./runs/lut_simple \\
        --verilog MnistLutSimple.v --readmemb mnist_test.txt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit, test_loader  # noqa: E402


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
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutSimple")
    parser.add_argument("--readmemb", default=None, help="$readmemb test data output file")
    args = parser.parse_args()
    net = make_net(args.frame_modulation_size)
    fit(net, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            bb.dump_verilog_lut_layers(f, module_name=args.module_name, net=net)
    if args.readmemb:
        print(f"write : {args.readmemb}")
        with open(args.readmemb, "w") as f:
            bb.dump_verilog_readmemb_image_classification(f, test_loader(args.data_path))


if __name__ == "__main__":
    main()
