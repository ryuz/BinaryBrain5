# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST 4-input LUT-Network MLP (BinaryBrain4 MnistDifferentiableLut4Simple compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDifferentiableLut4Simple.py`` (the training sample
for the GOWIN Tang Nano 4K, Interface 2024-10 supplement): frame modulation
31, five ``DifferentiableLut`` layers with 4-input LUTs (``N=4``), an
``AverageLut`` (``N=4``) and frame integration; Adam(lr=0.001), mini batch 64,
8 epochs, ``send_command("binary true")``.

After training, the LUT layers are written as Verilog (``--verilog``), and the
connection list, ``W`` and binary LUT tables of the first LUT layer are shown,
as in the BinaryBrain4 sample.

Usage::

    python examples/mnist_differentiable_lut4_simple.py --data-path ../data
    python examples/mnist_differentiable_lut4_simple.py --smoke
    python examples/mnist_differentiable_lut4_simple.py --verilog MnistLutSimple.v
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def make_net(frame_modulation_size: int = 31) -> bb.Sequential:
    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size),
        bb.DifferentiableLut([64 * 4 * 2], connection="random", N=4),
        bb.DifferentiableLut([64 * 4], connection="serial", N=4),
        bb.DifferentiableLut([64], connection="serial", N=4),
        bb.DifferentiableLut([10 * 4 * 4], connection="random", N=4),
        bb.DifferentiableLut([10 * 4], connection="serial", N=4),
        bb.AverageLut([10], connection="serial", N=4),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size),
    ])
    net.set_input_shape([1, 28, 28])
    net.send_command("binary true")
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8)
    parser.add_argument("--frame-modulation-size", type=int, default=31)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutSimple")
    args = parser.parse_args()
    net = make_net(args.frame_modulation_size)
    fit(net, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            bb.dump_verilog_lut_layers(f, module_name=args.module_name, net=net)

    # The first LUT layer: connections, parameters and binary LUT tables.
    layer0 = net[1]
    connection_mat = np.array(layer0.get_connection_list())
    print(connection_mat.shape)
    print(connection_mat)
    w = layer0.W()
    print(w.shape)
    print(w)
    lut_mat = np.array(layer0.get_lut_table_list())
    print(lut_mat.shape)
    print(lut_mat)


if __name__ == "__main__":
    main()
