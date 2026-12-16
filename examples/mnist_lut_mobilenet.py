# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST LUT-Network MobileNet-style CNN (BinaryBrain4 MnistDifferentiableLutCnnMobileNet compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDifferentiableLutCnnMobileNet.ipynb``: every
convolution is split MobileNet style into a pointwise (1x1) LUT convolution,
a depthwise 3x3 LUT convolution (``connection='depthwise'``: each LUT reads
one channel) and a pointwise output LUT convolution. Frame modulation 7, BIT
frame buffers, Adam(lr=0.001), mini batch 64, 4 epochs.

``--verilog`` writes the three convolution blocks as AXI4-Stream Verilog
modules (``<name>Cnv0`` .. ``<name>Cnv2``), as the notebook.

Usage::

    python examples/mnist_lut_mobilenet.py --data-path ../data
    python examples/mnist_lut_mobilenet.py --smoke
    python examples/mnist_lut_mobilenet.py --save-path ./runs/mobilenet --verilog MnistLutCnn.v
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


def make_conv_layer(output_ch, hidden_ch, padding="valid", bin_dtype=bb.DType.BIT):
    return bb.Sequential([
        # input (pointwise)
        bb.Convolution2d(
            bb.Sequential([
                bb.DifferentiableLut([hidden_ch * 6, 1, 1], bin_dtype=bin_dtype),
                bb.DifferentiableLut([hidden_ch, 1, 1], connection="serial", bin_dtype=bin_dtype),
            ]),
            filter_size=(1, 1),
            fw_dtype=bin_dtype),

        # hidden (depthwise)
        bb.Convolution2d(
            bb.Sequential([
                bb.DifferentiableLut([hidden_ch, 1, 1], connection="depthwise", bin_dtype=bin_dtype),
            ]),
            filter_size=(3, 3), padding=padding,
            fw_dtype=bin_dtype),

        # output (pointwise)
        bb.Convolution2d(
            bb.Sequential([
                bb.DifferentiableLut([output_ch * 6, 1, 1], connection="serial", bin_dtype=bin_dtype),
                bb.DifferentiableLut([output_ch, 1, 1], connection="serial", bin_dtype=bin_dtype),
            ]),
            filter_size=(1, 1),
            fw_dtype=bin_dtype),
    ])


def make_net(frame_modulation_size=7, bin_mode=True) -> bb.Sequential:
    # BIT frame buffers in the binary mode (1/32 of the FP32 memory).
    bin_dtype = bb.DType.BIT if bin_mode else bb.DType.FP32

    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size, bin_dtype=bin_dtype),
        bb.Sequential([
            make_conv_layer(36, 36, bin_dtype=bin_dtype),           # 28x28 -> 26x26
            make_conv_layer(2 * 36, 36, bin_dtype=bin_dtype),       # 26x26 -> 24x24
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),  # 24x24 -> 12x12
        ]),
        bb.Sequential([
            make_conv_layer(2 * 36, 72, bin_dtype=bin_dtype),       # 12x12 -> 10x10
            make_conv_layer(4 * 36, 72, bin_dtype=bin_dtype),       # 10x10 -> 8x8
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),  # 8x8 -> 4x4
        ]),
        bb.Sequential([
            bb.Convolution2d(
                bb.Sequential([
                    bb.DifferentiableLut([6 * 128], bin_dtype=bin_dtype),
                    bb.DifferentiableLut([128], bin_dtype=bin_dtype),
                    bb.DifferentiableLut([10 * 6 * 6], bin_dtype=bin_dtype),
                    bb.DifferentiableLut([10 * 6], bin_dtype=bin_dtype),
                    bb.DifferentiableLut([10], bin_dtype=bin_dtype),
                ]),
                filter_size=(4, 4),
                fw_dtype=bin_dtype),                                # 4x4 -> 1x1
        ]),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size, bin_dtype=bin_dtype),
    ])

    net.set_input_shape([1, 28, 28])

    if bin_mode:
        net.send_command("binary true")
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutCnn")
    args = parser.parse_args()
    net = make_net(args.frame_modulation_size)
    fit(net, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            for i in range(3):
                bb.dump_verilog_lut_cnv_layers(f, f"{args.module_name}Cnv{i}", net[i + 1])


if __name__ == "__main__":
    main()
