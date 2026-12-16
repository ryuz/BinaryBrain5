# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""CIFAR-10 LUT-Network CNN (BinaryBrain4 Cifar10DifferentiableLutCnn compatible).

The network and settings of BinaryBrain4's
``samples/python/cifar10/Cifar10DifferentiableLutCnn.ipynb``:

- ``RealToBinary`` with frame modulation 7 and depth modulation 15
  (3 channels -> 45 binary channels)
- LUT convolutions built from ``DifferentiableLutBlock`` (stacked
  ``DifferentiableLut`` 6-input LUTs with an ``AverageLut`` in front of the
  output), 2 binary max poolings
- ``BinaryToReal``, softmax cross entropy, Adam(lr=0.0001), mini batch 32,
  8 epochs

``--verilog`` writes the three convolution blocks as AXI4-Stream Verilog
modules (``<name>Cnv0`` .. ``<name>Cnv2``), as the notebook.

Usage::

    python examples/cifar10_lut_cnn.py --data-path ../data
    python examples/cifar10_lut_cnn.py --smoke
    python examples/cifar10_lut_cnn.py --save-path ./runs/cifar10_lut --verilog Cifar10LutCnn.v
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from cifar10_data import load_cifar10  # noqa: E402
from mnist_data import add_common_arguments, fit  # noqa: E402


class DifferentiableLutBlock(bb.Sequential):
    """``depth`` LUT layers; each layer below the top has 6 times the nodes of
    the one above (one 6-input LUT tree per output node)."""

    def __init__(self, output_shape, depth, name=None, batch_norm=True, binarize=True,
                 average=True, bin_dtype=bb.DType.FP32):
        self.layers = []
        output_shape = list(output_shape)
        for i in range(depth):
            layer_name = None if name is None else name + "_" + str(i)
            connection = "serial" if i < depth - 1 else "random"
            if i == 0 and average:
                self.layers.insert(0, bb.AverageLut(output_shape, connection=connection,
                                                    binarize=binarize, name=layer_name,
                                                    bin_dtype=bin_dtype))
            else:
                self.layers.insert(0, bb.DifferentiableLut(output_shape, connection=connection,
                                                           batch_norm=batch_norm,
                                                           binarize=binarize, name=layer_name,
                                                           bin_dtype=bin_dtype))
            output_shape[0] *= 6
        super().__init__(self.layers, name=name)


def make_net(frame_modulation_size=7, depth_modulation_size=15, bin_mode=True) -> bb.Sequential:
    # BIT frame buffers in the binary mode (1/32 of the FP32 memory).
    bin_dtype = bb.DType.BIT if bin_mode else bb.DType.FP32

    def conv(blocks, filter_size=(3, 3)):
        return bb.Convolution2d(bb.Sequential(blocks), filter_size=filter_size, fw_dtype=bin_dtype)

    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size,
                        depth_modulation_size=depth_modulation_size, bin_dtype=bin_dtype),
        bb.Sequential([
            conv([DifferentiableLutBlock([32], 3, bin_dtype=bin_dtype)], (1, 1)),  # pointwise
            conv([DifferentiableLutBlock([32], 3, bin_dtype=bin_dtype)]),  # 32x32 -> 30x30
            conv([DifferentiableLutBlock([64], 3, bin_dtype=bin_dtype)]),  # 30x30 -> 28x28
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),         # 28x28 -> 14x14
        ]),
        bb.Sequential([
            conv([DifferentiableLutBlock([64], 3, bin_dtype=bin_dtype)]),   # 14x14 -> 12x12
            conv([DifferentiableLutBlock([128], 3, bin_dtype=bin_dtype)]),  # 12x12 -> 10x10
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),          # 10x10 -> 5x5
        ]),
        bb.Sequential([
            conv([DifferentiableLutBlock([512], 2, bin_dtype=bin_dtype),
                  DifferentiableLutBlock([10], 3, average=True, bin_dtype=bin_dtype)],
                 (5, 5)),                                                   # 5x5 -> 1x1
        ]),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size, bin_dtype=bin_dtype),
    ])

    net.set_input_shape([3, 32, 32])

    if bin_mode:
        net.send_command("binary true")
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8, batch_size=32)
    parser.set_defaults(learning_rate=0.0001)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--depth-modulation-size", type=int, default=15)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="Cifar10LutCnn")
    args = parser.parse_args()
    net = make_net(args.frame_modulation_size, args.depth_modulation_size)
    fit(net, args, dataset=load_cifar10)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            for i in range(3):
                bb.dump_verilog_lut_cnv_layers(f, f"{args.module_name}Cnv{i}", net[i + 1])


if __name__ == "__main__":
    main()
