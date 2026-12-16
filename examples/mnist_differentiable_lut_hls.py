# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST LUT-Network for HLS (BinaryBrain4 MnistDifferentiableLutHls compatible).

Same network and settings as BinaryBrain4's
``samples/python/mnist/MnistDifferentiableLutHls.ipynb``: binarized input,
three DifferentiableLut layers and a DepthwiseDenseAffineQuantize layer
(8-bit weights), Adam with learning rate 0.0001, mini batch 64, 16 epochs.

After training the sample writes the HLS (C++ high-level synthesis) source
of the LUT layers and the quantized affine parameters
(``<output-dir>/MnistDifferentiableLutHls.h``) and a test bench data header
(``<output-dir>/mnist_test_data.h``), as the BinaryBrain4 notebook does.

Usage::

    python examples/mnist_differentiable_lut_hls.py --data-path ../data
    python examples/mnist_differentiable_lut_hls.py --data-path ../data --smoke --epochs 1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, fit, load_mnist  # noqa: E402

NET_NAME = "MnistDifferentiableLutHls"


def make_net() -> bb.Sequential:
    net = bb.Sequential([
        bb.Binarize(binary_th=0.5, binary_low=0.0, binary_high=1.0),
        bb.DifferentiableLut([256]),
        bb.DifferentiableLut([128]),
        bb.DifferentiableLut([10, 64]),
        bb.DepthwiseDenseAffineQuantize([10]),
    ])
    net.set_input_shape([1, 28, 28])
    net.send_command("binary true")
    return net


def write_hls(f, net: bb.Sequential, function_name: str) -> None:
    """The HLS header of the BinaryBrain4 notebook: LUT layers 1-3 and the
    8-bit weights and bias of the last layer (scaled by 256)."""
    f.write("// BinaryBrain MnistDifferentiableLut HLS sample\n\n")
    f.write('#include "ap_int.h"\n\n')

    for i in range(1, 4):
        bb.dump_hls_lut_layer(f, function_name + "_layer%d" % i, net[i])
    f.write("\n\n")

    W = (net[4].WQ() * 256).astype(np.int32)
    # bQ has shape (depth, 1); BinaryBrain4 formats b[i] directly, which
    # current numpy no longer accepts for a one-element array.
    b = (net[4].bQ() * 256).astype(np.int32).reshape(-1)
    f.write("const int DWA_DEPTH = %d;\n" % W.shape[2])
    f.write("const ap_int<8> W_tbl[%d][DWA_DEPTH] =\n" % (W.shape[0]))
    f.write("    {\n")
    for i in range(W.shape[0]):
        f.write("        {")
        for j in range(W.shape[2]):
            f.write("%5d, " % W[i][0][j])
        f.write("},\n")
    f.write("    };\n\n")

    f.write("const ap_int<8> b_tbl[DWA_DEPTH] = {")
    for i in range(b.shape[0]):
        f.write("%5d, " % b[i])
    f.write("};\n\n")


def write_test_data(f, images: np.ndarray, labels: np.ndarray, tests: int = 20) -> None:
    """Test bench data: the first ``tests`` test images binarized at 0.5."""
    f.write("\n")
    f.write("unsigned int test_size = %d;\n" % tests)
    f.write("unsigned int test_images[%d][28][28] = {\n" % tests)
    for i in range(tests):
        f.write("    {\n")
        for y in range(28):
            f.write("        {")
            for x in range(28):
                f.write("1," if images[i][0][y][x] > 0.5 else "0,")
            f.write("},\n")
        f.write("    },\n")
    f.write("};\n\n")

    f.write("unsigned int test_labels[%d] = {" % tests)
    for i in range(tests):
        f.write("%d," % labels[i])
    f.write("};\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=16)
    parser.set_defaults(learning_rate=0.0001)
    parser.add_argument("--output-dir", default=os.path.join(".", "data", NET_NAME),
                        help="directory of the HLS source and the test bench data")
    parser.add_argument("--function-name", default="MnistLut")
    args = parser.parse_args()
    net = make_net()
    fit(net, args)

    os.makedirs(args.output_dir, exist_ok=True)
    hls_file = os.path.join(args.output_dir, NET_NAME + ".h")
    print(f"write : {hls_file}")
    with open(hls_file, "w") as f:
        write_hls(f, net, args.function_name)

    test_file = os.path.join(args.output_dir, "mnist_test_data.h")
    print(f"write : {test_file}")
    _, _, test_x, test_t = load_mnist(args.data_path)
    with open(test_file, "w") as f:
        write_test_data(f, test_x, test_t)


if __name__ == "__main__":
    main()
