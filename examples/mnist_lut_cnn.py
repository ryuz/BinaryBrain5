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
``<name>Cnv2``), as the BinaryBrain4 sample. ``--rtl-input`` / ``--rtl-expect``
write a test image and BinaryBrain5's outputs for the RTL simulation of
``examples/verilog/mnist_lut_cnn`` (see docs/fpga.md).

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

import numpy as np  # noqa: E402

import binarybrain5 as bb  # noqa: E402
from lut_cnn_model import make_lut_cnn  # noqa: E402
from mnist_data import add_common_arguments, fit, load_mnist  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=8)
    parser.add_argument("--frame-modulation-size", type=int, default=7)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutCnn")
    parser.add_argument("--variant", choices=["notebook", "script"], default="notebook",
                        help="network of MnistDifferentiableLutCnn.ipynb (default) or "
                             "MnistDifferentiableLutCnn.py (DifferentiableLut only)")
    parser.add_argument("--rtl-input", default=None,
                        help="RTL simulation input image file (4x4 test digits, $readmemb)")
    parser.add_argument("--rtl-expect", default=None,
                        help="expected RTL output file (BinaryBrain5 outputs of --rtl-input)")
    args = parser.parse_args()
    net, _ = make_lut_cnn(args.frame_modulation_size, variant=args.variant)
    fit(net, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            for i in range(3):
                bb.dump_verilog_lut_cnv_layers(f, f"{args.module_name}Cnv{i}", net[i + 1])
    if args.rtl_input or args.rtl_expect:
        _, _, test_x, _ = load_mnist(args.data_path)
        write_rtl_files(net, test_x[:16], args.rtl_input, args.rtl_expect, args.device == "cpu")


def rtl_image(images: np.ndarray, tiles: int = 4) -> np.ndarray:
    """``tiles`` x ``tiles`` 28x28 images as one binary image (``x > 0.5``)."""
    image = np.zeros((tiles * 28, tiles * 28), dtype=np.float32)
    for i in range(tiles * tiles):
        y, x = divmod(i, tiles)
        image[y * 28:(y + 1) * 28, x * 28:(x + 1) * 28] = images[i].reshape(28, 28)
    return (image > 0.5).astype(np.float32)


def write_rtl_files(net, images, input_path=None, expect_path=None, host_only=False) -> None:
    """Writes the input image and the expected output of the RTL simulation of
    the three convolution blocks (``examples/verilog/mnist_lut_cnn``).

    The Verilog pads every convolution's input with zeros at the frame edges,
    so only the output pixels whose 28x28 window lies inside the image are
    compared. Its windows are centered at ``(n - 1) / 2`` (3x3: 1, 4x4: 1) and
    its 2x2 max poolings take the pixel and the one before it, so the windows
    that line up with them start at 4k + 2: BinaryBrain5 runs the blocks on
    the image without its first 2 rows and columns, and its output pixel
    ``i`` is the RTL output pixel ``i + 3``. The expected file has one ``%b``
    line per RTL output pixel (raster order, MSB = class 9), ``x`` where the
    Verilog output is not compared.
    """
    image = rtl_image(images)
    size = image.shape[0]
    if input_path:
        print(f"write : {input_path}")
        with open(input_path, "w") as f:
            for row in image:
                f.write("".join("1" if v else "0" for v in row[::-1]) + "\n")
    if not expect_path:
        return
    blocks = bb.Sequential([net[1], net[2], net[3]])
    blocks.set_input_shape([1, size - 2, size - 2])
    x = bb.FrameBuffer.from_numpy(image[np.newaxis, np.newaxis, 2:, 2:].copy(),
                                  host_only=host_only).astype(bb.DType.BIT)
    y = blocks.forward(x, train=False).astype(bb.DType.FP32).numpy()[0]
    blocks.set_input_shape([1, 28, 28])
    classes = y.shape[0]
    valid = ((size - 2 - 4) // 2 - 4) // 2 - 3  # whole windows (MaxPooling rounds up)
    print(f"write : {expect_path}")
    with open(expect_path, "w") as f:
        for oy in range(size // 4):
            for ox in range(size // 4):
                iy, ix = oy - 3, ox - 3
                if 0 <= iy < valid and 0 <= ix < valid:
                    f.write("".join("1" if v > 0.5 else "0" for v in y[::-1, iy, ix]) + "\n")
                else:
                    f.write("x" * classes + "\n")


if __name__ == "__main__":
    main()
