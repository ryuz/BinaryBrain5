# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST stochastic LUT CNN (BinaryBrain4 MnistStochasticLutCnn compatible).

The same network and settings as BinaryBrain4's
``samples/python/mnist/MnistStochasticLutCnn.ipynb``: the LUTs compute with
probabilities instead of binary values (``DifferentiableLut`` with
``binarize=False``, ``batch_norm=False``) and their tables are binarized
(``send_command("lut_binarize true")``), so the trained tables are ordinary
LUTs. Pooling is ``StochasticMaxPooling`` (probabilistic OR) and the input is
the gray level itself (no RealToBinary). 4 epochs, mini batch 32.

After training, the LUT tables are copied to ``BinaryLut`` layers and the
binary network (RealToBinary with 7 modulation frames, BIT frame buffers,
MaxPooling) is evaluated, as the BinaryBrain4 notebook does.

Usage::

    python examples/mnist_stochastic_lut_cnn.py --data-path ../data
    python examples/mnist_stochastic_lut_cnn.py --smoke
    python examples/mnist_stochastic_lut_cnn.py --verilog MnistStochasticLutCnn.v
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import add_common_arguments, batches, check_device, fit, load_mnist  # noqa: E402

# Output nodes of the LUT layers of the 5 convolutions.
LUT_NODES = [[6 * 36, 36], [2 * 6 * 36, 2 * 36], [2 * 6 * 36, 2 * 36], [4 * 6 * 36, 4 * 36],
             [128, 6 * 10, 10]]
FILTERS = [(3, 3), (3, 3), (3, 3), (3, 3), (4, 4)]


def make_net():
    """The stochastic LUT CNN and its LUT layers ``luts[conv][layer]``."""
    luts = [[bb.DifferentiableLut([n], batch_norm=False, binarize=False) for n in nodes]
            for nodes in LUT_NODES]
    cnv = [bb.Convolution2d(bb.Sequential(l), filter_size=f) for l, f in zip(luts, FILTERS)]
    net = bb.Sequential([
        bb.Sequential([cnv[0], cnv[1], bb.StochasticMaxPooling(filter_size=(2, 2))]),
        bb.Sequential([cnv[2], cnv[3], bb.StochasticMaxPooling(filter_size=(2, 2))]),
        bb.Sequential([cnv[4]]),
        bb.Reduce([10]),
    ])
    net.set_input_shape([1, 28, 28])
    net.send_command("binary false")       # real valued (stochastic) LUTs
    net.send_command("lut_binarize true")  # binary LUT tables
    return net, luts


def binary_lut_test(luts, args, frame_modulation_size: int = 7) -> float:
    """Evaluates the trained tables as a binary LUT network (BIT type)."""
    bit = bb.DType.BIT
    bin_luts = [[bb.BinaryLut.from_sparse_model(l, fw_dtype=bit) for l in layers]
                for layers in luts]
    cnv = [bb.Convolution2d(bb.Sequential(l), filter_size=f, fw_dtype=bit)
           for l, f in zip(bin_luts, FILTERS)]
    test_net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size, bin_dtype=bit),
        cnv[0], cnv[1], bb.MaxPooling(filter_size=(2, 2), fw_dtype=bit),
        cnv[2], cnv[3], bb.MaxPooling(filter_size=(2, 2), fw_dtype=bit),
        cnv[4],
        bb.Reduce([10], bin_dtype=bit),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size),
    ])
    test_net.set_input_shape([1, 28, 28])
    host_only = check_device(args.device)
    _, _, test_x, test_t = load_mnist(args.data_path)
    loss = bb.LossSoftmaxCrossEntropy()
    metrics = bb.MetricsCategoricalAccuracy()
    limit = args.smoke_samples if args.smoke else None
    for x, t, _ in batches(test_x, test_t, args.batch_size, shuffle=False,
                           host_only=host_only, limit=limit):
        y = test_net.forward(x, train=False)
        loss.calculate(y, t)
        metrics.calculate(y, t)
    print(f"Binary LUT test : loss={loss.get():.6f} accuracy={metrics.get():.6f}", flush=True)
    return metrics.get()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, epochs=4, batch_size=32)
    parser.add_argument("--verilog", default=None, help="Verilog output file")
    parser.add_argument("--module-name", default="MnistLutCnn")
    args = parser.parse_args()
    net, luts = make_net()
    fit(net, args)
    binary_lut_test(luts, args)

    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            for i in range(3):
                bb.dump_verilog_lut_cnv_layers(f, f"{args.module_name}Cnv{i}", net[i])


if __name__ == "__main__":
    main()
