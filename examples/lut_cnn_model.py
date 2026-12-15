"""LUT-Network CNN for MNIST, identical to BinaryBrain4's
samples/python/mnist/MnistDifferentiableLutCnn.ipynb network.

Every convolution is a ``Convolution2d`` container whose filter is a small
network of ``DifferentiableLut`` (6-input LUTs) and ``AverageLut``
(majority vote) layers, so the whole network can be synthesized to FPGA LUTs.
"""

from __future__ import annotations

import binarybrain5.lut as lut


def make_lut_cnn(frame_modulation_size: int = 7):
    """Returns ``(net, luts)``; ``luts`` lists the DifferentiableLut layers in
    network order (useful to inspect or copy parameters)."""
    luts = []

    def dlut(size, connection="random"):
        layer = lut.DifferentiableLut([size], connection=connection)
        luts.append(layer)
        return layer

    def conv(layers, filter_size=(3, 3)):
        return lut.Convolution2d(lut.Sequential(layers), filter_size=filter_size)

    net = lut.Sequential([
        lut.RealToBinary(frame_modulation_size=frame_modulation_size),
        lut.Sequential([
            conv([dlut(36 * 6), lut.AverageLut([36], connection="serial")]),
            conv([dlut(2 * 36 * 6), lut.AverageLut([2 * 36], connection="serial")]),
            lut.MaxPooling(filter_size=(2, 2)),
        ]),
        lut.Sequential([
            conv([dlut(2 * 36 * 6), lut.AverageLut([2 * 36], connection="serial")]),
            conv([dlut(4 * 36 * 6), lut.AverageLut([4 * 36], connection="serial")]),
            lut.MaxPooling(filter_size=(2, 2)),
        ]),
        lut.Sequential([
            conv(
                [
                    dlut(6 * 128),
                    lut.AverageLut([128], connection="serial"),
                    dlut(6 * 6 * 10),
                    dlut(6 * 10, connection="serial"),
                    lut.AverageLut([10], connection="serial"),
                ],
                filter_size=(4, 4),
            ),
        ]),
        lut.BinaryToReal(frame_integration_size=frame_modulation_size),
    ])
    net.set_input_shape([1, 28, 28])
    return net, luts
