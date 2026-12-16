# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""LUT-Network CNN for MNIST, identical to BinaryBrain4's
samples/python/mnist/MnistDifferentiableLutCnn.ipynb network.

Every convolution is a ``Convolution2d`` container whose filter is a small
network of ``DifferentiableLut`` (6-input LUTs) and ``AverageLut``
(majority vote) layers, so the whole network can be synthesized to FPGA LUTs.
The code is the notebook's network definition with ``bb`` = ``binarybrain5``.
"""

from __future__ import annotations

import binarybrain5 as bb


def make_lut_cnn(frame_modulation_size: int = 7, bin_dtype=bb.DType.BIT, variant: str = "notebook"):
    """Returns ``(net, luts)``; ``luts`` lists the DifferentiableLut layers in
    network order (useful to inspect or copy parameters).

    ``variant="script"`` builds the network of BinaryBrain4's
    ``MnistDifferentiableLutCnn.py`` instead: DifferentiableLut with the
    default connections in place of every AverageLut and random connection.
    """
    if variant not in ("notebook", "script"):
        raise ValueError(f"unknown variant: {variant}")
    script = variant == "script"
    luts = []

    def dlut(size, connection="random"):
        if script:
            layer = bb.DifferentiableLut([size], bin_dtype=bin_dtype)
        else:
            layer = bb.DifferentiableLut([size], connection=connection, bin_dtype=bin_dtype)
        luts.append(layer)
        return layer

    def alut(size):
        if script:
            return dlut(size)
        return bb.AverageLut([size], connection="serial", bin_dtype=bin_dtype)

    def conv(layers, filter_size=(3, 3)):
        return bb.Convolution2d(bb.Sequential(layers), filter_size=filter_size, fw_dtype=bin_dtype)

    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=frame_modulation_size, bin_dtype=bin_dtype),
        bb.Sequential([
            conv([dlut(36 * 6), alut(36)]),
            conv([dlut(2 * 36 * 6), alut(2 * 36)]),
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),
        ]),
        bb.Sequential([
            conv([dlut(2 * 36 * 6), alut(2 * 36)]),
            conv([dlut(4 * 36 * 6), alut(4 * 36)]),
            bb.MaxPooling(filter_size=(2, 2), fw_dtype=bin_dtype),
        ]),
        bb.Sequential([
            conv(
                [
                    dlut(6 * 128),
                    alut(128),
                    dlut(6 * 6 * 10),
                    dlut(6 * 10, connection="serial"),
                    alut(10),
                ],
                filter_size=(4, 4),
            ),
        ]),
        bb.BinaryToReal(frame_integration_size=frame_modulation_size, bin_dtype=bin_dtype),
    ])
    net.set_input_shape([1, 28, 28])
    return net, luts
