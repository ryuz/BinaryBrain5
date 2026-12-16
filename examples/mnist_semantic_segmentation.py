# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST semantic segmentation with LUT-Network (BinaryBrain4 MnistSemanticSegmentation).

Same network, data and training as BinaryBrain4's
``samples/python/mnist/MnistSemanticSegmentation.ipynb``:

- input: 84x84 images of 3x3 MNIST digits (random inversion, no noise),
  output: 11 classes (10 digits + background) per pixel of the center 26x26
- 31 layers, each a ``Switcher`` between a binarized DenseAffine convolution
  and its LUT version: 29 3x3 convolutions (36 channels; the LUT versions are
  a plain 3x3 LUT, pointwise + depthwise, and MobileNet like blocks of 36 to
  288 hidden channels), 1x1 to 72 and 11
- frame modulation 3, BIT frame buffers, softmax cross entropy over the
  channels of each pixel, mini batch 32
- training: the dense layers (64 epochs, Adam lr=0.001), then for each layer
  distillation of the LUT version (2 epochs) and training of it and the later
  layers (4 epochs); each phase is saved under ``--save-path`` and skipped
  when found there

Usage::

    python examples/mnist_semantic_segmentation.py --data-path ../data
    python examples/mnist_semantic_segmentation.py --smoke --save-path ''
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_segmentation import main  # noqa: E402

LAYERS = 31


def make_layers(f):
    """``(dense, lut)`` per layer (BinaryBrain4 ``SemanticSegmentationNetwork``)."""

    def conv_3x3_1(name, output_ch):
        return bb.Sequential([
            f.lut_conv1(name, output_ch, filter_size=(3, 3), connection="random"),
        ])

    def conv_3x3_2(name, output_ch):
        """pointwise + depthwise"""
        return bb.Sequential([
            f.lut_conv(name + "_pw", output_ch, filter_size=(1, 1), connection="serial"),
            f.lut_conv1(name + "_dw", output_ch, filter_size=(3, 3), connection="depthwise"),
        ])

    def conv_3x3_3(name, hidden_ch, output_ch):
        """MobileNet like block"""
        return bb.Sequential([
            f.lut_conv(name + "_pw0", hidden_ch, filter_size=(1, 1), connection="serial"),
            f.lut_conv1(name + "_dw", hidden_ch, filter_size=(3, 3), connection="depthwise"),
            f.lut_conv(name + "_pw1", output_ch, filter_size=(1, 1), connection="serial"),
        ])

    pairs = []
    for i in range(LAYERS):
        name = f"cnv{i}"
        if i < LAYERS - 2:
            dense = f.dense_conv(name, 36, filter_size=(3, 3))
            if i == 0:
                lut = conv_3x3_1(name, 36)
            elif i < 4:
                lut = conv_3x3_2(name, 36)
            else:
                hidden = 36 * (1 if i < 8 else 2 if i < 16 else 4 if i < 24 else 8)
                lut = conv_3x3_3(name, hidden, 36)
        elif i < LAYERS - 1:
            dense = f.dense_conv(name, 2 * 36, filter_size=(1, 1))
            lut = f.lut_conv(name, 2 * 36, filter_size=(1, 1))
        else:
            dense = f.dense_conv(name, 11, filter_size=(1, 1))
            lut = f.lut_conv(name, 11, filter_size=(1, 1), depth=3)
        pairs.append((dense, lut))
    return pairs


if __name__ == "__main__":
    main("MnistSemanticSegmentation", make_layers, margin=29, noise=False,
         epochs=64, distill_epochs=2, layer_epochs=4, doc=__doc__)
