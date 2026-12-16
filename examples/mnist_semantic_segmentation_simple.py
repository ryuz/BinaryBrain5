# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST semantic segmentation with LUT-Network (BinaryBrain4 MnistSemanticSegmentationSimple).

Same network, data and training as BinaryBrain4's
``samples/python/mnist/MnistSemanticSegmentationSimple.ipynb``:

- input: 84x84 images of 3x3 MNIST digits (random inversion and noise),
  output: 11 classes (10 digits + background) per pixel of the center 28x28
- 30 layers, each a ``Switcher`` between a binarized DenseAffine convolution
  and its LUT version: 28 3x3 convolutions (36 channels), 1x1 to 72 and 11
- frame modulation 3, BIT frame buffers, softmax cross entropy over the
  channels of each pixel, mini batch 32
- training: the dense layers (128 epochs, Adam lr=0.001), then for each
  layer distillation of the LUT version (8 epochs) and training of it and the
  later layers (16 epochs); each phase is saved under ``--save-path`` and
  skipped when found there

The full schedule takes very long: shorten it with ``--epochs``,
``--distill-epochs``, ``--layer-epochs`` and ``--lut-layers``.

Usage::

    python examples/mnist_semantic_segmentation_simple.py --data-path ../data
    python examples/mnist_semantic_segmentation_simple.py --smoke --save-path ''
    python examples/mnist_semantic_segmentation_simple.py --epochs 4 --distill-epochs 1 \\
        --layer-epochs 1 --image seg.pgm --verilog MnistSemanticSegmentationSimple.v
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_segmentation import main  # noqa: E402

LAYERS = 28 + 2


def make_layers(f):
    """``(dense, lut)`` per layer (BinaryBrain4 ``SemanticSegmentationNetwork``)."""
    pairs = []
    for i in range(LAYERS):
        name = f"cnv{i}"
        if i < LAYERS - 2:
            dense = f.dense_conv(name, 36, filter_size=(3, 3))
            hidden = 36 if i == 0 else 36 * 6
            lut = bb.Sequential([
                f.lut_conv1(name + "_dw", hidden, filter_size=(3, 3), connection="random"),
                f.lut_conv(name + "_pw", 36, filter_size=(1, 1), connection="serial"),
            ])
        else:
            channels = 2 * 36 if i < LAYERS - 1 else 11
            dense = f.dense_conv(name, channels, filter_size=(1, 1))
            lut = f.lut_conv(name, channels, filter_size=(1, 1))
        pairs.append((dense, lut))
    return pairs


if __name__ == "__main__":
    main("MnistSemanticSegmentationSimple", make_layers, margin=28, noise=True,
         epochs=128, distill_epochs=8, layer_epochs=16, doc=__doc__)
