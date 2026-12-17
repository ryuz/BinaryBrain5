# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST segmentation with a recurrent (IIR) mipmap network.

BinaryBrain4's ``tests/python/mnist/MnistIirSegmentation.ipynb`` (see
https://blog.rtc-lab.com/entry/2021/08/12/120436), without PyTorch:

- data: 2x2 tiles of MNIST digits resized to 32x32 (64x64, randomly
  inverted) with an 11 channel teacher (10 digits + background) weighted by
  the inverse class area
- network: the state is a mipmap of ``depth + 1`` levels (``ch`` channels at
  1/2, 1/4, ... of the input size). Every loop, ``m_net`` computes the output
  from the input and the level 0 state, then ``s_net`` updates the levels
  from the neighbouring levels. The same two networks are reused in every
  loop, so training backpropagates through the loops (BPTT) with the layers'
  forward stacks. Each loop's output gets a softmax cross entropy loss.
- binarized DenseAffine convolutions (``BinaryDenseAffine``), frame
  modulation 3, BIT frame buffers, Adam lr=0.001, mini batch 32

Differences from the notebook:

- The notebook's backward drops a gradient: ``m_net`` and the level 0 update
  of ``s_net`` both read level 0, but the gradient of ``m_net`` overwrote that
  of ``s_net`` (``mipmap[0] = dx1``). They are added here. ``--ver4-backward``
  keeps the notebook's backward for comparison.
- The inference forward passes ``train=False`` to ``s_net`` too.

Usage::

    python examples/mnist_iir_segmentation.py --data-path ../data --epochs 8
    python examples/mnist_iir_segmentation.py --smoke
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import binarybrain5 as bb  # noqa: E402
from mnist_data import check_device, load_mnist  # noqa: E402

ROWS = 2
COLS = 2
IMG = 32


# ---------------------------------------------------------------------------
# data

def resize_bilinear(images: np.ndarray, size: int) -> np.ndarray:
    """``[N, C, H, W]`` to ``[N, C, size, size]``, bilinear with half pixel
    centers (torchvision ``Resize`` when enlarging)."""
    def matrix(src, dst):
        """``[dst, src]`` interpolation weights."""
        pos = np.clip((np.arange(dst) + 0.5) * src / dst - 0.5, 0, src - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, src - 1)
        m = np.zeros((dst, src), dtype=np.float32)
        np.add.at(m, (np.arange(dst), lo), 1 - (pos - lo))
        np.add.at(m, (np.arange(dst), hi), pos - lo)
        return m

    my = matrix(images.shape[2], size)
    mx = matrix(images.shape[3], size)
    return np.ascontiguousarray(my @ images @ mx.T, dtype=np.float32)


def class_weights(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """1 / mean area of each class, normalized to sum 1 (the notebook)."""
    areas = np.zeros(11)
    means = images.reshape(len(images), -1).mean(axis=1)
    np.add.at(areas, labels, means)
    areas[10] = np.sum(1.0 - means)
    areas /= len(images)
    weight = 1.0 / areas
    return weight / np.sum(weight)


def make_dataset(images, labels, count, weight, rng):
    """``count`` tiled images ``[N, 1, 64, 64]`` and teachers ``[N, 11, 64, 64]``.

    The digits are taken in order (cycling), as the notebook's generator.
    """
    h, w = ROWS * IMG, COLS * IMG
    sources = np.zeros((count, 1, h, w), dtype=np.float32)
    teachers = np.zeros((count, 11, h, w), dtype=np.float32)
    index = 0
    for n in range(count):
        for row in range(ROWS):
            for col in range(COLS):
                img, label = images[index % len(images), 0], labels[index % len(images)]
                index += 1
                y, x = row * IMG, col * IMG
                sources[n, 0, y:y + IMG, x:x + IMG] = img
                teachers[n, label, y:y + IMG, x:x + IMG] = img
                teachers[n, 10, y:y + IMG, x:x + IMG] = 1.0 - img
        teachers[n] = (teachers[n] > 0.5) * weight.reshape(11, 1, 1)
        if rng.random() > 0.5:  # random inversion
            sources[n] = 1.0 - sources[n]
    return sources, teachers


# ---------------------------------------------------------------------------
# network

def binary_dense_conv(output_ch, name, bin_dtype):
    """3x3 binarized DenseAffine convolution (the notebook's ``create_dense_conv``)."""
    return bb.Convolution2d(
        bb.BinaryDenseAffine([output_ch, 1, 1], name=name + "_binaffine", bin_dtype=bin_dtype),
        filter_size=(3, 3), padding="same", name=name + "_cnv", fw_dtype=bin_dtype)


class ConvBlock(bb.Sequential):
    """Two 3x3 convolutions."""

    def __init__(self, out_ch, make_conv, name=""):
        self.cnv0 = make_conv(out_ch, name + "_blk0")
        self.cnv1 = make_conv(out_ch, name + "_blk1")
        super().__init__([self.cnv0, self.cnv1], name=name)

    def backward(self, dy):
        dy = self.cnv1.backward(dy)
        return self.cnv0.backward(dy)


class ScaledNetwork(bb.Sequential):
    """One mipmap level.

    ``x0``: this level's input, ``x1``: the next coarser level (upsampled),
    ``u``: the finer level's pooled feature (except for the top network).
    Returns ``y`` (this level's new state, or the output for the top) and
    ``v`` (the pooled feature for the next coarser level).
    """

    def __init__(self, ch, make_conv, top=False, bin_dtype=None):
        self.top = top
        self.up = bb.UpSampling((2, 2), fw_dtype=bin_dtype)
        self.pool = bb.MaxPooling((2, 2), fw_dtype=bin_dtype)
        self.cat0 = bb.Concatenate()
        self.cat1 = bb.Concatenate()
        if top:
            self.cnv0 = ConvBlock(ch, make_conv, name="m_cnv0")
            self.cnv1 = ConvBlock(11, make_conv, name="m_cnv1")
        else:
            self.cnv0 = ConvBlock(ch, make_conv, name="s_cnv0")
            self.cnv1 = ConvBlock(ch, make_conv, name="s_cnv1")
        super().__init__([self.up, self.pool, self.cnv0, self.cnv1])

    def set_input_shape(self, x0_shape, x1_shape, u_shape):
        x1_shape = self.up.set_input_shape(x1_shape)
        x_shape = self.cat0.set_input_shape_multi([x0_shape, x1_shape])
        x_shape = self.cnv0.set_input_shape(x_shape)
        v_shape = self.pool.set_input_shape(x_shape)
        if not self.top:
            x_shape = self.cat1.set_input_shape_multi([u_shape, x_shape])
        y_shape = self.cnv1.set_input_shape(x_shape)
        return y_shape, v_shape

    def forward(self, x0, x1, u, train=True):
        x1 = self.up.forward(x1, train)
        x = self.cat0([x0, x1])
        x = self.cnv0.forward(x, train)
        v = self.pool.forward(x, train)
        if not self.top:
            x = self.cat1([u, x])
        y = self.cnv1.forward(x, train)
        return y, v

    def backward(self, dy, dv):
        dy = self.cnv1.backward(dy)
        if not self.top:
            du, dy0 = self.cat1.backward(dy)
        else:
            du, dy0 = None, dy
        dy = self.cnv0.backward(dy0 + self.pool.backward(dv))
        dx0, dx1 = self.cat0.backward(dy)
        return dx0, self.up.backward(dx1), du


class MipmapNetwork(bb.Sequential):
    """The recurrent mipmap network; ``forward`` returns every loop's output.

    ``frame_modulation_size=None`` leaves out ``RealToBinary`` /
    ``BinaryToReal`` (the network then works on its inputs as they are).
    """

    def __init__(self, loops=3, depth=2, ch=64, *, make_conv=None, frame_modulation_size=3,
                 bin_dtype=bb.DType.BIT, ver4_backward=False):
        if make_conv is None:
            def make_conv(out_ch, name):
                return binary_dense_conv(out_ch, name, bin_dtype)
        self.loops = loops
        self.depth = depth
        self.ch = ch
        self.bin_dtype = bin_dtype
        self.ver4_backward = ver4_backward
        self.modulation = frame_modulation_size
        if frame_modulation_size is not None:
            self.r2b = bb.RealToBinary(frame_modulation_size=frame_modulation_size,
                                       bin_dtype=bin_dtype)
            self.b2r = bb.BinaryToReal(frame_integration_size=frame_modulation_size,
                                       bin_dtype=bin_dtype)
        self.m_net = ScaledNetwork(ch, make_conv, top=True, bin_dtype=bin_dtype)
        self.s_net = ScaledNetwork(ch, make_conv, bin_dtype=bin_dtype)
        super().__init__([self.m_net, self.s_net])

    def level_shape(self, level):
        """Node shape of mipmap ``level`` (1/2 of the input at level 0)."""
        return [self.ch, self.shape[1] >> (level + 1), self.shape[2] >> (level + 1)]

    def set_input_shape(self, shape):
        self.shape = list(shape)
        if self.modulation is not None:
            shape = self.r2b.set_input_shape(shape)
        y_shape, v_shape = self.m_net.set_input_shape(list(shape), self.level_shape(0),
                                                      list(shape))
        self.s_net.set_input_shape(self.level_shape(0), self.level_shape(1), v_shape)
        if self.modulation is not None:
            y_shape = self.b2r.set_input_shape(y_shape)
        return y_shape

    def mipmap(self, frames, dtype):
        return [bb.FrameBuffer.zeros(frames, self.level_shape(i), dtype=dtype)
                for i in range(self.depth + 1)]

    def forward(self, x, train=True):
        self.m_net.clear()
        self.s_net.clear()
        if self.modulation is not None:
            x = self.r2b.forward(x, train)
        mipmap = self.mipmap(x.get_frame_size(), x.get_type())
        ys = []
        for i in range(self.loops):
            y, v = self.m_net.forward(x, mipmap[0], None, train)
            if i < self.loops - 1:
                for j in range(self.depth):
                    mipmap[j], v = self.s_net.forward(mipmap[j], mipmap[j + 1], v, train)
                self.v_shape = v.get_node_shape()
            if self.modulation is not None:
                y = self.b2r.forward(y, train)
            ys.append(y)
        return ys

    def backward(self, dys):
        """Backpropagates every loop's output gradient (BPTT); returns dx."""
        frames = dys[0].get_frame_size() * (self.modulation or 1)
        fp32 = bb.DType.FP32
        dmipmap = self.mipmap(frames, fp32)
        dx = None
        for i in reversed(range(self.loops)):
            du = bb.FrameBuffer.zeros(frames, self.level_shape(0), dtype=fp32)
            if i < self.loops - 1:
                # The last level's pooled feature is not used.
                du = bb.FrameBuffer.zeros(frames, self.v_shape, dtype=fp32)
                for j in reversed(range(self.depth)):
                    # s_net(j) read mipmap[j] and mipmap[j + 1] and wrote mipmap[j].
                    dx0, dx1, du = self.s_net.backward(dmipmap[j], du)
                    dmipmap[j] = dx0
                    dmipmap[j + 1] = dmipmap[j + 1] + dx1
            dy = dys[i]
            if self.modulation is not None:
                dy = self.b2r.backward(dy)
            dx0, dx1, _ = self.m_net.backward(dy, du)
            # m_net read mipmap[0] too: its gradient adds up with s_net(0)'s.
            # (The notebook overwrote it.)
            dmipmap[0] = dx1 if self.ver4_backward else dmipmap[0] + dx1
            dx = dx0 if dx is None else dx + dx0
        return dx


# ---------------------------------------------------------------------------
# training

def buffer(values, host_only):
    x = bb.FrameBuffer.from_numpy(np.ascontiguousarray(values), host_only=host_only)
    if not host_only:
        x.prefetch_device()
    return x


def evaluate(net, test_x, test_t, batch_size, host_only):
    """Loss and accuracy of the last loop's output."""
    loss = bb.LossSoftmaxCrossEntropy()
    metrics = bb.MetricsCategoricalAccuracy()
    for start in range(0, len(test_x), batch_size):
        x = buffer(test_x[start:start + batch_size], host_only)
        t = buffer(test_t[start:start + batch_size], host_only)
        y = net.forward(x, train=False)[-1]
        loss.calculate(y, t)
        metrics.calculate(y, t)
    return loss.get(), metrics.get()


def train(net, data, args, host_only):
    train_x, train_t, test_x, test_t = data
    rng = np.random.default_rng(args.seed)
    loss = bb.LossSoftmaxCrossEntropy()
    metrics = bb.MetricsCategoricalAccuracy()
    optimizer = bb.OptimizerAdam(learning_rate=args.learning_rate)
    optimizer.set_variables(net.get_parameters(), net.get_gradients())
    history = []
    for epoch in range(args.epochs):
        started = time.perf_counter()
        loss.clear()
        metrics.clear()
        net.clear()
        order = rng.permutation(len(train_x))
        for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
            index = order[start:start + args.batch_size]
            x = buffer(train_x[index], host_only)
            t = buffer(train_t[index], host_only)
            ys = net.forward(x, train=True)
            dys = [loss.calculate(y, t) for y in ys]  # every loop's output
            metrics.calculate(ys[-1], t)
            net.backward(dys)
            optimizer.update()
            if args.progress and step % args.progress == 0:
                print(f"  step {step}: loss={loss.get():.6f} acc={metrics.get():.6f}", flush=True)
        elapsed = time.perf_counter() - started
        test = evaluate(net, test_x, test_t, args.batch_size, host_only)
        history.append(test[1])
        if args.save_path:
            bb.save_networks(args.save_path, net, backups=3)
        print(f"epoch[{epoch}] : loss={test[0]:f} acc={test[1]:f} "
              f"(train loss={loss.get():f} acc={metrics.get():f} {elapsed:.1f}s)", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-path", default="./data", help="directory containing MNIST/raw")
    parser.add_argument("--save-path", default="",
                        help="save the network there after every epoch ('' to disable)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--ch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--frame-modulation-size", type=int, default=3)
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--ver4-backward", action="store_true",
                        help="the notebook's backward (drops a level 0 gradient)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--progress", type=int, default=0, help="print every N steps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="64/32 samples, 1 epoch, ch 16")
    args = parser.parse_args()
    if args.smoke:
        args.train_samples, args.test_samples, args.epochs, args.ch = 64, 32, 1, 16

    host_only = check_device(args.device)
    print(f"MnistIirSegmentation : {bb.get_version_string()} device={args.device} "
          f"loops={args.loops} depth={args.depth} ch={args.ch} "
          f"backward={'ver4' if args.ver4_backward else 'fixed'}", flush=True)
    train_images, train_labels, test_images, test_labels = load_mnist(args.data_path)
    train_images = resize_bilinear(train_images, IMG)
    test_images = resize_bilinear(test_images, IMG)
    rng = np.random.default_rng(args.seed)
    weight = class_weights(train_images, train_labels)
    data = (make_dataset(train_images, train_labels, args.train_samples, weight, rng)
            + make_dataset(test_images, test_labels, args.test_samples, weight, rng))

    net = MipmapNetwork(args.loops, args.depth, args.ch,
                        frame_modulation_size=args.frame_modulation_size,
                        ver4_backward=args.ver4_backward)
    net.set_input_shape([1, ROWS * IMG, COLS * IMG])
    net.send_command("binary true")
    train(net, data, args, host_only)


if __name__ == "__main__":
    main()
