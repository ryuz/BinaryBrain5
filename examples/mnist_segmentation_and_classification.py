# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST segmentation and classification with LUT-Network (BinaryBrain4 MnistSegmentationAndClassification).

Same network, data and training as BinaryBrain4's
``samples/python/mnist/MnistSegmentationAndClassification.ipynb``:

- input: 84x84 images of 3x3 MNIST digits (random inversion), outputs for
  each pixel of the center 26x26: the digit class (10 channels, softmax cross
  entropy) and whether it is on a digit (1 channel, sigmoid cross entropy)
- 29 shared 3x3 convolution layers (``Switcher`` of a binarized DenseAffine
  and a LUT version, as ``MnistSemanticSegmentation``), then two 1x1 heads
  ``net_cls`` and ``net_seg`` of two layers each; the shared layers get the
  mean of the two heads' gradients
- frame modulation 3, BIT frame buffers, mini batch 16
- training: dense (64 epochs), then for each shared layer distillation of
  the LUT version (2 epochs) and training of it and the later layers
  (4 epochs), then distillation (8 epochs) and training (4 epochs) of the
  LUT heads; each phase is saved under ``--save-path`` and skipped when found

Usage::

    python examples/mnist_segmentation_and_classification.py --data-path ../data
    python examples/mnist_segmentation_and_classification.py --smoke --save-path ''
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
from mnist_segmentation import (COLS, ROWS, Layers, make_dataset, write_pgm,  # noqa: E402
                                write_rtl_files, write_sim_images)
from mnist_semantic_segmentation import make_layers  # noqa: E402

NAME = "MnistSegmentationAndClassification"
CNV_LAYERS = 29


class SegmentationAndClassificationNetwork(bb.Sequential):
    """Shared convolutions and the classification / segmentation heads."""

    def __init__(self, frame_modulation_size, bin_dtype):
        f = Layers(bin_dtype)
        self.input_r2b = bb.RealToBinary(frame_modulation_size=frame_modulation_size,
                                         bin_dtype=bin_dtype)
        self.cls_b2r = bb.BinaryToReal(frame_integration_size=frame_modulation_size,
                                       bin_dtype=bin_dtype)
        self.seg_b2r = bb.BinaryToReal(frame_integration_size=frame_modulation_size,
                                       bin_dtype=bin_dtype)
        self.net_cnv = bb.Sequential()
        for dense, lut in make_layers(f)[:CNV_LAYERS]:
            self.net_cnv.append(bb.Switcher({"dense": dense, "lut": lut}, init_model_name="dense"))

        def head(name, channels):
            return bb.Sequential([
                bb.Switcher({
                    "lut": f.lut_conv(name + "0", 2 * 36),
                    "dense": f.dense_conv(name + "0", 2 * 36),
                }, init_model_name="dense"),
                bb.Switcher({
                    "lut": f.lut_conv(name + "1", channels, depth=3),
                    "dense": f.dense_conv(name + "1", channels),
                }, init_model_name="dense"),
            ])

        self.net_cls = head("cls", 10)
        self.net_seg = head("seg", 1)
        # As BinaryBrain4, the input RealToBinary is not part of the saved list.
        super().__init__([self.net_cnv, self.net_cls, self.net_seg])

    def set_input_shape(self, shape):
        shape = self.input_r2b.set_input_shape(shape)
        shape = self.net_cnv.set_input_shape(shape)
        self.cls_b2r.set_input_shape(self.net_cls.set_input_shape(shape))
        self.seg_b2r.set_input_shape(self.net_seg.set_input_shape(shape))

    def heads(self, x, train):
        y0 = self.cls_b2r.forward(self.net_cls.forward(x, train), train)
        y1 = self.seg_b2r.forward(self.net_seg.forward(x, train), train)
        return y0, y1

    def heads_backward(self, dy0, dy1):
        dy0 = self.net_cls.backward(self.cls_b2r.backward(dy0))
        dy1 = self.net_seg.backward(self.seg_b2r.backward(dy1))
        return dy0 * 0.5 + dy1 * 0.5

    def forward(self, x, train=True):
        x = self.input_r2b.forward(x, train)
        x = self.net_cnv.forward(x, train)
        return self.heads(x, train)

    def backward(self, dy0, dy1):
        return self.net_cnv.backward(self.heads_backward(dy0, dy1))


class Trainer:
    def __init__(self, net, data, args, host_only):
        self.net = net
        self.train_x, self.train_t, self.test_x, self.test_t = data
        self.args = args
        self.host_only = host_only
        self.rng = np.random.default_rng(args.seed)
        self.fms = args.frame_modulation_size

    def buffer(self, values):
        x = bb.FrameBuffer.from_numpy(np.ascontiguousarray(values), host_only=self.host_only)
        if not self.host_only:
            x.prefetch_device()
        return x

    def targets(self, t):
        """(class teacher [10, h, w], digit area teacher [1, h, w])"""
        return self.buffer(t[:, 0:10]), self.buffer(1.0 - t[:, 10:11])

    def batches(self):
        order = self.rng.permutation(len(self.train_x))
        for start in range(0, len(order), self.args.batch_size):
            index = order[start:start + self.args.batch_size]
            yield (self.buffer(self.train_x[index]),) + self.targets(self.train_t[index])

    def progress(self, step, text):
        if self.args.progress and step % self.args.progress == 0:
            print(f"  step {step}: {text}", flush=True)

    @staticmethod
    def criteria():
        return (bb.LossSoftmaxCrossEntropy(), bb.LossSigmoidCrossEntropy(),
                bb.MetricsCategoricalAccuracy(), bb.MetricsBinaryCategoricalAccuracy())

    @staticmethod
    def text(c):
        return "loss0=%f acc0=%f loss1=%f acc1=%f" % (c[0].get(), c[2].get(), c[1].get(), c[3].get())

    def evaluate(self):
        c = self.criteria()
        for start in range(0, len(self.test_x), self.args.batch_size):
            x = self.buffer(self.test_x[start:start + self.args.batch_size])
            t0, t1 = self.targets(self.test_t[start:start + self.args.batch_size])
            y0, y1 = self.net.forward(x, train=False)
            c[0].calculate(y0, t0)
            c[1].calculate(y1, t1)
            c[2].calculate(y0, t0)
            c[3].calculate(y1, t1)
        return self.text(c)

    def save(self, name):
        if self.args.save_path:
            bb.save_networks(os.path.join(self.args.save_path, name), self.net, backups=2)

    def save_named(self, name):
        if self.args.save_path:
            bb.save_networks(self.args.save_path, self.net, name=name)

    def load(self, name):
        path = self.args.save_path
        return bool(path) and bb.load_networks(path, self.net, name=name)

    def train(self, name, epochs, optimizers, step_fn):
        """Common loop: ``step_fn(x, t0, t1, criteria)`` runs forward/backward."""
        for epoch in range(epochs):
            started = time.perf_counter()
            c = self.criteria()
            for step, (x, t0, t1) in enumerate(self.batches(), start=1):
                step_fn(x, t0, t1, c)
                for optimizer in optimizers:
                    optimizer.update()
                self.progress(step, self.text(c))
            elapsed = time.perf_counter() - started
            result = self.evaluate()
            self.save(name)
            print(f"epoch[{epoch}] : {result} ({elapsed:.1f}s)", flush=True)

    def losses(self, y0, y1, t0, t1, c):
        dy0 = c[0].calculate(y0, t0)
        dy1 = c[1].calculate(y1, t1)
        c[2].calculate(y0, t0)
        c[3].calculate(y1, t1)
        return dy0, dy1

    def learning(self, name, epochs):
        """The whole network (BinaryBrain4 ``learning``)."""
        net = self.net
        optimizer = bb.OptimizerAdam()
        optimizer.set_variables(net.get_parameters(), net.get_gradients())

        def step(x, t0, t1, c):
            y0, y1 = net.forward(x, train=True)
            net.backward(*self.losses(y0, y1, t0, t1, c))
        self.train(name, epochs, [optimizer], step)

    def learning_cnv(self, name, index, epochs):
        """Shared layers ``index`` and later and the heads (``learning_cnv``)."""
        net = self.net
        optimizer = bb.OptimizerAdam()
        optimizer.set_variables(net.get_parameters(), net.get_gradients())

        def step(x, t0, t1, c):
            x = net.input_r2b.forward(x, train=False)
            for i in range(CNV_LAYERS):
                x = net.net_cnv[i].forward(x, train=(i >= index))
            y0, y1 = net.heads(x, True)
            dy = net.heads_backward(*self.losses(y0, y1, t0, t1, c))
            for i in reversed(range(index, CNV_LAYERS)):
                dy = net.net_cnv[i].backward(dy)
        self.train(name, epochs, [optimizer], step)

    def learning_post(self, name, epochs):
        """The heads only (``learning_post``)."""
        net = self.net
        optimizers = [bb.OptimizerAdam(), bb.OptimizerAdam()]
        optimizers[0].set_variables(net.net_cls.get_parameters(), net.net_cls.get_gradients())
        optimizers[1].set_variables(net.net_seg.get_parameters(), net.net_seg.get_gradients())

        def step(x, t0, t1, c):
            x = net.net_cnv.forward(net.input_r2b.forward(x, train=False), train=False)
            y0, y1 = net.heads(x, True)
            dy0, dy1 = self.losses(y0, y1, t0, t1, c)
            net.net_cls.backward(net.cls_b2r.backward(dy0))
            net.net_seg.backward(net.seg_b2r.backward(dy1))
        self.train(name, epochs, optimizers, step)

    def distillation(self, name, epochs, parts, prefix):
        """The LUT versions of ``parts`` learn their dense versions' outputs.

        ``parts``: ``(layer, bin2real_teacher, bin2real_student)``; the input
        comes from ``prefix(x)`` (the preceding layers, already LUT).
        """
        losses = [bb.LossMeanSquaredError() for _ in parts]
        optimizers = []
        for layer, _, _ in parts:
            layer.send_command("switch_model lut")
            layer.send_command("parameter_lock false")
            optimizer = bb.OptimizerAdam()
            optimizer.set_variables(layer.get_parameters(), layer.get_gradients())
            optimizers.append(optimizer)
        for epoch in range(epochs):
            started = time.perf_counter()
            for loss in losses:
                loss.clear()
            for step, (x, _, _) in enumerate(self.batches(), start=1):
                self.net.send_command("switch_model lut")
                x = prefix(x)
                for (layer, b2r_t, b2r_y), loss, optimizer in zip(parts, losses, optimizers):
                    layer.send_command("switch_model dense")
                    t = b2r_t.forward(layer.forward(x, train=False), train=False)
                    layer.send_command("switch_model lut")
                    y = b2r_y.forward(layer.forward(x, train=True), train=True)
                    layer.backward(b2r_y.backward(loss.calculate(y, t)))
                    optimizer.update()
                self.progress(step, " ".join(f"loss{i}={loss.get():f}" for i, loss in enumerate(losses)))
            self.save(name)
            print(f"distillation epoch[{epoch}] : "
                  + " ".join(f"loss{i}={loss.get():f}" for i, loss in enumerate(losses))
                  + f" ({time.perf_counter() - started:.1f}s)", flush=True)

    def b2r(self):
        return bb.BinaryToReal(frame_integration_size=self.fms, bin_dtype=bb.DType.BIT)

    def run(self, lut_layers):
        net, args = self.net, self.args
        if not self.load("dense"):
            net.send_command("switch_model dense")
            net.send_command("parameter_lock false")
            self.learning("dense", args.epochs)
            self.save_named("dense")

        if lut_layers > 0 and not self.load(f"cnv{lut_layers - 1}"):
            for i in range(lut_layers):
                layer_name = f"cnv{i}"
                print(f"----- {layer_name} -----", flush=True)
                if self.load(layer_name):
                    continue

                def prefix(x, i=i):
                    x = net.input_r2b.forward(x, train=False)
                    for j in range(i):
                        x = net.net_cnv[j].forward(x, train=False)
                    return x
                self.distillation(layer_name, args.distill_epochs,
                                  [(net.net_cnv[i], self.b2r(), self.b2r())], prefix)
                net.send_command("switch_model dense")
                net.send_command("parameter_lock true")
                for j in range(i + 1):
                    net.net_cnv[j].send_command("switch_model lut")
                print("after distillation : " + self.evaluate(), flush=True)
                net.send_command("parameter_lock false")
                for j in range(i):
                    net.net_cnv[j].send_command("parameter_lock true")
                self.learning_cnv(layer_name, i, args.layer_epochs)
                self.save_named(layer_name)
        self.select(lut_layers, heads=False)
        self.save_named("conv")

        if lut_layers == CNV_LAYERS and not self.load("post"):
            print("----- post -----", flush=True)
            net.send_command("parameter_lock false")

            def prefix(x):
                return net.net_cnv.forward(net.input_r2b.forward(x, train=False), train=False)
            self.distillation("post_distillation", args.post_distill_epochs,
                              [(net.net_cls, net.cls_b2r, self.b2r()),
                               (net.net_seg, net.seg_b2r, self.b2r())], prefix)
            net.send_command("switch_model lut")
            net.send_command("parameter_lock false")
            net.net_cnv.send_command("parameter_lock true")
            self.learning_post("post", args.post_epochs)
            self.save_named("post")
        self.select(lut_layers, heads=lut_layers == CNV_LAYERS)
        self.save_named("final")

    def select(self, lut_layers, heads):
        """Selects the LUT versions of the replaced layers (and the heads)."""
        net = self.net
        net.send_command("switch_model dense")
        for j in range(lut_layers):
            net.net_cnv[j].send_command("switch_model lut")
        if heads:
            net.net_cls.send_command("switch_model lut")
            net.net_seg.send_command("switch_model lut")


def write_view(path, net, x, host_only, count=4):
    """Per sample one row: the source, the 10 class maps and the digit area."""
    y0, y1 = net.forward(bb.FrameBuffer.from_numpy(np.ascontiguousarray(x[:count]),
                                                   host_only=host_only), train=False)
    y = np.concatenate([y0.to_numpy(), y1.to_numpy()], axis=1)
    out = y.shape[-1]
    margin = (x.shape[-1] - out) // 2
    rows = []
    for n in range(min(count, len(x))):
        tiles = [x[n, 0, margin:margin + out, margin:margin + out]] + [y[n, c] for c in range(11)]
        rows.append(np.concatenate([np.pad(t, 1, constant_values=0.5) for t in tiles], axis=1))
    write_pgm(path, np.concatenate(rows, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-path", default="./data", help="directory containing MNIST/raw")
    parser.add_argument("--save-path", default=os.path.join("./data", NAME),
                        help="networks of each phase (resumed when present; '' to disable)")
    parser.add_argument("--epochs", type=int, default=64, help="dense training epochs")
    parser.add_argument("--distill-epochs", type=int, default=2)
    parser.add_argument("--layer-epochs", type=int, default=4)
    parser.add_argument("--post-distill-epochs", type=int, default=8)
    parser.add_argument("--post-epochs", type=int, default=4)
    parser.add_argument("--lut-layers", type=int, default=None,
                        help="replace only the first N shared layers by LUT (default all; "
                             "the heads become LUT only when all are)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--frame-modulation-size", type=int, default=3)
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--progress", type=int, default=0, help="print every N steps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true",
                        help="32/16 samples, 1 epoch per phase, all layers")
    parser.add_argument("--image", default=None, help="PGM of test sources and outputs")
    parser.add_argument("--verilog", default=None, help="Verilog of the LUT layers")
    parser.add_argument("--sim-images", default=None, help="directory of RTL simulation PPMs")
    parser.add_argument("--rtl-input", default=None,
                        help="RTL simulation input image file (the first test source, $readmemb)")
    parser.add_argument("--rtl-expect", default=None,
                        help="expected RTL output file (BinaryBrain5 outputs of --rtl-input: "
                             "segmentation bit, then the 10 class bits)")
    args = parser.parse_args()
    if args.smoke:
        args.train_samples, args.test_samples = 32, 16
        args.epochs = args.distill_epochs = args.layer_epochs = 1
        args.post_distill_epochs = args.post_epochs = 1

    host_only = check_device(args.device)
    print(f"{NAME} : {bb.get_version_string()} device={args.device}", flush=True)
    train_images, train_labels, test_images, test_labels = load_mnist(args.data_path)
    rng = np.random.default_rng(args.seed)
    weight = np.ones(11)  # no class weights in this sample
    train = make_dataset(train_images, train_labels, args.train_samples, 29, weight, rng, noise=False)
    test = make_dataset(test_images, test_labels, args.test_samples, 29, weight, rng, noise=False)

    net = SegmentationAndClassificationNetwork(args.frame_modulation_size, bb.DType.BIT)
    net.send_command("switch_model dense")
    net.set_input_shape([1, ROWS * 28, COLS * 28])
    net.set_name(NAME)
    net.send_command("binary true")

    lut_layers = CNV_LAYERS if args.lut_layers is None else min(args.lut_layers, CNV_LAYERS)
    trainer = Trainer(net, train + test, args, host_only)
    trainer.run(lut_layers)
    print("final : " + trainer.evaluate(), flush=True)

    if args.image:
        print(f"write : {args.image}")
        write_view(args.image, net, test[0], host_only)
    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            bb.dump_verilog_lut_cnv_layers(f, "MnistConv", net.net_cnv)
            bb.dump_verilog_lut_cnv_layers(f, "MnistClassification", net.net_cls)
            bb.dump_verilog_lut_cnv_layers(f, "MnistSegmentation", net.net_seg)
    if args.sim_images:
        print(f"write : {args.sim_images}")
        write_sim_images(args.sim_images, test_images)
    if args.rtl_input or args.rtl_expect:
        def forward(x):
            x = net.net_cnv.forward(x, train=False)
            y_cls = net.net_cls.forward(x, train=False).astype(bb.DType.FP32).numpy()[0]
            y_seg = net.net_seg.forward(x, train=False).astype(bb.DType.FP32).numpy()[0]
            return np.concatenate([y_cls, y_seg])  # MSB: segmentation

        write_rtl_files(forward, test[0][0, 0], args.rtl_input, args.rtl_expect, host_only)


if __name__ == "__main__":
    main()
