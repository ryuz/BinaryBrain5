# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""Shared parts of the MNIST semantic segmentation samples.

BinaryBrain4's ``MnistSemanticSegmentationSimple`` / ``MnistSemanticSegmentation``
notebooks, without PyTorch / matplotlib:

- data: 3x3 tiles of MNIST digits (84x84, optionally inverted and noisy) with
  an 11 channel teacher (10 digits + background, class weighted) cropped by
  ``margin`` on each side
- network: ``RealToBinary`` -> ``Switcher({"dense", "lut"})`` per layer ->
  ``BinaryToReal``; trained first with the binarized DenseAffine layers, then
  each layer is replaced by its LUT version (distillation from the dense
  layer, then training of that layer and the following ones)
- the training phases are saved with ``bb.save_networks(path, net, name=...)``
  and skipped when already saved, as in BinaryBrain4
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

ROWS = 3
COLS = 3


# ---------------------------------------------------------------------------
# data

def class_weights(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """BinaryBrain4: 1 / mean area of each class (normalized), background x10."""
    areas = np.zeros(11)
    means = images.reshape(len(images), -1).mean(axis=1)
    np.add.at(areas, labels, means)
    areas[10] = np.sum(1.0 - means)
    areas /= len(images)
    weight = 1.0 / areas
    weight /= np.max(weight)
    weight[10] *= 10
    return weight


def make_dataset(images, labels, count, margin, weight, rng, *, noise=True):
    """``count`` tiled images ``[N, 1, 84, 84]`` and teachers ``[N, 11, h, w]``.

    The digits are taken in order (cycling), as BinaryBrain4's generator.
    """
    size = ROWS * 28
    out = size - 2 * margin
    sources = np.zeros((count, 1, size, size), dtype=np.float32)
    teachers = np.zeros((count, 11, out, out), dtype=np.float32)
    index = 0
    for n in range(count):
        source = np.zeros((1, size, size), dtype=np.float32)
        teaching = np.zeros((11, size, size), dtype=np.float32)
        for row in range(ROWS):
            for col in range(COLS):
                img, label = images[index % len(images), 0], labels[index % len(images)]
                index += 1
                y, x = row * 28, col * 28
                source[0, y:y + 28, x:x + 28] = img
                teaching[label, y:y + 28, x:x + 28] = img
                teaching[10, y:y + 28, x:x + 28] = 1.0 - img
        teaching = (teaching > 0.5).astype(np.float32) * weight.reshape(11, 1, 1).astype(np.float32)
        if rng.random() > 0.5:  # random inversion
            source = 1.0 - source
        if noise:
            source += rng.normal(0, rng.uniform(0, 0.3), source.shape).astype(np.float32)
            source = np.clip(source, 0.0, 1.0)
        sources[n] = source
        teachers[n] = teaching[:, margin:size - margin, margin:size - margin]
    return sources, teachers


# ---------------------------------------------------------------------------
# layers (BinaryBrain4 create_* helpers)

class Layers:
    def __init__(self, bin_dtype):
        self.bin_dtype = bin_dtype

    def lut_conv1(self, name, output_ch, filter_size=(1, 1), padding="valid", connection="serial",
                  batch_norm=True):
        """One LUT layer convolution."""
        return bb.Convolution2d(
            bb.DifferentiableLut([output_ch, 1, 1], connection=connection, batch_norm=batch_norm,
                                 name=name + "_lut_dl", bin_dtype=self.bin_dtype),
            filter_size=filter_size, padding=padding, name=name + "_lut_conv",
            fw_dtype=self.bin_dtype)

    def lut_conv(self, name, output_ch, filter_size=(1, 1), padding="valid", connection="serial",
                 batch_norm=True, depth=2):
        """``depth`` LUT layers (x6 per level) convolution (create_lut_conv2/3)."""
        layers = []
        for level in range(depth):
            channels = output_ch * 6 ** (depth - 1 - level)
            layers.append(bb.DifferentiableLut(
                [channels, 1, 1], connection=connection if level == 0 else "serial",
                batch_norm=batch_norm, name=f"{name}_lut_dl{level}", bin_dtype=self.bin_dtype))
        return bb.Convolution2d(bb.Sequential(layers), filter_size=filter_size, padding=padding,
                                name=name + "_lut_conv", fw_dtype=self.bin_dtype)

    def dense_conv(self, name, output_ch, filter_size=(1, 1), padding="valid"):
        """Binarized DenseAffine convolution."""
        return bb.Convolution2d(
            bb.Sequential([
                bb.DenseAffine([output_ch, 1, 1], name=name + "_dense_affine"),
                bb.BatchNormalization(name=name + "_dense_bn"),
                bb.Binarize(name=name + "_dense_act", bin_dtype=self.bin_dtype),
            ]),
            filter_size=filter_size, padding=padding, name=name + "_dense_conv",
            fw_dtype=self.bin_dtype)


class SemanticSegmentationNetwork(bb.Sequential):
    """RealToBinary -> Switcher layers -> BinaryToReal (BinaryBrain4 class)."""

    def __init__(self, layer_pairs, frame_modulation_size, bin_dtype):
        self.real2bin = bb.RealToBinary(frame_modulation_size=frame_modulation_size,
                                        bin_dtype=bin_dtype)
        self.bin2real = bb.BinaryToReal(frame_integration_size=frame_modulation_size,
                                        bin_dtype=bin_dtype)
        self.net_cnv = bb.Sequential()
        for dense, lut in layer_pairs:
            self.net_cnv.append(bb.Switcher({"dense": dense, "lut": lut}, init_model_name="dense"))
        self.layers = len(layer_pairs)
        super().__init__([self.real2bin, self.net_cnv, self.bin2real])

    def set_input_shape(self, shape):
        shape = self.real2bin.set_input_shape(shape)
        shape = self.net_cnv.set_input_shape(shape)
        return self.bin2real.set_input_shape(shape)

    def forward(self, x, train=True):
        x = self.real2bin.forward(x, train)
        x = self.net_cnv.forward(x, train)
        return self.bin2real.forward(x, train)

    def backward(self, dy):
        dy = self.bin2real.backward(dy)
        return self.net_cnv.backward(dy)


# ---------------------------------------------------------------------------
# training

class Trainer:
    def __init__(self, net, data, args, host_only):
        self.net = net
        self.train_x, self.train_t, self.test_x, self.test_t = data
        self.args = args
        self.host_only = host_only
        self.rng = np.random.default_rng(args.seed)
        self.frame_modulation_size = args.frame_modulation_size

    def buffer(self, values):
        x = bb.FrameBuffer.from_numpy(np.ascontiguousarray(values), host_only=self.host_only)
        if not self.host_only:
            x.prefetch_device()
        return x

    def batches(self):
        order = self.rng.permutation(len(self.train_x))
        for start in range(0, len(order), self.args.batch_size):
            index = order[start:start + self.args.batch_size]
            yield self.buffer(self.train_x[index]), self.buffer(self.train_t[index])

    def progress(self, step, text):
        if self.args.progress and step % self.args.progress == 0:
            print(f"  step {step}: {text}", flush=True)

    def evaluate(self):
        loss = bb.LossSoftmaxCrossEntropy()
        metrics = bb.MetricsCategoricalAccuracy()
        for start in range(0, len(self.test_x), self.args.batch_size):
            x = self.buffer(self.test_x[start:start + self.args.batch_size])
            t = self.buffer(self.test_t[start:start + self.args.batch_size])
            y = self.net.forward(x, train=False)
            loss.calculate(y, t)
            metrics.calculate(y, t)
        return loss.get(), metrics.get()

    def save(self, name):
        if self.args.save_path:
            bb.save_networks(os.path.join(self.args.save_path, name), self.net, backups=2)

    def learning(self, name, epochs, learning_rate):
        """The whole network (BinaryBrain4 ``learning``)."""
        net = self.net
        loss = bb.LossSoftmaxCrossEntropy()
        metrics = bb.MetricsCategoricalAccuracy()
        optimizer = bb.OptimizerAdam(learning_rate=learning_rate)
        optimizer.set_variables(net.get_parameters(), net.get_gradients())
        for epoch in range(epochs):
            started = time.perf_counter()
            loss.clear()
            metrics.clear()
            for step, (x, t) in enumerate(self.batches(), start=1):
                y = net.forward(x, train=True)
                dy = loss.calculate(y, t)
                metrics.calculate(y, t)
                net.backward(dy)
                optimizer.update()
                self.progress(step, f"loss={loss.get():.6f} acc={metrics.get():.6f}")
            train = (loss.get(), metrics.get(), time.perf_counter() - started)
            test = self.evaluate()
            self.save(name)
            print(f"epoch[{epoch}] : loss={test[0]:f} acc={test[1]:f} "
                  f"(train loss={train[0]:f} acc={train[1]:f} {train[2]:.1f}s)", flush=True)

    def learning_layer(self, name, index, epochs):
        """Layers ``index`` and later (BinaryBrain4 ``learning_layer``)."""
        net = self.net
        loss = bb.LossSoftmaxCrossEntropy()
        metrics = bb.MetricsCategoricalAccuracy()
        optimizer = bb.OptimizerAdam()
        optimizer.set_variables(net.get_parameters(), net.get_gradients())
        for epoch in range(epochs):
            started = time.perf_counter()
            loss.clear()
            metrics.clear()
            for step, (x, t) in enumerate(self.batches(), start=1):
                x = net.real2bin.forward(x, train=False)
                for i in range(net.layers):
                    x = net.net_cnv[i].forward(x, train=(i >= index))
                y = net.bin2real.forward(x, train=True)
                dy = loss.calculate(y, t)
                metrics.calculate(y, t)
                dy = net.bin2real.backward(dy)
                for i in reversed(range(index, net.layers)):
                    dy = net.net_cnv[i].backward(dy)
                optimizer.update()
                self.progress(step, f"loss={loss.get():.6f} acc={metrics.get():.6f}")
            elapsed = time.perf_counter() - started
            test = self.evaluate()
            self.save(name)
            print(f"epoch[{epoch}] : loss={test[0]:f} acc={test[1]:f} ({elapsed:.1f}s)", flush=True)

    def distillation_layer(self, name, index, epochs):
        """The LUT version of layer ``index`` learns the dense version's output."""
        net = self.net
        loss = bb.LossMeanSquaredError()
        optimizer = bb.OptimizerAdam()
        cnv_layer = net.net_cnv[index]
        bin2real0 = bb.BinaryToReal(frame_integration_size=self.frame_modulation_size,
                                    bin_dtype=net.bin_dtype)
        bin2real1 = bb.BinaryToReal(frame_integration_size=self.frame_modulation_size,
                                    bin_dtype=net.bin_dtype)
        cnv_layer.send_command("switch_model lut")
        cnv_layer.send_command("parameter_lock false")
        optimizer.set_variables(cnv_layer.get_parameters(), cnv_layer.get_gradients())
        for epoch in range(epochs):
            started = time.perf_counter()
            loss.clear()
            for step, (x, _) in enumerate(self.batches(), start=1):
                # the preceding layers (already LUT) compute the input
                net.send_command("switch_model lut")
                x = net.real2bin.forward(x, train=False)
                for i in range(index):
                    x = net.net_cnv[i].forward(x, train=False)
                # the dense layer gives the teacher
                cnv_layer.send_command("switch_model dense")
                t = bin2real0.forward(cnv_layer.forward(x, train=False), train=False)
                # the LUT layer learns it
                cnv_layer.send_command("switch_model lut")
                y = bin2real1.forward(cnv_layer.forward(x, train=True), train=True)
                dy = loss.calculate(y, t)
                cnv_layer.backward(bin2real1.backward(dy))
                optimizer.update()
                self.progress(step, f"loss={loss.get():.6f}")
            self.save(name)
            print(f"distillation epoch[{epoch}] : loss={loss.get():f} "
                  f"({time.perf_counter() - started:.1f}s)", flush=True)

    def load(self, name):
        path = self.args.save_path
        return bool(path) and bb.load_networks(path, self.net, name=name)

    def run(self, epochs, distill_epochs, layer_epochs, lut_layers):
        """Dense training, then the LUT replacement of the first ``lut_layers`` layers."""
        net, args = self.net, self.args
        if not self.load("dense"):
            net.send_command("switch_model dense")
            net.send_command("parameter_lock false")
            self.learning("dense", epochs, args.learning_rate)
            self.save_named("dense")
        last = f"cnv{lut_layers - 1}"
        if lut_layers > 0 and not self.load(last):
            for i in range(lut_layers):
                layer_name = f"cnv{i}"
                print(f"----- {layer_name} -----", flush=True)
                if self.load(layer_name):
                    continue
                self.distillation_layer(layer_name, i, distill_epochs)
                net.send_command("switch_model dense")
                net.send_command("parameter_lock true")
                for j in range(i + 1):
                    net.net_cnv[j].send_command("switch_model lut")
                print("after distillation : loss=%f acc=%f" % self.evaluate(), flush=True)
                net.send_command("parameter_lock false")
                for j in range(i):
                    net.net_cnv[j].send_command("parameter_lock true")
                self.learning_layer(layer_name, i, layer_epochs)
                self.save_named(layer_name)
        # BinaryBrain4 saves the networks with the dense / LUT selection as
        # trained: select the LUT version of the replaced layers.
        net.send_command("switch_model dense")
        for j in range(lut_layers):
            net.net_cnv[j].send_command("switch_model lut")
        self.save_named("final")

    def save_named(self, name):
        if self.args.save_path:
            bb.save_networks(self.args.save_path, self.net, name=name)


# ---------------------------------------------------------------------------
# output

def write_pgm(path, image):
    image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (image.shape[1], image.shape[0]))
        f.write(image.tobytes())


def write_view(path, net, x, host_only, count=4):
    """Per sample one row: the source (cropped to the output) and the 11 class maps."""
    y = net.forward(bb.FrameBuffer.from_numpy(np.ascontiguousarray(x[:count]),
                                              host_only=host_only), train=False).to_numpy()
    out = y.shape[-1]
    margin = (x.shape[-1] - out) // 2
    rows = []
    for n in range(min(count, len(x))):
        tiles = [x[n, 0, margin:margin + out, margin:margin + out]] + [y[n, c] for c in range(11)]
        rows.append(np.concatenate([np.pad(t, 1, constant_values=0.5) for t in tiles], axis=1))
    write_pgm(path, np.concatenate(rows, axis=0))


def write_sim_images(path, test_images):
    """RTL simulation images (BinaryBrain4 ``mnist_test_*.ppm``)."""
    os.makedirs(path, exist_ok=True)
    img = (bb.make_image_tile(720 // 28 + 1, 1280 // 28 + 1, iter(test_images)) * 255)
    img = img.astype(np.uint8)
    for w, h in [(160, 120), (640, 480), (1280, 720)]:
        bb.write_ppm(os.path.join(path, f"mnist_test_{w}x{h}.ppm"), img[:, :h, :w])


def write_rtl_files(forward, image, input_path=None, expect_path=None, host_only=False):
    """Writes the input image and the expected output of the RTL simulation of
    the LUT layers (``examples/verilog/mnist_semantic_segmentation`` and
    ``mnist_segmentation_and_classification``). ``forward(x)`` returns the
    LUT layers' output ``[C, h, w]`` (NumPy) of the BIT input ``x``.

    ``image`` (``[H, W]``) is binarized with ``x > 0.5``; the input file has
    one ``$readmemb`` line per row (the rightmost character is x = 0). The
    Verilog keeps the frame size and pads every convolution's input with
    zeros, so only the output pixels whose window lies inside the image are
    compared: the 3x3 windows are centered, so BinaryBrain5's output pixel
    ``i`` (valid convolutions) is the RTL output pixel ``i + (H - h) / 2``.
    The expected file has one ``%b`` line per RTL output pixel (raster order,
    MSB = the last class), ``x`` where the Verilog output is not compared.
    """
    binary = (np.asarray(image) > 0.5).astype(np.float32)
    height, width = binary.shape
    if input_path:
        print(f"write : {input_path}")
        with open(input_path, "w") as f:
            for row in binary:
                f.write("".join("1" if v else "0" for v in row[::-1]) + "\n")
    if not expect_path:
        return
    x = bb.FrameBuffer.from_numpy(binary[np.newaxis, np.newaxis].copy(),
                                  host_only=host_only).astype(bb.DType.BIT)
    y = forward(x)
    classes, h, w = y.shape
    dy, dx = (height - h) // 2, (width - w) // 2
    print(f"write : {expect_path}")
    with open(expect_path, "w") as f:
        for oy in range(height):
            for ox in range(width):
                iy, ix = oy - dy, ox - dx
                if 0 <= iy < h and 0 <= ix < w:
                    f.write("".join("1" if v > 0.5 else "0" for v in y[::-1, iy, ix]) + "\n")
                else:
                    f.write("x" * classes + "\n")


# ---------------------------------------------------------------------------
# command line

def main(name, make_layers, *, margin, noise, epochs, distill_epochs, layer_epochs, doc):
    parser = argparse.ArgumentParser(description=doc.split("\n")[0])
    parser.add_argument("--data-path", default="./data", help="directory containing MNIST/raw")
    parser.add_argument("--save-path", default=os.path.join("./data", name),
                        help="networks of each phase (resumed when present; '' to disable)")
    parser.add_argument("--epochs", type=int, default=epochs, help="dense training epochs")
    parser.add_argument("--distill-epochs", type=int, default=distill_epochs)
    parser.add_argument("--layer-epochs", type=int, default=layer_epochs)
    parser.add_argument("--lut-layers", type=int, default=None,
                        help="replace only the first N layers by LUT (default all)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--frame-modulation-size", type=int, default=3)
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--progress", type=int, default=0, help="print every N steps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true",
                        help="64/32 samples, 1 epoch per phase, LUT for the first 2 layers")
    parser.add_argument("--info", default=None, help="write net.get_info() (LUT version)")
    parser.add_argument("--image", default=None, help="PGM of test sources and class maps")
    parser.add_argument("--verilog", default=None, help="Verilog of the LUT layers")
    parser.add_argument("--sim-images", default=None, help="directory of RTL simulation PPMs")
    parser.add_argument("--rtl-input", default=None,
                        help="RTL simulation input image file (the first test source, $readmemb)")
    parser.add_argument("--rtl-expect", default=None,
                        help="expected RTL output file (BinaryBrain5 outputs of --rtl-input)")
    args = parser.parse_args()
    if args.smoke:
        args.train_samples, args.test_samples = 64, 32
        args.epochs = args.distill_epochs = args.layer_epochs = 1
        if args.lut_layers is None:
            args.lut_layers = 2

    host_only = check_device(args.device)
    print(f"{name} : {bb.get_version_string()} device={args.device} "
          f"{bb.get_device_name(0) if not host_only else ''}", flush=True)
    train_images, train_labels, test_images, test_labels = load_mnist(args.data_path)
    rng = np.random.default_rng(args.seed)
    weight = class_weights(train_images, train_labels)
    train = make_dataset(train_images, train_labels, args.train_samples, margin, weight, rng,
                         noise=noise)
    test = make_dataset(test_images, test_labels, args.test_samples, margin, weight, rng,
                        noise=noise)

    bin_dtype = bb.DType.BIT
    net = SemanticSegmentationNetwork(make_layers(Layers(bin_dtype)),
                                      args.frame_modulation_size, bin_dtype)
    net.bin_dtype = bin_dtype
    net.send_command("switch_model dense")
    net.set_input_shape([1, ROWS * 28, COLS * 28])
    net.set_name(name)
    net.send_command("binary true")
    if args.info:
        net.send_command("switch_model lut")
        with open(args.info, "w") as f:
            f.write(net.get_info())
        net.send_command("switch_model dense")

    lut_layers = net.layers if args.lut_layers is None else min(args.lut_layers, net.layers)
    trainer = Trainer(net, train + test, args, host_only)
    trainer.run(args.epochs, args.distill_epochs, args.layer_epochs, lut_layers)
    print("final : loss=%f acc=%f" % trainer.evaluate(), flush=True)

    if args.image:
        print(f"write : {args.image}")
        write_view(args.image, net, test[0], host_only)
    if args.verilog:
        print(f"write : {args.verilog}")
        with open(args.verilog, "w") as f:
            f.write("`timescale 1ns / 1ps\n\n")
            bb.dump_verilog_lut_cnv_layers(f, "MnistSemanticSegmentation", net.net_cnv)
    if args.sim_images:
        print(f"write : {args.sim_images}")
        write_sim_images(args.sim_images, test_images)
    if args.rtl_input or args.rtl_expect:
        def forward(x):
            return net.net_cnv.forward(x, train=False).astype(bb.DType.FP32).numpy()[0]

        write_rtl_files(forward, test[0][0, 0], args.rtl_input, args.rtl_expect, host_only)
