# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""MNIST loading and mini-batch helpers shared by the BinaryBrain5 samples.

The data is read from ``<data_path>/MNIST/raw`` (the torchvision layout).
Missing files are downloaded. Only the Python standard library and NumPy are
required; torchvision is not needed.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np

import binarybrain5 as bb

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        (magic,) = struct.unpack(">I", stream.read(4))
        if magic == 0x00000803:
            count, rows, columns = struct.unpack(">III", stream.read(12))
            return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, rows, columns)
        if magic == 0x00000801:
            (count,) = struct.unpack(">I", stream.read(4))
            return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count)
    raise ValueError(f"unsupported MNIST IDX header in {path}")


def load_mnist(data_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(train_images, train_labels, test_images, test_labels)``.

    Images are float32 ``(N, 1, 28, 28)`` in ``[0, 1]`` (the same values as
    torchvision's ``ToTensor``), labels are integer class indices.
    """
    raw = Path(data_path) / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, filename in MNIST_FILES.items():
        path = raw / filename
        if not path.exists():
            print(f"download: {path}", flush=True)
            urllib.request.urlretrieve(f"{MNIST_URL}/{filename}", path)
        arrays[key] = _read_idx(path)

    def images(values: np.ndarray) -> np.ndarray:
        return (values.astype(np.float32) / 255.0).reshape(len(values), 1, 28, 28)

    return (
        images(arrays["train_images"]),
        arrays["train_labels"].astype(np.int64),
        images(arrays["test_images"]),
        arrays["test_labels"].astype(np.int64),
    )


def batches(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    host_only: bool,
    limit: int | None = None,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[bb.FrameBuffer, bb.FrameBuffer, int]]:
    """Yields ``(x, t, size)`` frame buffers (one-hot targets)."""
    indices = np.arange(len(images))
    if shuffle:
        (rng or np.random.default_rng()).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        x = bb.FrameBuffer.from_numpy(np.ascontiguousarray(images[selected]), host_only=host_only)
        t = bb.FrameBuffer.from_numpy(
            np.eye(10, dtype=np.float32)[labels[selected]], host_only=host_only
        )
        if not host_only:
            x.prefetch_device()
            t.prefetch_device()
        yield x, t, len(selected)


def check_device(device: str) -> bool:
    """Returns ``host_only`` for ``--device``; fails when CUDA is missing."""
    if device == "cpu":
        return True
    probe = bb.FrameBuffer.from_numpy(np.zeros((1, 1), dtype=np.float32), host_only=False)
    if not probe.device_available:
        raise RuntimeError(
            "CUDA is not available: build with `maturin develop --release --features cuda,python` "
            "or use --device cpu"
        )
    return False


def add_common_arguments(parser, *, epochs: int, batch_size: int = 64) -> None:
    parser.add_argument("--data-path", default="./data", help="directory containing MNIST/raw")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--progress", type=int, default=0, help="print every N steps")
    parser.add_argument("--smoke", action="store_true", help="train/evaluate a small subset")
    parser.add_argument("--smoke-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1, help="mini-batch shuffle seed")
    parser.add_argument("--save-path", default=None,
                        help="save the network to SAVE_PATH/<date>/ after every epoch "
                             "(BinaryBrain4 save_networks format)")
    parser.add_argument("--load", action="store_true",
                        help="load the newest network under --save-path before training")


def fit(net, args, dataset=None) -> list[float]:
    """BinaryBrain4 notebook style training loop (softmax cross entropy,
    categorical accuracy, Adam). Returns the test accuracy of every epoch.

    ``dataset(data_path)`` returns ``(train_x, train_t, test_x, test_t)``
    (default: :func:`load_mnist`)."""
    import time

    host_only = check_device(args.device)
    print(f"device={args.device}", flush=True)
    train_x, train_t, test_x, test_t = (dataset or load_mnist)(args.data_path)
    limit = args.smoke_samples if args.smoke else None
    rng = np.random.default_rng(args.seed)

    loss = bb.LossSoftmaxCrossEntropy()
    metrics = bb.MetricsCategoricalAccuracy()
    optimizer = bb.OptimizerAdam(learning_rate=args.learning_rate)
    optimizer.set_variables(net.get_parameters(), net.get_gradients())
    if args.load and args.save_path:
        if bb.load_networks(args.save_path, net):
            print(f"loaded : {bb.get_latest_path(args.save_path)}", flush=True)

    history = []
    for epoch in range(args.epochs):
        started = time.perf_counter()
        loss.clear()
        metrics.clear()
        for step, (x, t, size) in enumerate(
            batches(train_x, train_t, args.batch_size, shuffle=True, host_only=host_only,
                    limit=limit, rng=rng),
            start=1,
        ):
            y = net.forward(x, train=True)
            dy = loss.calculate(y, t, mini_batch_size=size)
            metrics.calculate(y, t)
            net.backward(dy)
            optimizer.update()
            if args.progress and step % args.progress == 0:
                rate = step / (time.perf_counter() - started)
                print(f"  step {step}: loss={loss.get():.4f} acc={metrics.get():.4f} "
                      f"({rate:.2f} it/s)", flush=True)
        train_loss, train_acc = loss.get(), metrics.get()
        train_time = time.perf_counter() - started

        loss.clear()
        metrics.clear()
        for x, t, _ in batches(test_x, test_t, args.batch_size, shuffle=False,
                               host_only=host_only, limit=limit):
            y = net.forward(x, train=False)
            loss.calculate(y, t)
            metrics.calculate(y, t)
        history.append(metrics.get())
        print(f"epoch[{epoch}] : train loss={train_loss:.6f} acc={train_acc:.6f} "
              f"test loss={loss.get():.6f} accuracy={metrics.get():.6f} "
              f"train_time={train_time:.1f}s", flush=True)
        if args.save_path:
            bb.save_networks(args.save_path, net)
    return history


def test_loader(data_path: str | Path, batch_size: int = 64):
    """``(images, labels)`` mini-batches of the MNIST test set, the loader
    form that ``bb.dump_verilog_readmemb_image_classification`` takes."""
    _, _, test_x, test_t = load_mnist(data_path)
    return [(test_x[i : i + batch_size], test_t[i : i + batch_size])
            for i in range(0, len(test_x), batch_size)]
