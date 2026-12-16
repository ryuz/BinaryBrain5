# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""CIFAR-10 loading for the BinaryBrain5 samples.

The data is read from ``<data_path>/cifar-10-binary.tar.gz`` (the binary
version of the dataset, so no pickle is loaded) and downloaded when missing.
Images are float32 ``(N, 3, 32, 32)`` in ``[0, 1]``, the same values as
torchvision's ``CIFAR10`` with ``ToTensor`` that the BinaryBrain4 notebooks use.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CIFAR10_FILE = "cifar-10-binary.tar.gz"
CIFAR10_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
TRAIN_MEMBERS = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
TEST_MEMBERS = ["cifar-10-batches-bin/test_batch.bin"]
RECORD = 1 + 3 * 32 * 32


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records(archive: tarfile.TarFile, members: list[str]) -> tuple[np.ndarray, np.ndarray]:
    raw = b"".join(archive.extractfile(name).read() for name in members)
    data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, RECORD)
    images = (data[:, 1:].astype(np.float32) / 255.0).reshape(-1, 3, 32, 32)
    return images, data[:, 0].astype(np.int64)


def load_cifar10(data_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(train_images, train_labels, test_images, test_labels)``."""
    root = Path(data_path)
    root.mkdir(parents=True, exist_ok=True)
    path = root / CIFAR10_FILE
    if not path.exists():
        print(f"download: {path}", flush=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(CIFAR10_URL, partial)
        partial.rename(path)
    if _md5(path) != CIFAR10_MD5:
        raise ValueError(f"{path}: MD5 mismatch (remove the file to download it again)")
    # Members are read in memory; nothing is extracted to the disk.
    with tarfile.open(path, "r:gz") as archive:
        train_x, train_t = _records(archive, TRAIN_MEMBERS)
        test_x, test_t = _records(archive, TEST_MEMBERS)
    return train_x, train_t, test_x, test_t
