# BinaryBrain5

BinaryBrain5 rebuilds selected BinaryBrain4 concepts in Rust and exposes them to Python through PyO3 and maturin.

## Features

- 32-byte aligned host memory with explicit Host / Device synchronization
- `Tensor` with shape, strides, dtype conversion, and addition
- `FrameBuffer` using CHWN-oriented logical access
- BIT, BINARY, FP16/32/64, and signed/unsigned integer dtypes
- Python bindings and NumPy conversion
- `RealToBinary`, `DifferentiableLut`, and `BinaryToReal`
- Rust/Python `Sequential`, `DenseAffine`, `Convolution2d`, activation, 2D pooling, Reshape, and UpSampling model APIs
- Uncompressed MNIST IDX loader with FrameBuffer batch conversion
- Loss, categorical accuracy, Adam updates, LUT gradients, and straight-through learning
- Optional CUDA FP32 Tensor / FrameBuffer operations and LUT forward/backward kernels

Native Rust usage, design, compatibility, CUDA, samples, and known limitations are
documented under `docs/`.

## Build

CPU tests:

```bash
cargo test --manifest-path BinaryBrain5/Cargo.toml
```

Native Rust examples:

```bash
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_tensor
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_lut
```

CUDA build check:

```bash
cargo check --manifest-path BinaryBrain5/Cargo.toml --features cuda
```

Install the Python extension into the active environment:

```bash
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release
```

CUDA build:

```bash
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release --features cuda
```

## Python example

```python
import numpy as np
from binarybrain5 import Tensor, FrameBuffer

lhs = Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), host_only=True)
rhs = Tensor.from_numpy(np.full((2, 3), 10, dtype=np.float32), host_only=True)
print((lhs + rhs).to_numpy())

frames = FrameBuffer.from_numpy(
    np.arange(6, dtype=np.float32).reshape(3, 2),
    host_only=True,
)
print(frames.to_numpy())
```

NumPy examples:

```bash
python BinaryBrain5/examples/numpy_operations.py
```

CPU MNIST dense training:

```bash
python BinaryBrain5/examples/mnist_dense.py --epochs 1 --train-limit 512 --test-limit 256
```

## BinaryBrain4-compatible MNIST Differentiable LUT training

The example implements the six-stage LUT topology, `AverageLut`, frame
modulation, and `BinaryToReal` from `MnistDifferentiableLutSimple.py`. It
supports CPU smoke tests and CUDA execution when a CUDA-capable wheel and
device are available.

```bash
python BinaryBrain5/examples/mnist_differentiable_lut.py \
  --epochs 1 --batch-size 64 --smoke --smoke-samples 128
```
