# BinaryBrain5

BinaryBrain5 rebuilds selected BinaryBrain4 concepts in Rust and exposes them to Python through PyO3 and maturin.

## Features

- 32-byte aligned host memory with explicit Host / Device synchronization
- `Tensor` with shape, strides, dtype conversion, and addition
- `FrameBuffer` using CHWN-oriented logical access
- BIT, BINARY, FP16/32/64, and signed/unsigned integer dtypes
- Python bindings and NumPy conversion
- BinaryBrain4 compatible layer API (see `docs/layers.md`)
- BinaryBrain4 compatible save/load (`.bb_net`), `BinaryLut` and Verilog export
  (see `docs/fpga.md`; the output is identical to BinaryBrain4's)
  - LUT network: `DifferentiableLut` (BN + binarize), `AverageLut`,
    `RealToBinary`, `BinaryToReal` with BinaryBrain4's numerical semantics
  - Generic: `Sequential`, `Convolution2d` (container taking any sub
    network as filter), `MaxPooling`, `OptimizerAdam`
  - FP32: `DenseAffine`, `ReLU`, `Sigmoid`, `Softmax`, `AveragePooling`,
    `UpSampling`, `Reshape`
- Softmax cross entropy loss and categorical accuracy
- MNIST IDX loader
- Optional CUDA execution (all LUT layers, DenseAffine, ReLU, loss, metrics)

Native Rust usage, design, compatibility, CUDA, samples, and known limitations are
documented under `docs/`.

## Build

Features: `cuda` (CUDA kernels; needs the CUDA Toolkit to build) and `python` (the PyO3
extension; maturin enables it unless `--features` is given). Both are off by default (a CPU-only
Rust library). When passing `--features` to maturin, list `python` too.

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
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release --features cuda,python
```

DenseAffine on the GPU needs cuBLAS. Without the CUDA Toolkit, install it with
`pip install nvidia-cublas` (the `binarybrain5[cuda]` extra of a distributed package). When it is
not found, only DenseAffine runs on the CPU ([docs/cuda.md](docs/cuda.md)).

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

## MNIST samples

The samples use the same networks and settings as the BinaryBrain4 samples
(see `docs/samples.md`).

```bash
python BinaryBrain5/examples/mnist_lut_cnn.py --data-path ./data                  # LUT-CNN
python BinaryBrain5/examples/mnist_differentiable_lut_simple.py --data-path ./data # LUT-MLP
python BinaryBrain5/examples/mnist_dense.py --data-path ./data                    # FP32 MLP
python BinaryBrain5/examples/mnist_dense_cnn.py --data-path ./data                # FP32 CNN
```

Use `--device cpu` for CPU execution and `--smoke` for a quick check.

Class names and arguments follow BinaryBrain4, so BinaryBrain4 code runs
after replacing the import with `import binarybrain5 as bb`.

```python
import binarybrain5 as bb

net = bb.Sequential([
    bb.RealToBinary(frame_modulation_size=15),
    bb.DifferentiableLut([6 * 6 * 64]),
    bb.DifferentiableLut([6 * 64]),
    bb.DifferentiableLut([64]),
    bb.DifferentiableLut([6 * 6 * 10]),
    bb.DifferentiableLut([6 * 10]),
    bb.DifferentiableLut([10]),
    bb.BinaryToReal(frame_integration_size=15),
])
net.set_input_shape([1, 28, 28])

loss = bb.LossSoftmaxCrossEntropy()
optimizer = bb.OptimizerAdam()
optimizer.set_variables(net.get_parameters(), net.get_gradients())

y = net.forward(x_buf, train=True)
net.backward(loss.calculate(y, t_buf))
optimizer.update()
```

## License

Copyright (C) 2018-2026 by Ryuji Fuchikami

BinaryBrain5 is dual-licensed:

- [PolyForm Small Business License 1.0.0](LICENSE.md): free for individuals and small
  businesses (fewer than 100 employees and contractors, and less than 1,000,000 USD
  total revenue in the prior tax year).
- Commercial license: for companies and organizations outside these terms. See
  [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

The licenses of the third-party software included in the binaries are listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
