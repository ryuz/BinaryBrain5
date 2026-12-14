# BinaryBrain5

BinaryBrain5 は BinaryBrain4 の設計を Rust と PyO3 を使って再構築するための実装です。

## 主な機能

- 32 バイト境界の Host メモリと明示的な Host / Device 同期
- `Tensor` の形状、ストライド、型別変換、加算
- BinaryBrain 互換の CHWN 相当の論理配置を持つ `FrameBuffer`
- BIT、BINARY、FP16/32/64、符号付き/符号なし整数データ型
- PyO3 / maturin による Python バインディングと NumPy 変換
- `RealToBinary`、`DifferentiableLut`、`BinaryToReal`
- `Sequential`、DenseAffine、Convolution2d、活性化、2D pooling、Reshape、UpSampling の Rust/Python モデル API
- 非圧縮 MNIST IDX データローダと FrameBuffer batch 変換
- 損失、正解率、Adam 更新、LUT 勾配と straight-through 学習
- CUDA feature による FP32 Tensor / FrameBuffer 加算と LUT forward/backward

Rust native の利用例、設計、互換性、CUDA、サンプル、既知の制約は
`docs/` にまとめています。

## ビルド

CPU ビルドとテスト:

```bash
cargo test --manifest-path BinaryBrain5/Cargo.toml
```

Rust native の例:

```bash
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_tensor
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_lut
```

CUDA ビルド確認:

```bash
cargo check --manifest-path BinaryBrain5/Cargo.toml --features cuda
```

Python 拡張を開発環境へ導入:

```bash
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release
```

CUDA 版:

```bash
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release --features cuda
```

## Python の基本例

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

NumPy 操作の完全な例:

```bash
python BinaryBrain5/examples/numpy_operations.py
```

CPU MNIST Dense 学習:

```bash
python BinaryBrain5/examples/mnist_dense.py --epochs 1 --train-limit 512 --test-limit 256
```

## BinaryBrain4 相当 MNIST Differentiable LUT 学習

`MnistDifferentiableLutSimple.py` 相当の 6-bit LUT 構成、AverageLut、
frame modulation、BinaryToReal を実装しています。CPU で smoke test を実行でき、
CUDA 対応 wheel と GPU がある場合は同じコードで GPU 実行できます。

```bash
python BinaryBrain5/examples/mnist_differentiable_lut.py \
  --epochs 1 --batch-size 64 --smoke --smoke-samples 128
```

CUDA を必須にする場合は `--require-cuda` を指定します。

torchvision と DataLoader を使うVer4風の独立サンプルもあります。

```bash
python BinaryBrain5/examples/mnist_differentiable_lut_torchvision.py \
  --epochs 4 --batch-size 64 --workers 2 --require-cuda
```

このサンプルはPyTorchのCUDAメモリを使用せず、torchvisionをデータセット取得と
DataLoaderにのみ使用します。

## MNIST CNN 学習

`Convolution2d`、ReLU、MaxPooling、Reshape、Dense を組み合わせた CUDA 対応の
CNN サンプルです。

```bash
python BinaryBrain5/examples/mnist_differentiable_lut_cnn.py \
  --epochs 1 --batch-size 64 --workers 2 --require-cuda
```
