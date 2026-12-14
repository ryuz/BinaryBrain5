# BinaryBrain5

BinaryBrain5 は BinaryBrain4 の設計を Rust と PyO3 を使って再構築するための実装です。

## 主な機能

- 32 バイト境界の Host メモリと明示的な Host / Device 同期
- `Tensor` の形状、ストライド、型別変換、加算
- BinaryBrain 互換の CHWN 相当の論理配置を持つ `FrameBuffer`
- BIT、BINARY、FP16/32/64、符号付き/符号なし整数データ型
- PyO3 / maturin による Python バインディングと NumPy 変換
- `RealToBinary`、`DifferentiableLut`、`BinaryToReal`
- `DenseAffine`、Convolution2d、活性化、2D pooling、Reshape、UpSampling の Rust/Python モデル API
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

## MNIST LUT 学習

CUDA 拡張と CUDA デバイスが必要です。torchvision が利用できる場合はそれを優先し、
利用できない場合は IDX ファイルのダウンロード・キャッシュへフォールバックします。

```bash
python BinaryBrain5/examples/mnist_differentiable_lut.py \
  --epochs 4 --batch-size 64 --smoke-samples 128 --smoke
```
