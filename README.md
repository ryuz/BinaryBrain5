# BinaryBrain5

BinaryBrain5 は BinaryBrain4 の設計を Rust と PyO3 を使って再構築するための実装です。

## 主な機能

- 32 バイト境界の Host メモリと明示的な Host / Device 同期
- `Tensor` の形状、ストライド、型別変換、加算
- BinaryBrain 互換の CHWN 相当の論理配置を持つ `FrameBuffer`
- BIT、BINARY、FP16/32/64、符号付き/符号なし整数データ型
- PyO3 / maturin による Python バインディングと NumPy 変換
- BinaryBrain4 互換の層 API（[docs/layers.md](docs/layers.md)）
  - LUT ネットワーク: `DifferentiableLut`（BN・2 値化）、`AverageLut`、
    `RealToBinary`、`BinaryToReal`（BinaryBrain4 と同じ数値仕様）
  - 汎用: `Sequential`、`Convolution2d`（任意のサブネットワークをフィルタに
    できるコンテナ）、`MaxPooling`、`OptimizerAdam`
  - FP32: `DenseAffine`、`BatchNormalization`、`ReLU`、`Binarize`、`HardTanh`、
    `Sigmoid`、`Softmax`、`AveragePooling`、`UpSampling`、`Reshape`
- BinaryBrain4 互換の保存・読み込み（`.bb_net`）、`BinaryLut`、Verilog 出力
  （[docs/fpga.md](docs/fpga.md)。出力は BinaryBrain4 と同一）
- 損失（Softmax Cross Entropy）と評価（Categorical Accuracy）
- MNIST IDX データローダ
- CUDA feature による GPU 実行（全 LUT 層、DenseAffine、BatchNormalization、
  ReLU、Binarize、HardTanh、損失、評価）

Rust native の利用例、設計、互換性、CUDA、サンプル、既知の制約、
BinaryBrain4 の不具合一覧（[docs/binarybrain4-issues.md](docs/binarybrain4-issues.md)）は
`docs/` にまとめています。

## ビルド

feature は `cuda`（CUDA カーネル。ビルドに CUDA Toolkit が必要）と `python`（PyO3 の Python
拡張。maturin は `--features` を指定しなければ自動で有効にする）の 2 つで、既定はどちらも無効
（CPU のみの Rust ライブラリ）。maturin で `--features` を指定するときは `python` も並べる。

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
maturin develop --manifest-path BinaryBrain5/Cargo.toml --release --features cuda,python
```

GPU で DenseAffine を使うには cuBLAS が要る。CUDA Toolkit が無い環境では
`pip install nvidia-cublas`（パッケージとして配布するときは `binarybrain5[cuda]` の依存）で入れる。
見つからない場合、DenseAffine だけ CPU で計算する（[docs/cuda.md](docs/cuda.md)）。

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

## MNIST サンプル

BinaryBrain4 のサンプルと同じネットワーク・設定の学習例です
（詳細と結果は [docs/samples.md](docs/samples.md)）。

```bash
python BinaryBrain5/examples/mnist_lut_cnn.py --data-path ./data                  # LUT-CNN
python BinaryBrain5/examples/mnist_differentiable_lut_simple.py --data-path ./data # LUT-MLP
python BinaryBrain5/examples/mnist_dense.py --data-path ./data                    # FP32 MLP
python BinaryBrain5/examples/mnist_dense_cnn.py --data-path ./data                # FP32 CNN
```

`--device cpu` で CPU 実行、`--smoke` で少数データの動作確認になります。

BinaryBrain4 のコードは `import binarybrain5 as bb` に置き換えるだけで動く
ように、クラス名と引数を BinaryBrain4 に合わせています。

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

## ライセンス

Copyright (C) 2018-2026 by Ryuji Fuchikami

BinaryBrain5 は次のデュアルライセンスで提供しています。

- [PolyForm Small Business License 1.0.0](LICENSE.md): 個人と小規模事業者が無償で利用できます
  （従業員と業務委託者が合わせて 100 人未満、かつ前年度の総収入が 1,000,000 米ドル未満）。
- 商用ライセンス: 上の条件に当たらない企業・組織向けです。
  [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) を参照してください。

バイナリに含まれる第三者のソフトウェアのライセンスは
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) にまとめています。
