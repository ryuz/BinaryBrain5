# BinaryBrain5 設計

## レイヤ構成

```text
Python API / examples
        ↓
layers (Layer トレイト・コンテナ・LUT 層・Adam) / models (FP32 層) / losses / metrics
        ↓
FrameBuffer / Tensor / dtype
        ↓
Memory synchronization / CUDA backend
        ↓
Host allocation / CUDA Runtime
```

`Memory` は host/device の同期と guard を担当し、Tensor や演算子から CUDA
Runtime API を直接呼び出さない。`FrameBuffer` は Tensor の storage を利用し、
CHWN 相当の論理アクセス、frame stride、BIT/BINARY packing を一元管理する。

現在の Rust モジュールは責務ごとのディレクトリに整理している。

- `src/memory/`: CPU/GPU メモリと同期
- `src/tensor/`: Tensor、FrameBuffer、dtype storage
- `src/layers/`: `Layer` トレイト（BinaryBrain4 の `Model` に相当）、
  `Sequential`、`Convolution2d`、`MaxPooling`、LUT 層、`OptimizerAdam`
  （[layers.md](layers.md)）
- `src/models/`: FP32 層（DenseAffine、ReLU など）。`Layer` を実装する
- `src/losses/`: 損失（互換の `loss` モジュールも維持）
- `src/metrics/`: 評価指標
- `src/cuda/`: CUDA 境界（Runtime とカーネルラッパー。`extern "C"` はここだけ）
- `cuda/`: CUDA カーネル本体（`.cu`）
- `src/python.rs`, `src/python/`: PyO3 の薄い adapter（層は `src/python/layers.rs`）

## 互換性

決定的な CPU 演算は BinaryBrain4 と一致させる。乱数初期化、GPU の並列
reduction、浮動小数点演算順序には許容差を定義する。未実装機能は成功形の
ダミーを返さず、明示的なエラーとして追加する。
