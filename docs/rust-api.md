# BinaryBrain5 Rust API

## CPU native

```bash
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_tensor
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_lut
```

crate の主要な公開型は `Memory`、`Tensor`、`FrameBuffer`、`DType`、LUT
演算子、損失、評価、Adam である。Python は必要なく、`native_tensor` と
`native_lut` は Rust だけで実行できる。

モデルを連結する場合は `Sequential` に layer を追加し、`forward` と
`backward` を呼び出す。backward は追加順の逆順で実行される。

```rust
use binarybrain5::{FrameBuffer, Sequential};

let mut model = Sequential::new();
model.add_dense(4, 8, Some(1))?;
model.add_relu();
model.add_dense(8, 2, Some(2))?;
let output = model.forward(&input)?;
model.zero_grad();
let input_gradient = model.backward(&output_gradient)?;
model.step_adam(0.001, 0.9, 0.999)?; // または SGD: model.step(0.001)?;
```

CUDA で学習した層では、デバイス側のパラメータが正となる。
`DenseAffine` / `Convolution2d` の `weights()`・`bias()`・`gradients()` は
デバイスから読み戻した値を `Result<Vec<f32>, ModelError>` で返す。

MNIST の IDX ファイルは `MnistDataset::from_idx`、gzip 圧縮版は
`MnistDataset::from_gzip_idx` で読み込める。
画像は `f32` の `[0, 1]` に正規化され、`batch` は FrameBuffer とラベルを返す。

## CUDA

CUDA が利用可能な環境では `--features cuda` を指定する。CUDA の有無は
`Memory::is_device_available` と Tensor/FrameBuffer の device API で確認し、
利用できない場合は `MemoryError` として扱う。
