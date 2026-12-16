# BinaryBrain5 Rust API

## CPU native

```bash
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_tensor
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_lut
```

crate の主要な公開型は `Memory`、`Tensor`、`FrameBuffer`、`DType`、層
（`Layer` と各層）、損失、評価、`OptimizerAdam` である。Python は必要なく、`native_tensor` と
`native_lut` は Rust だけで実行できる。

層は BinaryBrain4 と同じ `Layer` トレイト（`set_input_shape`、
`forward(x, train)`、`backward(dy)`、`visit_parameters`）を実装する。
`Sequential` に並べると forward は順に、backward は逆順に実行される。

```rust
use binarybrain5::{DenseAffine, Layer, OptimizerAdam, ReLU, Sequential};

let mut net = Sequential::from_layers(vec![
    Box::new(DenseAffine::with_output_shape(vec![8])?),
    Box::new(ReLU::new()),
    Box::new(DenseAffine::with_output_shape(vec![2])?),
]);
net.set_input_shape(&[4])?;
let mut optimizer = OptimizerAdam::default();
let output = net.forward(&input, true)?;
net.backward(&output_gradient)?;
optimizer.update(&mut net)?; // 勾配は更新後にクリアされる
```

詳細は [layers.md](layers.md)。CUDA で学習した `DenseAffine` では、
デバイス側のパラメータが正となる。`weights()`・`bias()`・`gradients()` は
デバイスから読み戻した値を返す。

保存・読み込みと Verilog 出力（[fpga.md](fpga.md)）:

```rust
use binarybrain5::{BinaryLut, load_networks, save_networks, verilog};
use std::path::Path;

save_networks(Path::new("runs/lut"), &net, None, 10)?; // runs/lut/<日時>/Sequential.bb_net（save_networks_as でファイル名を指定）
load_networks(Path::new("runs/lut"), &mut net, None)?; // 最新を読む
let text = verilog::make_verilog_lut_layers("MnistLutSimple", &net, "")?;
let lut = BinaryLut::from_layer(&trained_lut_layer)?; // 推論用 LUT に変換
```

蒸留などでモデルを差し替えるときは `Switcher` を使う。コマンドは
`send_command` で下位の層へ伝わる。

```rust
use binarybrain5::{Switcher, send_command};

let mut switcher = Switcher::new();
switcher.insert("dense", Box::new(dense_net));
switcher.insert("lut", Box::new(lut_net));
switcher.switch_model("dense");
send_command(&mut net, "switch_model lut", "all");
send_command(&mut net, "parameter_lock true", "BatchNormalization");
```

MNIST の IDX ファイルは `MnistDataset::from_idx`、gzip 圧縮版は
`MnistDataset::from_gzip_idx` で読み込める。
画像は `f32` の `[0, 1]` に正規化され、`batch` は FrameBuffer とラベルを返す。

## CUDA

CUDA が利用可能な環境では `--features cuda` を指定する。CUDA の有無は
`Memory::is_device_available` と Tensor/FrameBuffer の device API で確認し、
利用できない場合は `MemoryError` として扱う。
