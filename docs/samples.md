# BinaryBrain5 サンプル

| サンプル | 内容 |
|---|---|
| `examples/native_tensor.rs` | Rust native の Tensor と FrameBuffer |
| `examples/native_lut.rs` | Rust native の二値化・LUT・復元 |
| `examples/numpy_operations.py` | NumPy と Tensor/FrameBuffer の変換・加算 |
| `examples/mnist_dense.py` | CPU の MNIST Dense 学習 |
| `examples/mnist_differentiable_lut.py` | BinaryBrain4 相当 MNIST LUT 学習 |
| `examples/framebuffer.ipynb` | FrameBuffer の対話的確認 |

BinaryBrain4 の C++/Python サンプルのうち、Dense、CNN、Diabetes、CIFAR10、
Verilog 出力は対応するモデル層の実装後に追加する。
## CPU MNIST Dense

`mnist_dense.py` は MNIST gzip IDX ファイルをダウンロードし、Rust の
`MnistDataset` を経由して小さな `Sequential` を Adam で学習する。
デフォルトのデータ数は短時間で試せる設定になっている。

```bash
python BinaryBrain5/examples/mnist_dense.py \
  --epochs 1 --train-limit 512 --test-limit 256
```

## BinaryBrain4 相当 MNIST Differentiable LUT

`mnist_differentiable_lut.py` は BinaryBrain4 の
`MnistDifferentiableLutSimple.py` に合わせた 6 段 LUT 学習例である。
CPU smoke test と CUDA 実行の両方に対応する。
起動時に `device_available` を表示する。`true` なら CUDA device memory が
確保可能で、DifferentiableLut の forward/backward は CUDA kernel 経路を使用する。
量子化、AverageLut、Loss、Metrics は現在 CPU 経路であるため、GPU 使用率は
小さい smoke test では瞬間的にしか上がらない。
