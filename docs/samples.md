# BinaryBrain5 サンプル

| サンプル | 内容 | BinaryBrain4 の対応サンプル |
|---|---|---|
| `examples/mnist_lut_cnn.py` | LUT-Network CNN（全層 LUT） | `samples/python/mnist/MnistDifferentiableLutCnn.ipynb` |
| `examples/mnist_differentiable_lut_simple.py` | LUT-Network MLP（全層 LUT） | `samples/python/mnist/MnistDifferentiableLutSimple.py` |
| `examples/mnist_dense.py` | FP32 MLP | `samples/python/mnist/MnistDenseAffine.ipynb` |
| `examples/mnist_dense_cnn.py` | FP32 CNN（DenseAffine を Convolution2d で畳み込み） | `samples/cpp/mnist/MnistDenseCnn.cpp`（BatchNormalization なし） |
| `examples/lut_cnn_model.py` | LUT-CNN のネットワーク定義（ノートブックと同一） | — |
| `examples/mnist_data.py` | MNIST の読み込み・ミニバッチ・学習ループ（各サンプル共通） | — |
| `examples/mnist_lut_cnn.rs` | LUT-CNN の Rust native 版（`--profile` で層別時間） | — |
| `examples/native_lut.rs` | Rust native の最小 LUT ネットワーク（1 ステップ学習） | — |
| `examples/native_tensor.rs` | Rust native の Tensor と FrameBuffer | — |
| `examples/numpy_operations.py` | NumPy と Tensor/FrameBuffer の変換・加算 | — |
| `examples/lut_bench.rs` | LUT 層の CPU マイクロベンチマーク | — |
| `examples/framebuffer.ipynb` | FrameBuffer の対話的確認 | — |

Python サンプルは共通のオプションを持つ。

| オプション | 意味 |
|---|---|
| `--data-path` | `MNIST/raw` を含むディレクトリ（無ければダウンロード）。既定 `./data` |
| `--device cuda\|cpu` | 実行デバイス。既定 `cuda` |
| `--epochs`、`--batch-size`、`--learning-rate` | 学習設定。既定値は対応する BinaryBrain4 サンプルと同じ |
| `--smoke`、`--smoke-samples` | 少数データでの動作確認 |
| `--progress N` | N ステップごとに途中経過を表示 |

ネットワークの書き方は BinaryBrain4 と同じで、`import binarybrain as bb` を
`import binarybrain5 as bb` に置き換えたコードになっている（層の仕様は
[layers.md](layers.md)）。

```bash
python BinaryBrain5/examples/mnist_lut_cnn.py --data-path ./data               # GPU
python BinaryBrain5/examples/mnist_lut_cnn.py --data-path ./data --device cpu  # CPU
cargo run --release --features cuda --example mnist_lut_cnn -- --data-path ../data/MNIST/raw
```

## 学習結果（GPU、RTX PRO 2000 Blackwell）

BinaryBrain4（4.3.2、GPU）の値は同じネットワーク・同じデータ読み込みで
測定したもの（LUT-CNN のみノートブックの記録）。ミニバッチは 64。

| サンプル | エポック | BinaryBrain5 テスト精度（各エポック） | BinaryBrain4 テスト精度 | 1 エポックの学習時間 B5 / B4 |
|---|---|---|---|---|
| `mnist_lut_cnn.py` | 8 | 0.947, 0.920, 0.953, 0.960, 0.969, 0.967, 0.964, 0.965 | 0.948, 0.966, 0.965, 0.971, 0.969, 0.964, 0.970, 0.969（記録） | 150〜164 s / 約 219 s |
| `mnist_differentiable_lut_simple.py` | 4 | 0.874, 0.859, 0.885, 0.904 | 0.895, 0.858, 0.890, 0.890 | 41〜43 s / 5.3 s |
| `mnist_dense.py` | 4 | 0.972, 0.973, 0.975, 0.977 | 0.972, 0.974, 0.976, 0.976 | 2.9 s / 5.2 s |
| `mnist_dense_cnn.py` | 4 | 0.988, 0.987, 0.990, 0.990 | （速度のみ測定） | 約 205 s / 約 6 s（158 it/s） |

精度はどのサンプルも BinaryBrain4 と同水準。LUT ネットワークのエポックごとの
ばらつきは、Python 既定の `momentum=0.0` で推論用 BN 統計が最後のミニバッチ
だけで決まるためで、BinaryBrain4 でも同じように揺れる。

速度は、フレーム数が多い LUT-CNN と FP32 MLP では BinaryBrain4 より速いが、
次の 2 つは大きく遅い（[known-issues.md](known-issues.md)）。

- `mnist_differentiable_lut_simple.py`（1 ステップのフレーム数が 960 と少ない）:
  約 8 倍遅い。原因は層ごとの固定オーバーヘッド（host 側の表計算、転送、同期）と推定（未計測）。
- `mnist_dense_cnn.py`: 約 35 倍遅い。原因は `DenseAffine` の CUDA カーネルが素朴な実装であることと推定（未計測）
  （GEMM の最適化なし）。im2col 後の行列積が大きい。
