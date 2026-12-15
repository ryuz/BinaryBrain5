# BinaryBrain5 サンプル

| サンプル | 内容 | BinaryBrain4 の対応サンプル |
|---|---|---|
| `examples/mnist_lut_cnn.py` | LUT-Network CNN（全層 LUT） | `samples/python/mnist/MnistDifferentiableLutCnn.ipynb` |
| `examples/mnist_differentiable_lut_simple.py` | LUT-Network MLP（全層 LUT） | `samples/python/mnist/MnistDifferentiableLutSimple.py` |
| `examples/mnist_dense.py` | FP32 MLP | `samples/python/mnist/MnistDenseAffine.ipynb` |
| `examples/mnist_stochastic_lut_cnn.py` | 確率的 LUT-CNN（非 2 値 DifferentiableLut + StochasticMaxPooling + Reduce）。学習後に BinaryLut（BIT 型）へ変換して評価 | `samples/python/mnist/MnistStochasticLutCnn.ipynb` |
| `examples/mnist_differentiable_lut_hls.py` | HLS 向け LUT-MLP（Binarize + DifferentiableLut 3 層 + DepthwiseDenseAffineQuantize）。学習後に HLS ソースとテストベンチ用データを出力 | `samples/python/mnist/MnistDifferentiableLutHls.ipynb` |
| `examples/mnist_dense_cnn.py` | FP32 CNN（DenseAffine を Convolution2d で畳み込み） | `samples/cpp/mnist/MnistDenseCnn.cpp`（DenseAffine + BatchNormalization + ReLU） |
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
| `--save-path DIR`、`--load` | 各エポックの終わりに `DIR/<日時>/` へ保存（BinaryBrain4 の `save_networks` 形式）。`--load` は学習前に最新を読む |
| `--verilog FILE`（LUT 層のサンプル） | 学習後に Verilog を出力。`mnist_differentiable_lut_simple.py` は `--readmemb FILE` で RTL シミュレーション用データも出力（[fpga.md](fpga.md)） |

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
| `mnist_lut_cnn.py` | 2 | 0.943, 0.938 | 0.948, 0.966, 0.965, 0.971, 0.969, 0.964, 0.970, 0.969（記録） | 80 s（BIT 型。F32 型は 101〜109 s） / 約 219 s |
| `mnist_differentiable_lut_simple.py` | 4 | 0.895, 0.867, 0.892, 0.892 | 0.895, 0.858, 0.890, 0.890 | 1.7〜1.8 s / 5.3 s |
| `mnist_dense.py` | 4 | 0.972, 0.971, 0.976, 0.976 | 0.972, 0.974, 0.976, 0.976 | 0.5〜0.9 s / 5.2 s |
| `mnist_dense_cnn.py` | 4 | 0.989, 0.987, 0.992, 0.993 | 0.987（1 エポック） | 3.3〜3.7 s / 5.1 s |
| `mnist_differentiable_lut_hls.py` | 16 | 0.865 → 0.917（最高 0.925） | 0.871 → 0.930（最高 0.933） | 0.6〜0.7 s / 1.1 s |
| `mnist_stochastic_lut_cnn.py`（ミニバッチ 32） | 4 | 0.931, 0.947, 0.953, 0.957。BinaryLut 変換後 0.939 | 0.705, 0.790, 0.856, 0.852。BinaryLut 変換後 0.806（記録） | 16 s / 約 110 s |

精度はどのサンプルも BinaryBrain4 と同水準。LUT ネットワークのエポックごとの
ばらつきは、Python 既定の `momentum=0.0` で推論用 BN 統計が最後のミニバッチ
だけで決まるためで、BinaryBrain4 でも同じように揺れる。

速度はすべてのサンプルで BinaryBrain4 を上回る。ウォームアップ 5 ステップを
除いた定常速度（ミニバッチ 64、Python から実行）は次の通り。BinaryBrain4 は
同じネットワークを同じ方法で測定した値。

| サンプル | BinaryBrain5 | BinaryBrain4 |
|---|---|---|
| `mnist_dense_cnn.py` | 290 it/s | 167〜183 it/s |
| `mnist_differentiable_lut_simple.py` | 558 it/s | 328 it/s |
| `mnist_dense.py` | 2088 it/s | 177 it/s |
| `mnist_lut_cnn.py` | 11.7 it/s（BIT 型。F32 型は 9.5 it/s） | 4.27 it/s |
| `mnist_stochastic_lut_cnn.py`（ミニバッチ 32） | 115 it/s | 17.1 it/s |

`mnist_differentiable_lut_hls.py` の最終精度の差（約 0.01）は初期値の違いと
エポックごとの揺れ（上記の `momentum=0.0`）の範囲で、同じ初期値から 2 エポック
学習すると損失・精度の経過はほぼ一致する（テスト精度 0.901 と 0.903）。

`mnist_stochastic_lut_cnn.py` の精度が BinaryBrain4 より高いのは、
BinaryBrain4 の GPU 版 backward の不具合（[binarybrain4-issues.md](binarybrain4-issues.md)
の 20・21）のため。同じ初期値から学習すると、BinaryBrain5 は BinaryBrain4 の
CPU 実行と 1 ステップ目の勾配が 1e-9 の差で一致し、GPU 実行とは一致しない（修正した BinaryBrain4 では GPU 実行とも一致する）。

以前は FP32 CNN が約 35 倍、LUT-MLP が約 8 倍遅かった。計測（nsys と層別
タイマー）で判明した原因と対策は次の通り（詳細は [cuda.md](cuda.md)）。

- FP32 CNN: デバイス上の FrameBuffer も host メモリをゼロクリアして確保して
  いた（im2col バッファは数十 MB）。host 側を遅延確保に変更。あわせて
  `DenseAffine` の素朴な CUDA カーネルを cuBLAS SGEMM に置換。
- LUT-MLP: DifferentiableLut がステップごとに host でパターン表・BN 統計・
  backward 係数を計算し転送していた。これらをノード単位の CUDA カーネルに移し、
  W・dW・BN 統計をデバイスに常駐させた。
- 全サンプル共通: エポック末尾の端数ミニバッチのあと、デバイスメモリプールが
  使われないサイズで埋まり、エポックごとに約 15 % 遅くなっていた。プールを
  バイト上限付きの LRU に変更した。
