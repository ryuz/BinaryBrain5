# BinaryBrain5 サンプル

| サンプル | 内容 | BinaryBrain4 の対応サンプル |
|---|---|---|
| `examples/mnist_lut_cnn.py` | LUT-Network CNN（全層 LUT）。`--variant script` で `.py` 版のネット（AverageLut の代わりに DifferentiableLut） | `samples/python/mnist/MnistDifferentiableLutCnn.ipynb`、`MnistDifferentiableLutCnn.py` |
| `examples/mnist_differentiable_lut_simple.py` | LUT-Network MLP（全層 LUT） | `samples/python/mnist/MnistDifferentiableLutSimple.py`、`MnistDifferentiableLutSimple.ipynb`（後半の接続・LUT テーブルの確認は `get_connection_list()` 等で同様に可能） |
| `examples/verilog/mnist_lut_simple/` | LUT-MLP の Verilog を RTL シミュレーション（Verilator、Icarus Verilog、xsim）し、BinaryBrain5 の推論とビット単位で照合する（[fpga.md](fpga.md)） | `samples/verilog/mnist/tb_mnist_lut_simple` |
| `examples/verilog/mnist_lut_cnn/` | LUT-CNN の 3 つの畳み込みブロックの Verilog を RTL シミュレーションし、BinaryBrain5 の推論と画素ごとに照合する（jelly サブモジュールを使う） | `samples/verilog/mnist/tb_mnist_lut_cnn` |
| `examples/verilog/mnist_semantic_segmentation/` | セマンティックセグメンテーションの Verilog を RTL シミュレーションし、BinaryBrain5 の推論と画素ごとに照合する | `samples/verilog/mnist/tb_mnist_semantic_segmentation` |
| `examples/verilog/mnist_segmentation_and_classification/` | セグメンテーションと分類の Verilog を RTL シミュレーションし、BinaryBrain5 の推論と画素ごとに照合する | `samples/verilog/mnist/tb_mnist_segmentation_and_classification` |
| `examples/mnist_dense.py` | FP32 MLP | `samples/python/mnist/MnistDenseAffine.ipynb` |
| `examples/mnist_stochastic_lut_cnn.py` | 確率的 LUT-CNN（非 2 値 DifferentiableLut + StochasticMaxPooling + Reduce）。学習後に BinaryLut（BIT 型）へ変換して評価 | `samples/python/mnist/MnistStochasticLutCnn.ipynb` |
| `examples/mnist_differentiable_lut_hls.py` | HLS 向け LUT-MLP（Binarize + DifferentiableLut 3 層 + DepthwiseDenseAffineQuantize）。学習後に HLS ソースとテストベンチ用データを出力 | `samples/python/mnist/MnistDifferentiableLutHls.ipynb` |
| `examples/mnist_dense_cnn.py` | FP32 CNN（DenseAffine を Convolution2d で畳み込み） | `samples/cpp/mnist/MnistDenseCnn.cpp`（DenseAffine + BatchNormalization + ReLU） |
| `examples/mnist_differentiable_lut4_simple.py` | 4 入力 LUT（`N=4`）の LUT-MLP（Tang Nano 4K 向け）。学習後に Verilog と第 1 層の接続・W・LUT テーブルを出力 | `samples/python/mnist/MnistDifferentiableLut4Simple.py`、`MnistDifferentiableLut4Simple.ipynb`（ノートブック版は `--frame-modulation-size 15`） |
| `examples/mnist_lut_mobilenet.py` | MobileNet 型 LUT-CNN（pointwise・depthwise・pointwise の LUT 畳み込み） | `samples/python/mnist/MnistDifferentiableLutCnnMobileNet.ipynb` |
| `examples/mnist_ae_lut_cnn.py` | LUT-CNN のオートエンコーダ（LossMeanSquaredError で入力を再構成）。`--image FILE` で入力と再構成画像を PGM に出力 | `samples/python/mnist/MnistAeDifferentiableLutCnn.ipynb` |
| `examples/mnist_semantic_segmentation_simple.py` | セマンティックセグメンテーション（3×3 枚の数字の 84×84 画像から中央 28×28 の画素ごとに 11 クラス）。30 層の Switcher（2 値化 DenseAffine と LUT）で、Dense 学習のあと 1 層ずつ LUT に蒸留・学習する。各段階を `--save-path` に保存し、再実行時は続きから | `samples/python/mnist/MnistSemanticSegmentationSimple.ipynb` |
| `examples/mnist_semantic_segmentation.py` | 同上の非 Simple 版（31 層、LUT 側は MobileNet 型ブロック、ノイズなし、出力 26×26） | `samples/python/mnist/MnistSemanticSegmentation.ipynb` |
| `examples/mnist_segmentation_and_classification.py` | セグメンテーションと分類の 2 出力（画素ごとの数字クラスと数字領域）。29 層の共有畳み込みと 2 つの 1×1 ヘッド。共有層・ヘッドを順に LUT に蒸留・学習 | `samples/python/mnist/MnistSegmentationAndClassification.ipynb` |
| `examples/mnist_segmentation.py` | セグメンテーションサンプル共通のデータ生成・ネットワーク・学習段階・画像出力 | — |
| `examples/mnist_iir_segmentation.py` | 再帰型（IIR）ミップマップネットワークのセグメンテーション（2×2 枚の数字の 64×64 画像の画素ごとに 11 クラス）。状態をミップマップに持ち、同じ 2 つのネットワークを毎ループ使い回すので、学習は BPTT になる。ノートブックの backward の勾配の欠落（level 0 の上書き）を修正済みで、`--ver4-backward` で元の backward も選べる | `tests/python/mnist/MnistIirSegmentation.ipynb`（[解説記事](https://blog.rtc-lab.com/entry/2021/08/12/120436)） |
| `examples/cifar10_lut_cnn.py` | CIFAR-10 LUT-Network CNN（RealToBinary の時間・深さ方向変調 7・15、DifferentiableLutBlock）。`--verilog` で Cnv0〜2 を出力 | `samples/python/cifar10/Cifar10DifferentiableLutCnn.ipynb` |
| `examples/cifar10_dense_cnn.py` | CIFAR-10 の DenseAffine CNN。FP32 と、BIT 型 2 値化（`ReLU(bin_dtype=BIT)`）の時間・深さ方向変調の 8 パターン（`--pattern`） | `samples/python/cifar10/Cifar10DenseCnn.ipynb` |
| `examples/cifar10_data.py` | CIFAR-10（バイナリ版、MD5 検査）の読み込み。torchvision の `ToTensor` と同じ値 | — |
| `examples/lut_cnn_model.py` | LUT-CNN のネットワーク定義（ノートブックと同一） | — |
| `examples/mnist_data.py` | MNIST の読み込み・ミニバッチ・学習ループ（各サンプル共通） | — |
| `examples/mnist_lut_cnn.rs` | LUT-CNN の Rust native 版（`--profile` で層別時間） | — |
| `examples/native_lut.rs` | Rust native の最小 LUT ネットワーク（1 ステップ学習） | — |
| `examples/native_tensor.rs` | Rust native の Tensor と FrameBuffer | — |
| `examples/numpy_operations.py` | NumPy と Tensor/FrameBuffer の変換・加算 | — |
| `examples/lut_bench.rs` | LUT 層の CPU マイクロベンチマーク | — |
| `examples/binarybrain_system.py` | バージョン・GPU 情報・デバイス選択・ホスト専用モード | `samples/python/introduction/binarybrain_system.ipynb` |
| `examples/framebuffer.ipynb` | FrameBuffer の対話的確認 | — |

`samples/python/introduction/google_colab.ipynb`（Google Colab での `pip install
binarybrain`）は BinaryBrain5 が PyPI に無いため対応しない。後半の GPU 情報表示は
`binarybrain_system.py` と同じ呼び出しで動く。

Python サンプルは共通のオプションを持つ。

| オプション | 意味 |
|---|---|
| `--data-path` | `MNIST/raw`・`cifar-10-binary.tar.gz` を置くディレクトリ（無ければダウンロード）。既定 `./data` |
| `--device cuda\|cpu` | 実行デバイス。既定 `cuda` |
| `--epochs`、`--batch-size`、`--learning-rate` | 学習設定。既定値は対応する BinaryBrain4 サンプルと同じ |
| `--smoke`、`--smoke-samples` | 少数データでの動作確認 |
| `--progress N` | N ステップごとに途中経過を表示 |
| `--save-path DIR`、`--load` | 各エポックの終わりに `DIR/<日時>/` へ保存（BinaryBrain4 の `save_networks` 形式）。`--load` は学習前に最新を読む |
| `--epochs`、`--distill-epochs`、`--layer-epochs`、`--lut-layers`（セグメンテーション。分類付きは `--post-distill-epochs`、`--post-epochs` も） | Dense 学習・層ごとの蒸留・層ごとの学習のエポック数と、LUT に置き換える層数。既定値は BinaryBrain4 と同じだが非常に長い（Simple 版で約 1 日） |
| `--verilog FILE`（LUT 層のサンプル） | 学習後に Verilog を出力。`mnist_differentiable_lut_simple.py` は `--readmemb FILE` で RTL シミュレーション用データを、`--rtl-expect FILE` で照合用の期待出力も出力。LUT-CNN とセグメンテーションのサンプルは `--rtl-input FILE` / `--rtl-expect FILE` でテスト画像と期待出力を出力（[fpga.md](fpga.md)） |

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

| `mnist_differentiable_lut4_simple.py`（ミニバッチ 64、`N=4`） | 8 | 0.731, 0.758, 0.756, 0.783, 0.770, 0.756, 0.771, 0.762 | 0.781, 0.723, 0.751, 0.742, 0.786, 0.739, 0.799, 0.774 | 1.0 s / 2.0〜2.6 s |
| `mnist_lut_mobilenet.py`（ミニバッチ 64） | 4 | 0.906, 0.855, 0.910, 0.929 | 0.893, 0.896（2 エポック） | 180 s / 515 s |
| `mnist_ae_lut_cnn.py`（ミニバッチ 32、テスト MSE） | 4 | 0.114, 0.048, 0.071, 0.110 | 0.114, 0.036（2 エポック）。記録は 0.0154, 0.0114, 0.0095, 0.0079 | 147 s / 570 s |

### セマンティックセグメンテーション（Simple 版、短縮スケジュール）

`mnist_semantic_segmentation_simple.py --epochs 16 --distill-epochs 1 --layer-epochs 1`
（既定は 128 / 8 / 16 で約 1 日）。学習 4096 枚、テスト 128 枚、ミニバッチ 32。
精度はテスト画像の画素ごとの 11 クラス正解率。

| 段階 | BinaryBrain5 | 時間 B5 / B4 |
|---|---|---|
| Dense 学習 | 0.544（1 エポック）→ 0.873（16 エポック） | 78 s / 約 116 s（1 エポック。速度は 1.64 / 1.10 it/s） |
| 1 層ずつ LUT に置換（cnv0〜cnv28） | 各層の学習後 0.83〜0.88 を維持（cnv28 後 0.858） | 層あたり 蒸留 15〜60 s + 学習 50〜85 s。最終層の蒸留・学習は 62 s / 100 s |
| 最終層 cnv29（11 クラス出力）を LUT に置換 | 蒸留後 0.857 → 学習後 0.566 | — |

最終層の LUT 学習で精度が下がるのは BinaryBrain4 でも同じ。cnv28 の保存状態から
同じ手順を両方で実行すると、どちらも蒸留後は 0.83〜0.85 になる。ところが学習を
始めると 0.2〜0.66 の間を振動する（BinaryBrain4 の 1 エポック後は 0.650、
BinaryBrain5 は 0.396）。BinaryBrain5 で 6 エポック続けても 0.37〜0.57 のままだった。
最終層の出力は 3 フレームの 2 値の平均で 4 値しかとらない。そのため softmax
交差エントロピーの勾配では安定しないと考えられる。実用上は、最終層を
Dense のまま残す `--lut-layers 29` を使うのがよい。

精度はどのサンプルも BinaryBrain4 と同水準。LUT ネットワークのエポックごとの
ばらつきは、当時の Python 既定の `momentum=0.0` で推論用 BN 統計が最後のミニバッチ
だけで決まるためで、BinaryBrain4 でも同じように揺れる（以下の記録はこの既定値での
もの。既定値は binarybrain4-issues.md の 9 を直して 0.9 にした）。

### CIFAR-10（ミニバッチ 32、8 エポック）

BinaryBrain4 のノートブックには結果が記録されていないため、同じネットワーク
定義・同じデータ読み込みで BinaryBrain4 を実行して比較した（エポック数は短縮）。

| サンプル | BinaryBrain5 テスト精度（各エポック） | BinaryBrain4 テスト精度 | 1 エポックの学習時間 B5 / B4 |
|---|---|---|---|
| `cifar10_lut_cnn.py` | 0.283, 0.309, 0.366, 0.373, 0.371, 0.382, 0.322, 0.424 | 0.293（1 エポック） | 558 s / 1190 s |
| `cifar10_dense_cnn.py` real | 0.700, 0.740, 0.783, 0.795, 0.800, 0.786, 0.816, 0.804 | 0.696, 0.732 | 6.6 s / 24.6〜29.1 s |
| 〃 frame=1 | 0.258 → 0.451 | — | 6.7 s / — |
| 〃 frame=3 | 0.332 → 0.501 | — | 16.7 s / — |
| 〃 frame=7 | 0.388, 0.444, … → 0.586 | 0.386, 0.436 | 37.6 s / 71 s |
| 〃 frame=15 | 0.354 → 0.625 | — | 79.8 s / — |
| 〃 depth=3 | 0.289 → 0.475 | — | 7.2 s / — |
| 〃 depth=7 | 0.285 → 0.530 | — | 8.1 s / — |
| 〃 depth=15 | 0.301, 0.381, … → 0.550 | 0.297, 0.388 | 9.7 s / 37 s |

精度は比較したエポックで BinaryBrain4 と同水準。深さ方向変調は入力チャネルを
増やすだけなので、frame=15 の 1/8 の時間で 0.550 に達する（BinaryBrain4 の
ノートブックの `depth=` パターンは深さ方向変調を使っていない。
[binarybrain4-issues.md](binarybrain4-issues.md) の 23）。`cifar10_lut_cnn.py`
の `--verilog` 出力は 55 モジュール（約 17 MB）。

### 速度

速度はすべてのサンプルで BinaryBrain4 を上回る。ウォームアップ 5 ステップを
除いた定常速度（ミニバッチ 64、Python から実行）は次の通り。BinaryBrain4 は
同じネットワークを同じ方法で測定した値。

| サンプル | BinaryBrain5 | BinaryBrain4 |
|---|---|---|
| `mnist_dense_cnn.py` | 290 it/s | 167〜183 it/s |
| `mnist_differentiable_lut_simple.py` | 558 it/s | 328 it/s |
| `mnist_dense.py` | 2088 it/s | 177 it/s |
| `mnist_lut_cnn.py` | 17.5 it/s（BIT 型、乱数入力。以前の実データ計測は 11.7 it/s） | 4.27 it/s |
| `cifar10_lut_cnn.py`（ミニバッチ 32、乱数入力） | 2.99 it/s | 1.33 it/s |
| `cifar10_dense_cnn.py` real / frame=7 / depth=15（ミニバッチ 32、乱数入力） | 259 / 44 / 176 it/s | 61 / 22 / 38 it/s |
| `mnist_stochastic_lut_cnn.py`（ミニバッチ 32） | 115 it/s | 17.1 it/s |

`mnist_differentiable_lut4_simple.py` と `mnist_lut_mobilenet.py` は、同じ
パラメータから出力した Verilog・接続リスト・LUT テーブル・保存データが
BinaryBrain4 とバイト単位で一致する。

`mnist_ae_lut_cnn.py` は同じパラメータからの出力（CPU）と損失が BinaryBrain4
と一致する（1 ステップ目の出力差 6e-8）。学習は 2 値化の境界にある値が
更新ごとに反転して軌跡が分かれるため、エポックごとのテスト MSE は大きく揺れ、
同じ設定の BinaryBrain4 でも 0.114 → 0.036 と記録値（0.0154 → 0.0079）には
届かない（記録はノートブック作成時の別の実行）。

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
