# 保存・読み込みと FPGA 向け出力

BinaryBrain4 の FPGA 向けの流れ（学習 → 保存 → `BinaryLut` への変換 →
Verilog 出力 → RTL シミュレーション）を BinaryBrain5 でも同じ手順で行える。
保存ファイルと Verilog は BinaryBrain4 と同じ形式・同じ内容になる。

## 保存と読み込み

BinaryBrain4 の `binarybrain.storage` と同じ関数がある。ファイル形式は
BinaryBrain4 の `.bb_net`（`BB_OBJ` オブジェクト形式）。

| Python | Rust | 内容 |
|---|---|---|
| `net.dumps()` / `net.loads(data)` | `dump_layer` / `load_layer` | バイト列への変換と復元。`loads` は残りのバイト列を返す |
| `bb.save_networks(path, net, name=None, *, backups=10)` | `save_networks` | `path/<日時>/<ネット名>.bb_net` に保存（ネット名は BinaryBrain4 と同じく `get_name()`、つまり `set_name` の名前で、無ければ `Sequential`。読み込み時にその名前のファイルが無ければ、以前の BinaryBrain5 が書いた `Sequential.bb_net` を読む）。古い日時ディレクトリは `backups` 個を残して削除（`__no_delete__` を置いたものは残す） |
| `bb.load_networks(path, net, name=None)` | `load_networks` | `name` を省略すると最新の日時ディレクトリから読む。見つからなければ `False` |
| `bb.save_models(path, net)` / `bb.load_models(path, net)` | `save_models` / `load_models` | `path/<ネット名>.bb_net` の読み書き |
| `bb.get_date_string()` / `bb.get_latest_path(path)` | 同名 | 日時文字列（`YYYYMMDD_hhmmss`）と最新ディレクトリ |

```python
import binarybrain5 as bb

bb.save_networks("./runs/lut_simple", net)       # 各エポックの終わりなど
bb.load_networks("./runs/lut_simple", net)       # 最新を読む
```

読み込み先は、保存したときと同じ構成のネットワーク（層の種類・順序・出力
形状が同じ）である必要がある。構成が違うときはエラーになる。

### BinaryBrain4 との互換性

- BinaryBrain4 で保存したファイルを BinaryBrain5 で読める。逆も同じ。
- 対応する層は次の通り。いずれも、BinaryBrain4 のオブジェクトを読み込んで
  書き戻すと、元とバイト単位で同じになることを確認した。
  - `DifferentiableLut`（N=2〜6）、`AverageLut`、`BinaryLut`、`RealToBinary`、
    `BinaryToReal`
  - `BatchNormalization`、`Binarize`、`HardTanh`、`ReLU`、`Sigmoid`、`Softmax`
  - `DenseAffine`、`MaxPooling`、`Convolution2d`、`Sequential`
  - `AveragePooling`、`UpSampling`、`Reshape`
- オブジェクト名の型（`DifferentiableLut6_bit_fp32` と
  `DifferentiableLut6_fp32_fp32` など）は、`bin_dtype` / `fw_dtype` の指定で
  決まる。読み込み時はどちらの型の名前も受け付ける。
- 型の違いで計算結果は変わらない（F32 の 0/1 と BIT は同じ値になる）。
- `Sequential` と `Convolution2d` は、BinaryBrain4 の Python 版の形式で読み書き
  する。
- BinaryBrain4 の `Binarize` の形式には `binary_low` / `binary_high` が含まれ
  ない（[binarybrain4-issues.md](binarybrain4-issues.md) の 2）。互換性を保つため
  BinaryBrain5 も保存しない。`bit` 型の名前（0/1 出力）だけは保存される。
- 次は未対応。
  - `write_layers=True`（層ごとのファイル）
  - `.bin` / `.pickle` 形式
  - `RealToBinary` の値生成器（`framewise` を含む）
  - `BinaryToReal` の深さ方向積分

### 確認した結果

BinaryBrain4 4.3.2 で学習した LUT-MLP（`RealToBinary` → `DifferentiableLut`
×3 → `BinaryToReal`）と LUT-CNN（`Convolution2d` ×3、`MaxPooling`）で次を
確認した。

- BinaryBrain4 のファイルを BinaryBrain5 で読むと、推論出力が完全に一致する。
- BinaryBrain5 で保存したファイルを BinaryBrain4 で読んでも、推論出力が完全に
  一致する。
- `tests/data/` に BinaryBrain4 が書いたファイル（`make_v4_fixtures.py` で生成）
  を置き、Rust テストで読み込み・書き戻し・推論・Verilog を照合している。

## BinaryLut

`BinaryLut` は学習しない推論用の LUT 層で、FPGA の LUT にそのまま対応する
（BinaryBrain4 の `BinaryLutN`）。

```python
blut = bb.BinaryLut.from_sparse_model(net[1])        # DifferentiableLut から生成
lut = bb.BinaryLut([1024], input_shape=[784])         # 形状を指定して作り
lut.import_layer(net[1])                              # 結線とテーブルを取り込む
```

テーブルの作り方は BinaryBrain4 の `GetLutTable` と同じ。

- 入力パターンごとに、BinaryBrain4 の `ForwardNode` で推論値を計算し、`>= 0.5`
  なら 1 とする。
- `DifferentiableLut` では、running 統計による BN を通した 2 値出力になる。
  このとき `rstd = 1/sqrt(running_var + 1e-7)` で、推論と同じ（binarybrain4-issues.md の 11）。
- `AverageLut` では多数決になる。

確認した結果は次の通り。

- BinaryBrain4 と BinaryBrain5 で同じ学習済み層から作ったテーブルは、
  バイト単位で一致する。
- MNIST の LUT-MLP では、`BinaryLut` に置き換えたネットワークの出力が
  `DifferentiableLut` のネットワークと完全に一致する。

forward の入力は `x > 0.5` を 1 とする（BinaryBrain4 の FP32 版は `x != 0`）。
backward は 0 を返す。N は 1〜6 で、CPU と CUDA の両方で動く。

## Verilog 出力

| Python | Rust（`binarybrain5::verilog`） | 内容 |
|---|---|---|
| `bb.make_verilog_lut_layers(name, net, device="")` | `make_verilog_lut_layers` | ネット内の LUT 層をパイプライン化したモジュール |
| `bb.dump_verilog_lut_layers(f, name, net)` / `bb.export_verilog_lut_layers(file, name, net)` | ― | 上の結果をストリームまたはファイルに書く |
| `bb.make_verilog_lut_cnv_layers(name, net, device="")` | `make_verilog_lut_cnv_layers` | `Convolution2d` / `MaxPooling` を AXI4-Stream 画像処理モジュールにする |
| `bb.dump_verilog_lut_cnv_layers(...)` / `bb.export_verilog_lut_cnv_layers(...)` | ― | 同上 |
| `bb.dump_verilog_readmemb_image_classification(f, loader, *, class_digits=8)` | `make_verilog_readmemb_image_classification` | RTL シミュレーション用の `$readmemb` データ（クラス番号 + 画像ビット） |

- `device` の指定と、生成される LUT の形は次の通り。
  - `""`: テーブルを wire として書く。
  - `"RTL"`: `bb_lut` のインスタンスにする。
  - `"7SERIES"` などの Xilinx 系: 6 入力 LUT を `LUT6` プリミティブにする。
- LUT 層の抽出は BinaryBrain4 と同じ。`Sequential` と `Convolution2d` の中まで
  たどり、LUT 層（`DifferentiableLut`、`AverageLut`、`BinaryLut`）を順に並べる。
  ほかの層は無視する。
- 畳み込み出力の扱いも BinaryBrain4 と同じ。
  - 渡したネットの直下にある `Convolution2d` / `MaxPooling` が、1 段ずつの
    ステージになる（入れ子の `Sequential` の中もたどる）。
  - 各畳み込みの中の LUT 層は、サブモジュールになる。
  - `jelly` ライブラリのモジュール（`jelly_img_blk_buffer`、`jelly_axi4s_img`、
    `jelly_img_dnn_maxpol`）を使う。
- 生成される文字列は BinaryBrain4 と完全に一致する。同じ学習済みネットで比べ、
  LUT-MLP（`""`、`"RTL"`、`"7SERIES"`）と LUT-CNN の 2 ブロック（`""`、`"RTL"`）
  が同一だった。

## HLS 出力

| Python | Rust（`binarybrain5::layers::hls`） | 内容 |
|---|---|---|
| `bb.make_hls_lut_layer(name, lut)` | `make_hls_lut_layer` | LUT 層 1 つを C++ 高位合成用の関数にする（LUT ごとの関数と、層全体の `ap_uint<出力数> name(ap_uint<入力数> in_data)`） |
| `bb.dump_hls_lut_layer(f, name, lut)` | ― | 上の結果をストリームに書く |

- `lut` は LUT 層（`DifferentiableLut`、`AverageLut`、`BinaryLut`）。テーブルは
  Verilog 出力と同じ `lut_table`（BinaryBrain4 `GetLutTable`）から作る。
- 生成される文字列は BinaryBrain4 の `binarybrain.hls` と完全に一致する
  （同じパラメータの 3 層で確認）。
- LUT 層には BinaryBrain4 と同じ `get_node_connection_size`、
  `get_lut_table_size`、`get_lut_table`、`get_input_shape`、`get_output_shape`、
  `get_input_node_size`、`get_output_node_size` と、一括取得の
  `get_connection_list`・`get_lut_table_list`（`DifferentiableLut`・`BinaryLut`
  は `set_connection_list` も）がある。`get_lut_table` は呼ぶたびに層全体の
  テーブルを計算するので、全ノードを読むときは `get_lut_table_list` か
  HLS / Verilog 出力の関数を使う方が速い。

## RTL シミュレーション

`examples/verilog/` に、出力した Verilog を RTL シミュレーションで動かし、
BinaryBrain5 の推論とビット単位で照合するサンプルがある。次の 3 つの
シミュレータで同じテストベンチが動く。

- Verilator 5（`--binary --timing`）
- Icarus Verilog
- Vivado xsim

| ファイル | 内容 |
|---|---|
| `examples/verilog/rtl_sim.py` | 3 つのシミュレータを同じ手順で動かす補助モジュール（コンパイル、実行、出力の照合） |
| `examples/verilog/common/bb_lut.v` | `device="RTL"` や Xilinx デバイス向けの出力が使う LUT モジュール |
| `examples/verilog/mnist_lut_simple/` | LUT-MLP（`mnist_differentiable_lut_simple.py`）のテストベンチ `tb_mnist_lut_simple.v` と実行スクリプト `run_sim.py` |
| `examples/verilog/mnist_lut_cnn/` | LUT-CNN（`mnist_lut_cnn.py`）の 3 つの畳み込みブロックのテストベンチ `tb_mnist_lut_cnn.v` と `run_sim.py`（jelly を使う） |
| `examples/verilog/mnist_semantic_segmentation/` | セマンティックセグメンテーション（`mnist_semantic_segmentation_simple.py`、`mnist_semantic_segmentation.py`）のテストベンチと `run_sim.py`（jelly を使う） |
| `examples/verilog/mnist_segmentation_and_classification/` | セグメンテーションと分類（`mnist_segmentation_and_classification.py`）のテストベンチと `run_sim.py`（jelly を使う） |

### LUT-MLP の手順

```bash
cd BinaryBrain5
D=examples/verilog/mnist_lut_simple

# 学習し、Verilog、テストデータ、BinaryBrain5 の期待出力を書き出す
python examples/mnist_differentiable_lut_simple.py --data-path ../data \
    --verilog $D/MnistLutSimple.v --readmemb $D/mnist_test.txt \
    --rtl-expect $D/mnist_test_expect.txt

# シミュレーションして照合する（--simulator を省くと、見つかったものを使う）
python $D/run_sim.py --simulator verilator
```

各ファイルの中身は次のとおり。

- `mnist_test.txt`: テスト画像 1 万枚を `x > 0.5` で 2 値化した `$readmemb`
  データ（ラベル 8 ビット + 784 画素）。
- `mnist_test_expect.txt`: BinaryBrain5 の期待出力。LUT 層を `BinaryLut` に
  変換し、同じ 2 値画像を入力したときの出力ビットを、1 行 1 枚で書く。最上位
  ビットがクラス 9。
- `rtl_output.txt`: テストベンチが同じ形式で書く RTL の出力。

テストベンチは 1 クロックに 1 枚ずつ画像を入れ、各画像の出力ビットを
`rtl_output.txt` に書き、正解率を表示する。正解率は BinaryBrain4 のテストベンチと
同じく、出力が 1 のクラスのうち番号が最も小さいものを予測とみなして数える。
`run_sim.py` は、さらに全画像の出力ビットを `mnist_test_expect.txt` と照合し、
すべて一致しなければ失敗で終わる。

`run_sim.py` のオプションは次のとおり。

- `--data-size N`: シミュレーションする枚数
- `--use-reg 0`: 組み合わせ回路（`USE_REG=0`）にする
- `--work-dir DIR`: 上の 3 つのファイルを別の場所に置いたときの場所

### LUT-CNN の手順

畳み込みのモジュールは jelly ライブラリ（<https://github.com/ryuz/jelly>、
MIT ライセンス）の `jelly_img_blk_buffer` などを使う。jelly は git サブ
モジュールとして、BinaryBrain4 と同じコミット（70f97f69）に固定している。

```bash
cd BinaryBrain5
git submodule update --init          # jelly を取得する（初回のみ）
D=examples/verilog/mnist_lut_cnn

# 学習し、3 つの畳み込みブロックの Verilog、テスト画像、期待出力を書き出す
python examples/mnist_lut_cnn.py --data-path ../data \
    --verilog $D/MnistLutCnn.v --rtl-input $D/cnn_input.txt \
    --rtl-expect $D/cnn_expect.txt

python $D/run_sim.py --simulator verilator
```

- テスト画像（`cnn_input.txt`）は、テスト画像 16 枚を 4×4 に並べ、`x > 0.5` で
  2 値化した 112×112 の画像である。
- テストベンチ（`tb_mnist_lut_cnn.v`）の動作は次のとおり。
  - この画像を AXI4-Stream のフレームとして 3 回送る。
  - `MnistLutCnnCnv0`〜`Cnv2` を BinaryBrain4 の `video_mnist_cnn_core.v` と同じ
    ようにつなぐ。
  - 最初の出力フレーム（28×28 画素、各画素 10 クラスのビット）を
    `rtl_output.txt` に書く。
- `run_sim.py` は、出力を BinaryBrain5 の `Convolution2d` の推論（`cnn_expect.txt`）
  と照合する。照合するのは、28×28 の窓が画像の内側に収まる画素（21×21 画素）
  である。
- 画像の端の画素は照合しない。Verilog は畳み込みのたびにフレームの外側を 0 で
  埋めるので、端の画素は BinaryBrain5 の valid な畳み込みと一致しない。
- RTL と BinaryBrain5 の画素の対応は、次のように決まる。
  - Verilog の窓は `(n - 1) / 2` を中心とする（3×3 も 4×4 も 1）。
  - 2×2 の max pooling は、その画素と 1 つ前の画素をまとめる。
  - そのため、プーリングと揃う窓は 4k + 2 の位置から始まる。
  - BinaryBrain5 は、画像の最初の 2 行・2 列を除いて計算する。その出力画素 `i`
    が RTL の出力画素 `i + 3` にあたる。
  - BinaryBrain5 の `MaxPooling` は出力サイズを切り上げるので、最後の 1 画素は
    窓がはみ出す。これも照合しない。

### セグメンテーションの手順

```bash
D=examples/verilog/mnist_semantic_segmentation
python examples/mnist_semantic_segmentation_simple.py --data-path ../data \
    --verilog $D/MnistSemanticSegmentation.v --rtl-input $D/seg_input.txt \
    --rtl-expect $D/seg_expect.txt
python $D/run_sim.py --simulator verilator

D=examples/verilog/mnist_segmentation_and_classification
python examples/mnist_segmentation_and_classification.py --data-path ../data \
    --verilog $D/MnistSegCls.v --rtl-input $D/segcls_input.txt \
    --rtl-expect $D/segcls_expect.txt
python $D/run_sim.py --simulator verilator
```

- `mnist_semantic_segmentation.py`（非 Simple 版）も、同じオプションと同じ
  テストベンチで動く。
- Verilog に出力されるのは LUT 層だけである。全層を LUT に置き換えたネットワーク
  （`--lut-layers` を省いた既定）で書き出す。
- テスト画像は、最初のテスト入力（84×84）を `x > 0.5` で 2 値化したものである。
- テストベンチの構成は BinaryBrain4 と同じである。
  - `tb_mnist_semantic_segmentation.v`: `MnistSemanticSegmentation` 1 つ。
  - `tb_mnist_segmentation_and_classification.v`: `MnistConv` に
    `MnistClassification` と `MnistSegmentation` をつなぐ。
    `MnistSegmentation` は `MnistClassification` と同じ歩調で動かす。
- 出力フレームは入力と同じ 84×84 である。各画素の出力は次のとおり。
  - セマンティックセグメンテーション: 11 クラスのビット。
  - セグメンテーションと分類: セグメンテーションのビットと 10 クラスのビット。
- 照合するのは、窓が画像の内側に収まる中央の画素である（28×28 と 26×26）。
- どの畳み込みも 3×3（中心 1）か 1×1 なので、BinaryBrain5 の出力画素 `i` は
  RTL の出力画素 `i + 余白`（28 と 29）にあたる。

### 確認した結果

MNIST の LUT-MLP（4 エポック学習、テスト精度 0.925）で確認した。

| シミュレータ | 枚数 | BinaryBrain5 との一致 | 所要時間 |
|---|---|---|---|
| Verilator 5.052 | 10000 | 10000/10000 | 8.5 秒（ビルドを含む） |
| Vivado xsim | 1000 | 1000/1000 | 66 秒 |
| Icarus Verilog 12 | 20 | 20/20 | 257 秒 |

- RTL の正解率（1 万枚で 0.69 前後）は、学習時のテスト精度より低い。
  - 学習時は、フレーム変調（15 フレーム）の出力を積分して評価する。
  - RTL は、1 回の 2 値化（`x > 0.5`）で 1 フレームだけを入力する。
  - BinaryBrain4 のテストベンチも同じ条件である。
- Icarus Verilog は非常に遅い。
  - 生成された Verilog では、各 LUT が幅の広いベクトル（例: 2304 ビット）の
    1 ビットずつに書き込む。
  - Icarus Verilog は、どれか 1 ビットが変わるたびに、そのベクトルを読む
    LUT をすべて評価し直す。このため、1 クロックあたりの計算量が LUT 数の
    2 乗に比例して増える。
  - 少ない枚数で確かめるときだけ使い、大量の照合には Verilator を勧める。
- LUT-CNN（1 エポック学習）では、照合する 441 画素が Verilator（9 秒）でも
  xsim（26 秒）でもすべて一致した。Icarus Verilog は 20 分たっても終わらなかった
  ので、LUT-CNN には Verilator か xsim を使う。
- セグメンテーションの 2 つのサンプルは、既定の学習に約 1 日かかる。短い学習
  （各段階 1 エポック）では、出力がすべて 1 になってしまい照合の意味が無かった。
  そこで、次のようなネットワークで確認した。
  - 全層を LUT にし、各 `DifferentiableLut` の W を乱数にした。
  - そのうえで BN の統計を学習データで合わせ、各層の出力が 0 と 1 の両方を
    取るようにした。
  - 照合する画素の出力は、500 通り前後の値を取った。
- 結果は次のとおり。

| サンプル | シミュレータ | BinaryBrain5 との一致 | 所要時間 |
|---|---|---|---|
| セマンティックセグメンテーション（Simple、30 層） | Verilator | 784/784 | 108 秒 |
| 同上 | xsim | 784/784 | 171 秒 |
| セグメンテーションと分類（29 層 + 2 つのヘッド） | Verilator | 676/676 | 350 秒 |
| 同上 | xsim | 676/676 | 445 秒 |

- `tests/test_verilog.py` は、小さな LUT ネットワーク（784 → 60 → 10）の
  `device=""` と `"RTL"` の出力を、見つかったすべてのシミュレータで動かして
  照合する（3 つで約 13 秒）。シミュレータが無ければ何もせずに終わる。
- `device="RTL"` や Xilinx デバイス向けの出力は、`bb_lut` に `INIT_REG`
  パラメータを渡す。BinaryBrain4 の `bb_lut.v` にはこのパラメータが無いので、
  `examples/verilog/common/bb_lut.v` を使う（binarybrain4-issues.md の 43）。

## サンプル

```bash
# 学習、各エポックの保存、Verilog と $readmemb データの出力
python examples/mnist_differentiable_lut_simple.py --data-path ../data \
    --save-path ./runs/lut_simple --verilog MnistLutSimple.v --readmemb mnist_test.txt

# 保存した最新の状態から学習を続ける
python examples/mnist_differentiable_lut_simple.py --data-path ../data \
    --save-path ./runs/lut_simple --load

# HLS: LUT 層 3 つと 8 ビット量子化の全結合層を data/MnistDifferentiableLutHls/ に出力
python examples/mnist_differentiable_lut_hls.py --data-path ../data

# LUT-CNN: 3 つの畳み込みブロックを MnistLutCnnCnv0..2 として出力
python examples/mnist_lut_cnn.py --data-path ../data --save-path ./runs/lut_cnn \
    --verilog MnistLutCnn.v
```
