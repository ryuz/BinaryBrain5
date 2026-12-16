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

### RTL シミュレーションでの確認

MNIST の LUT-MLP サンプルで、出力した Verilog を Verilator 5.052 で
シミュレーションした（`USE_REG=1` のパイプライン）。テスト画像 1000 枚を
`x > 0.5` で 2 値化して入力した結果は、次の 3 つとすべて一致した。

- BinaryBrain5 の `BinaryLut`（CPU）の出力
- 同じく `BinaryLut`（GPU）の出力
- `DifferentiableLut` の推論出力

`USE_REG=0`（組み合わせ回路）を iverilog で動かすと、6 層ぶんのグリッチの
伝搬で非常に遅くなる。クロック駆動のパイプラインでのシミュレーションを勧める。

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
