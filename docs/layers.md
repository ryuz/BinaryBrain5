# 層 API（BinaryBrain4 互換）

BinaryBrain5 の層は、BinaryBrain4 と同じモデルインターフェース
（`set_input_shape`、`forward(x, train)`、`backward(dy)`、パラメータと勾配、
`OptimizerAdam`）を持つ。LUT 層と FP32 層は同じ `Layer` トレイトを実装して
いるので、BinaryBrain4 と同じように `Sequential` に混在させたり、
`Convolution2d` のフィルタとして使ったりできる。Python ではすべて
`binarybrain5` 直下のクラス（`import binarybrain5 as bb` で `bb.DifferentiableLut`
など）である。

学習時の `forward(x, train=True)` が backward 用に残すデータ（入力、マスク、
バッチ統計量など）は、BinaryBrain4 と同じく層ごとのスタックに積む。backward は
最後の forward のデータを取り出して使う。そのため、同じ層を 1 ステップの中で
何度も通す使い方（RNN の展開、重みの共有）でも、forward を呼んだ逆順に
backward を呼べば、各 backward はそれぞれの forward のデータで勾配を計算し、
パラメータの勾配は加算される。推論時の `forward(x, train=False)` は何も積まない。
`clear()` はスタックを空にする（backward を呼ばずに forward だけした学習時の
データを捨てるとき）。
BPTT（時間方向の誤差逆伝播）の書き方の例は `tests/test_bptt.py` にある。小さな
RNN を展開し、勾配が PyTorch の autograd と一致すること、時間方向の勾配で
記憶の必要なタスクを学習できることを確かめている。

実装は `src/layers/`（コンテナ・LUT 層・Adam）と `src/models/`（FP32 層）。
保存・読み込み（BinaryBrain4 の `.bb_net` 形式）と Verilog 出力は
[fpga.md](fpga.md) を参照。

## 層の一覧

### LUT ネットワーク（BinaryBrain4 と同じ数値仕様）

| 層 | BinaryBrain4 での対応 | 仕様 |
|---|---|---|
| `DifferentiableLut` | `DifferentiableLutN<6>` | 確率的 LUT + BatchNorm + 2 値化。`connection` は `random`（既定）・`serial`・`depthwise`（`[C, H, W]` の同じチャネル内からランダム）・`pointwise`（同じ画素位置のチャネルからランダム）。`binarize=False`（または `send_command("binary false")`）の非 2 値モードは、入力を `[0, 1]` に切り詰めた確率として計算する確率的 LUT（CPU/CUDA）。`send_command("lut_binarize true")` で LUT テーブルを `W > 0.5` の 0/1 として使う（両モード）。既定値は Python 版と同じ（`connection='random'`, `batch_norm=True`, `momentum=0.9`, `gamma=0.3`, `beta=0.5`, `seed=1`, `N=6`） |
| `AverageLut` | `AverageLut` | 2 値化時は厳密な多数決（同数は 0。BIT 型と同じ）。`binarize=False` では平均（`binarize_input=True` なら入力を `> 0.5` で 2 値化してから平均）。backward は `dy/N` |
| `RealToBinary` | `RealToBinary` | 変調フレーム `f` は `(x - f/M)*M > 0.5`（= `x > (f+0.5)/M`）。`input_range_lo/hi` 対応。`depth_modulation_size=D` では入力チャネル `c` を `c*D+d` の `D` チャネルに広げ、先に `(x - d/D)*D` で変調する（BinaryBrain4 と同じ演算順）。backward は変調した全フレーム・チャネルの勾配の和 |
| `BinaryToReal` | `BinaryToReal` | `M` フレームの平均。`depth_integration_size=D`（出力形状は入力の `shape[0] / D`）または `output_shape` を指定すると、出力ノード `o` は入力ノード `o + k·出力ノード数` もまとめて平均する（BinaryBrain4 と同じ）。backward は平均した数で割った `dy` を各入力に返す |
| `StochasticMaxPooling` | `StochasticMaxPooling2x2` / `StochasticMaxPooling` | 確率の OR（`y = 1 - Π(1 - x)`）。重なりなし窓、出力サイズは切り上げ。backward は `dy * Π_{j≠i}(1 - x_j)`。積の順序と精度は BinaryBrain4 の CUDA 版と同じ（2x2 は完全一致）。2x2 以外の窓、奇数サイズの端も正しく計算する（BinaryBrain4 の不具合 17・18） |
| `Reduce` | `Reduce` | 多重化された出力を平均で折り返す（`y[o] = Σ_i x[o + i·出力数] / 倍率`）。`integration_size` 指定にも対応 |
| `MaxLut` | `MaxLut` | `N` 入力の最大値（2 値入力では OR）。`binarize=True` で出力を `> 0.5` で 2 値化、`binarize_input=True` で入力を先に 2 値化。backward は最大値を持つ最初の入力に `dy` を返す。LUT テーブルは OR。コマンド `binary`、`binarize_input`、`binarize_output` |
| `DifferentiableLutBlock` | `DifferentiableLutBlock` | `Sequential` の派生クラス（Python）。`depth` 段の LUT を 6 倍ずつ広げて並べる（最後の段が `AverageLut`、それ以外は `DifferentiableLut`。先頭の段だけ `random` 接続）。各段の名前は `name_段番号`。BinaryBrain4 と違い、引数の `output_shape` を書き換えない（binarybrain4-issues.md の 34） |
| `BinaryLut` | `BinaryLutN` | 推論用の 2 値 LUT。学習済み `DifferentiableLut` / `AverageLut` からテーブルを取り込む（[fpga.md](fpga.md)） |

### 汎用の層・コンテナ

| 層 | BinaryBrain4 での対応 | 仕様 |
|---|---|---|
| `Sequential` | `Sequential` | 順に forward、逆順に backward。Python でサブクラス化できる（`super().__init__([...])`、`forward` などの上書き） |
| `Switcher` | `Switcher` | 名前付きモデルの辞書（`Switcher({"dense": ..., "lut": ...}, init_model_name="dense")`）。forward・backward・パラメータは現在のモデルのもの。全モデルの出力形状は一致している必要がある。`switch_model(name)` か `send_command("switch_model name")` で切り替える。保存形式は BinaryBrain4 の Python 版と同じ |
| `Convolution2d` | `Convolution2d` | im2col → 任意のサブネットワーク（LUT でも DenseAffine でもよい）→ col2im。引数は BinaryBrain4 と同じ（`filter_size=(1, 1)`、`stride`、`padding="valid"`/`"same"`、`border_mode="reflect_101"`/`"reflect"`/`"replicate"`/`"wrap"`/`"constant"`、`border_value`）。`"same"` の出力は `ceil(入力 / stride)`、窓の起点は `(filter - 1) / 2` だけ左上にずらす。画像の外は境界モードで読み、その位置には勾配を返さない（BinaryBrain4 と同じ） |
| `MaxPooling` | `MaxPooling` | 重なりなし窓、出力サイズは切り上げ。forward は窓内最大（0/1 なら OR）。backward は FP32 型（既定）では窓内で最初の最大値へ、`fw_dtype=DType.BIT` では最初の 1 へ勾配を渡し、全 0 の窓では捨てる |
| `OptimizerAdam` | `OptimizerAdam` | `lr_t = lr*sqrt(1-β2^t)/(1-β1^t)`、`p -= lr_t*m/(sqrt(v)+1e-7)`。`update()` は更新後に勾配をクリア（`step()` + `zero_grad()`）。host のパラメータは CPU で、device のパラメータは CUDA カーネルで更新 |
| `OptimizerSgd` | `OptimizerSgd` | `p -= lr*g`（既定 `learning_rate=0.001`） |
| `OptimizerAdaGrad` | `OptimizerAdaGrad` | `h += g*g`、`p -= lr*g/(sqrt(h)+1e-7)`（既定 `learning_rate=0.01`） |
| `ConvolutionIm2Col` | `ConvolutionIm2Col` | `Convolution2d` の前半を単体で使う層。`[c, h, w]` のフレームを、出力画素ごとに 1 フレームの `[c, fh, fw]` に展開する。引数は `Convolution2d` と同じ（`filter_size`、`stride`、`padding`、`border_mode`、`border_value`）。`get_filter_size()` などで設定を読める |
| `ConvolutionCol2Im` | `ConvolutionCol2Im` | `ConvolutionIm2Col` の逆。`output_size=(h, w)` 画素分のフレームを 1 フレームの `[c, h, w]` にまとめる |
| `Dropout` | `Dropout` | 学習時はノードごとに確率 `rate` で 0 にする（ミニバッチの全フレームで同じマスク。BinaryBrain4 と同じ）。推論時は `1 - rate` 倍（BIT 入力はそのまま）。backward は同じマスクを掛ける |
| `Shuffle` | `Shuffle` | ノードを `shuffle_unit` 個のグループに分けて交互に並べる（`y[i*unit + j] = x[j*(n/unit) + i]`）。型を問わない |
| `BitEncode` | `BitEncode` | `[0, 1]` の実数を `(int)(x*(2^bit_size-1))` の `bit_size` ビットにし、ビット `b` をノード `b*n + node` に出す（先頭軸が `bit_size` 倍）。`bin_dtype=BIT` で BIT 出力。勾配は 0 |
| `InsertBitError` | `InsertBitError` | 学習時に各 2 値を確率 `error_rate` で反転（`mask_mode=True` は 0 に）し、その位置の勾配を反転（0 に）する。乱数は BinaryBrain4 と同じ要素ごとのハッシュ（シード列は異なる）。推論時は素通し |
| `Concatenate` | `Concatenate` | 複数入力を先頭軸（`[C, H, W]` のチャネル）で連結。Python は `forward([x0, x1])`、`backward(dy)` が入力勾配のリスト。Rust は `forward_multi` / `backward_multi` |

### FP32 層

| 層 | BinaryBrain4 での対応 | 仕様 |
|---|---|---|
| `DenseAffine` | `DenseAffine` | `y = Wx + b`。入力サイズは `set_input_shape`（または最初の forward）で決まり、そこで初期化。`initializer` は BinaryBrain4 と同じ（既定は `±sqrt(1/入力数)` の一様分布、`he`・`xavier`・`normal`・`uniform`） |
| `DenseAffineQuantize` | `DenseAffineQuantize` | 量子化付きの `DenseAffine`。入力を `input_bits`、重み・バイアスを `weight_bits`、出力を `output_bits` ビットに符号付き量子化する（0 ビットはその量子化をしない。スケールが 0 以下ならビット数から決める）。量子化の式と backward の扱いは `DepthwiseDenseAffineQuantize` と同じ。`WQ()`・`bQ()` で量子化後の値を読める。コマンド `quantize` |
| `BinaryDenseAffine` | `BinaryDenseAffine` | `DenseAffine` → `BatchNormalization`（`batch_norm`）→ `Binarize`（`activation`）。引数は 3 層の引数をまとめたもの（BinaryBrain4 と同じ）。`bin_dtype=BIT` で出力を BIT 型（0/1）にする。`W()`・`b()`・`gamma()`・`beta()` とその勾配を読める。コマンド `batch_norm`、`activation`、`memory_saving`（保存のみ） |
| `DepthwiseDenseAffine` | `DepthwiseDenseAffine` | 量子化しない `DepthwiseDenseAffineQuantize`（`W()`、`b()`、`dW()`、`db()` は同じ形）。保存形式は BinaryBrain4 の `DepthwiseDenseAffine_fp32` |
| `DepthwiseDenseAffineQuantize` | `DepthwiseDenseAffineQuantize` | 入力と出力のノードを `depth` 個のグループに分け、グループごとに `y = bQ + WQ·xQ`。`WQ`・`bQ` は `weight_bits` ビット（刻み `weight_scale`）、`xQ` は `input_bits` ビットに符号付き量子化（`clamp` のあと `floor(v / scale + 0.5)·scale`）。backward は量子化をそのまま通す（`dx` は `WQ`、`dW` は `xQ` で計算）。`depth` は `depth_size`、`input_point_size`、`output_shape[0]` の順に決まる。`W()`、`b()`、`dW()`、`db()`、`WQ()`、`bQ()` は `(depth, 出力点数, 入力点数)` / `(depth, 出力点数)` の numpy 配列。`output_bits` は BinaryBrain4 と同じく保存するだけで使わない。コマンド `quantize`。CPU/CUDA。保存形式は BinaryBrain4 と同一 |
| `ReLU` / `Sigmoid` / `Softmax` | 同名 | 要素ごとの活性化（Softmax はノード方向）。`ReLU` は BinaryBrain4 と同じく `bin_dtype=BIT`（常に 2 値）または `send_command("binary true")` で `Binarize`（`x > 0`、FP32 型は `±1`、BIT 型は 0/1。backward は `[-1, 1]` の hard-tanh）になる |
| `AveragePooling` | `AveragePooling` | 重なりなし窓、出力サイズは切り上げ |
| `UpSampling` | `UpSampling` | 各画素を `filter_size` のブロックに広げる（`fill=False` ではブロック中央だけ、他は 0）。backward はブロックの勾配の和。BIT の入力は BIT で出力する。CPU/CUDA |
| `Reshape` | `Reshape` | ノード形状の変更 |
| `BatchNormalization` | `BatchNormalization` | 下記。既定値は BinaryBrain4 と同じ（`momentum=0.9`, `gamma=1.0`, `beta=0.0`, `fix_gamma=False`, `fix_beta=False`）。CPU/CUDA |
| `Binarize` | `Binarize` | `y = x > binary_th ? binary_high : binary_low`（既定 `0`、`-1`、`+1`）。backward は hard-tanh（`hardtanh_min < x < hardtanh_max` のときだけ勾配を通す）。`bin_dtype=DType.BIT` では出力を `0` / `1` にする。CPU/CUDA |
| `HardTanh` | `HardTanh` | `y = clamp(x, hardtanh_min, hardtanh_max)`（既定 `-1`、`+1`）。backward は `Binarize` と同じ。CPU/CUDA |

`BatchNormalization` は BinaryBrain4 の CUDA 実装と同じ式で計算する。

- 学習時: F32 の Kahan 加算で `Σx`・`Σx²` を求める。
  - `mean = Σx/F`、`var = max(0, Σx² − mean²F)/F`、`rstd = 1/sqrt(var + 1e-7)`、
    `y = ((x − mean)·rstd)·gamma + beta`。
  - `running_mean ← running_mean·m + mean·(1−m)`。
  - `running_var ← running_var·m + var_u·(1−m)`。`var_u` は不偏分散（分母 `F−1`）。
- 推論時: `running_mean`・`running_var` を使う。
- backward: `dgamma`・`dbeta` は加算で蓄積する。

GPU では gamma・beta・統計がデバイスに常駐する。`gamma()`・`running_var()` などは
デバイスから読み戻す。

BinaryBrain4 との差:

- BinaryBrain4 の CUDA は `rstd` に Newton 補正を 1 回かけるが、その補正は
  `var + 1e-7` ではなく `var` を使う。BinaryBrain5 は host 版と同じ
  `1/sqrt(var + 1e-7)` を使う。差は 1 ulp 程度。
- フレーム数 1 のとき、BinaryBrain4 は `running_var` が NaN になる
  （[binarybrain4-issues.md](binarybrain4-issues.md)）。BinaryBrain5 は不偏分散の
  代わりに標本分散を使う。

BinaryBrain4（GPU）との数値比較（200 フレーム × 16 ノード、3 ステップ、
`momentum=0.8`, `gamma=0.7`, `beta=0.2`）の最大相対誤差は次のとおり。

- y・dx・dgamma・dbeta・running_mean・running_var・推論出力: BinaryBrain5 GPU で 7e-7 以下、CPU で 1e-6 以下。
- `Binarize`・`HardTanh`: forward・backward とも完全一致。

LUT 層の 2 値は `0` / `1` で表す。BinaryBrain4 の BIT 型と同じ意味であり、
BinaryBrain4 の FP32 型の 2 値表現（`-1` / `+1`）は使わない（理由は
[binarybrain4-issues.md](binarybrain4-issues.md)）。`bin_dtype` で、層の間で
受け渡すフレームバッファの型を選ぶ。

| `bin_dtype` | 2 値の出力 | 用途 |
|---|---|---|
| `bb.DType.FP32`（既定） | F32 の `0.0` / `1.0` | FP32 層と混在させる場合など |
| `bb.DType.BIT` | BIT 型。フレーム方向に 8 フレーム/バイトで詰める（BinaryBrain4 と同じ配置） | LUT ネットワーク。中間データが F32 の 1/32 になる |

- 次の層は `bin_dtype=BIT` で BIT を出力する（BinaryBrain4 と同じ）。
  - `RealToBinary`、`DifferentiableLut`（2 値モード）、`AverageLut`（2 値化時）、
    `BinaryLut`
  - `Binarize`。`0` / `1` を出力する。
- `MaxPooling` と `Convolution2d` の im2col/col2im は、入力と同じ型で出力する。
- すべての層が、F32 と BIT のどちらの入力も受け付ける。
  - FP32 層（`DenseAffine`、`ReLU`、`Sigmoid`、`Softmax`）は、BinaryBrain4 の
    `FrameBuffer::ConvertTo` と同じく BIT の `0` / `1` を `-1` / `+1` に展開する。
  - LUT 層（非 2 値モードの `DifferentiableLut` など）と `BatchNormalization`
    は、BIT の入力を `0` / `1` の F32 に展開する。
  - `BinaryToReal` は BIT の入力を直接読む。
- 勾配（backward の入出力）は常に F32。
- 型による結果の違いはない。F32 と BIT で同じネットワークを学習させると、
  結果は次のようになる（Rust テスト `bit_tests`）。
  - CPU: forward・dx・パラメータが完全に一致する。
  - GPU: forward は完全に一致する。dx とパラメータの差は 1e-4 以下。backward
    の atomicAdd は加算順序が実行ごとに変わり、F32 同士でも同程度の差が出る。
- GPU では BIT のまま計算する。読み出しはビット抽出で、書き込みは warp の
  `__ballot_sync` で 32 フレームを 1 ワードに詰める。CPU では F32 に展開して
  計算する。
- `MaxPooling` の backward は `fw_dtype` で切り替える。`Binarize` は
  BinaryBrain4 と同じく、既定（FP32 型）では `-1` / `+1` を出力する。

### コマンドと名前

`send_command(command, send_to="all")` は BinaryBrain4 と同じく、コンテナから
下位の層へ再帰的に伝わる。`send_to` には層の種類名（`"BatchNormalization"`
など）かインスタンス名を指定できる。`Switcher` は現在のモデルにだけ伝える。
全層のコンストラクタで `name=` を受け付け、`get_name()` / `set_name()` で
読み書きできる。

| コマンド | 対象 | 動作（BinaryBrain4 と同じ） |
|---|---|---|
| `parameter_lock true/false` | DifferentiableLut、DenseAffine、BatchNormalization | パラメータを optimizer に渡さない。BatchNormalization は forward を推論モードにし、backward を `dy * gamma / sqrt(running_var + 1e-7)` とする。DifferentiableLut は backward の BN 部分で `running_mean` と `1 / sqrt(running_var + 1e-7)` を使う |
| `switch_model name` | Switcher | 現在のモデルを切り替える |
| `binary true/false` | DifferentiableLut（BIT 型以外）、AverageLut、MaxLut、ReLU（BIT 型以外） | 2 値モードの切り替え |
| `lut_binarize true/false` | DifferentiableLut | LUT テーブルを 0/1 にして使う |
| `batch_norm`、`momentum` | DifferentiableLut | 設定の変更 |

その他のコマンドは無視する。`binary` コマンドは RealToBinary / BinaryToReal
には未対応（[known-issues.md](known-issues.md)）。

`get_parameters()` は BinaryBrain4 では呼んだ時点の変数を集めるが、
BinaryBrain5 では `OptimizerAdam.update()` の時点の対象（ロック状態、Switcher
の現在のモデル）を更新する。`set_variables` の後でロックやモデルを切り替えな
ければ同じ結果になる。

## 使い方（Python）

BinaryBrain4 のノートブックのコードがそのまま動く（`bb` を `binarybrain5` に
するだけ）。

```python
import binarybrain5 as bb

net = bb.Sequential([
    bb.RealToBinary(frame_modulation_size=7, bin_dtype=bb.DType.BIT),
    bb.Convolution2d(bb.Sequential([
        bb.DifferentiableLut([36 * 6], connection="random"),
        bb.AverageLut([36], connection="serial"),
    ]), filter_size=(3, 3)),
    bb.MaxPooling(filter_size=(2, 2), fw_dtype=bb.DType.BIT),
    # ...
    bb.BinaryToReal(frame_integration_size=7),
])
net.set_input_shape([1, 28, 28])

loss = bb.LossSoftmaxCrossEntropy()
optimizer = bb.OptimizerAdam()
optimizer.set_variables(net.get_parameters(), net.get_gradients())  # または optimizer.set_model(net)

y = net.forward(x_buf, train=True)        # x_buf: bb.FrameBuffer
dy = loss.calculate(y, t_buf, mini_batch_size=64)
net.backward(dy)
optimizer.update()
```

FP32 の CNN も同じ形で書ける。

```python
net = bb.Sequential([
    bb.Convolution2d(bb.Sequential([bb.DenseAffine([32]), bb.ReLU()]), filter_size=(3, 3)),
    bb.MaxPooling(filter_size=(2, 2)),
    bb.DenseAffine([10]),
])
```

層オブジェクトはコンテナに入れた後も同じ実体を指す（`Arc<Mutex<…>>`）ので、
`DifferentiableLut.W()`、`dW()`、`get_node_connection_index()`、
`set_W()`、`set_node_connection_index()`、`DenseAffine.W()`、`b()`、`dW()`、
`db()`、`set_parameters()` で途中の状態を読み書きできる。

入力フレームバッファが device 上にある（`host_only=False` で作成し CUDA が
使える）場合は GPU で、host のみの場合は CPU で実行する。

どの層も BinaryBrain4 と同じく `get_input_shape()`・`get_output_shape()`
（直近の `set_input_shape` / `forward` の形状）と `get_info(depth=0)`
（層構成と形状の文字列。書式は BinaryBrain4 の `GetInfoString` と同じだが、
Convolution2d の内部の Im2Col / Col2Im は表示しない）を持つ。モジュール関数は
`get_version_string()`、`get_device_count()`、`get_device_name(device)`、
`set_device(device)`（GPU 処理の前に呼ぶ）、`get_device_properties_string(device)`
（BinaryBrain4 と同じ書式）、`get_device_properties(device)`（dict）、
`get_cuda_driver_version()` / `get_cuda_driver_version_string()`、
`is_device_available()`、`set_host_only(flag)`（以後に作るバッファ・層を CPU に
置く。作成済みのものはそのまま）、`omp_set_num_threads(n)`（CPU 処理のスレッド数。
0 で全 CPU）、`make_image_tile(rows, cols, gen)`、
`write_ppm(fname, img)` と、計時用の `device_synchronize()`（BinaryBrain5 の
拡張）。

`name=` / `set_name()` で付けた名前は保存データ（各オブジェクトの Model 部と
Python Sequential の version 2 形式）に書き、読み込み時は名前が無い層だけが
保存された名前を受け取る（BinaryBrain4 と同じ）。

## 使い方（Rust）

```rust
use binarybrain5::{
    BinaryToReal, DifferentiableLut, Layer, OptimizerAdam, RealToBinary, Sequential,
};

let mut net = Sequential::from_layers(vec![
    Box::new(RealToBinary::new(7)?),
    Box::new(DifferentiableLut::new(vec![1024])?),
    Box::new(DifferentiableLut::new(vec![10])?),
    Box::new(BinaryToReal::new(7)?),
]);
net.set_input_shape(&[1, 28, 28])?;
let mut optimizer = OptimizerAdam::default();

let y = net.forward(&x, true)?;
net.backward(&dy)?;
optimizer.update(&mut net)?;
```

パラメータは `Layer::visit_parameters` で `Parameter::Host`（host の配列）または
`Parameter::Device`（device ポインタ）として列挙される。

## 実装の要点

### 2 値モードの DifferentiableLut

2 値モードでは 1 ノードの入力は 6 bit、つまり 64 通りのパターンしか取らない。
そこで:

1. フレームごとに入力パターン（`u8`）を 1 回だけ求め、backward まで保持する。
2. LUT 出力はノード×パターンの表（64 要素）として W から計算する。積の順序は
   BinaryBrain4 CUDA の `StochasticLut<6>::NodeForward` と同じ。
3. BN の平均・分散はパターンごとの出現数から求める。丸め順序は
   BinaryBrain4 と同じ（`f32(Σ) * f32(1/F)`）。全フレームが同じパターンを
   取るノードでは `y - mean` が丸め誤差だけになり、その符号で出力 bit が
   決まるため、ここを合わせないと 2 ステップ目以降に BinaryBrain4 と出力が
   ずれる。
4. backward はパターンごとの `dy` の和から dW を、パターンごとの係数表から
   dx を求める。dW と `∂y/∂x_i` は多重線形変換（O(N·2^N)）で計算する。

### CUDA

カーネルは `cuda/lut.cu`、Rust 側の宣言は `src/cuda/kernels/lut.rs`。
LUT のパラメータ（W, dW, Adam の状態）と 64 パターン単位の小さな計算は host に
置き、フレーム数に比例する処理（パターン計算、表引き、出現数・勾配和の集計、
dx の scatter、im2col など）を GPU で行う。`DenseAffine` は GPU で実行すると
パラメータが device 側に置かれ、Adam も device 上で更新する。

## BinaryBrain4 との数値比較

インストール済みの BinaryBrain4 4.3.2（`binarybrain`）と、接続と W を
コピーして比較した。比較スクリプトは作業レポート参照。

| 比較 | 結果 |
|---|---|
| `DifferentiableLut` 単体（2 値・BN あり） | forward 完全一致、dx 誤差 ≤ 6e-5、dW 相対誤差 ≈ 1e-5 |
| `DifferentiableLut` 単体（2 値・BN なし） | BinaryBrain4 CPU と完全一致（BinaryBrain4 FP32 CUDA とは不一致。後述） |
| `DifferentiableLut` 単体（非 2 値・BN あり） | BinaryBrain4 の CPU/GPU 間の差と同程度（y で 5e-4 程度） |
| MnistDifferentiableLutCnn ノートブックのネットワーク全体（BIT 型） | 各ステップで W を同期した場合 forward 完全一致、dW 相対誤差 ≈ 1e-3（BinaryBrain4 自身の CPU/GPU 間の差と同程度） |

W を同期せずに学習を続けると、浮動小数の丸め差（1e-5 程度）で 2 値が反転し、
数ステップで経路が分かれる。2 値ネットワークでは避けられないため、学習結果は
精度で比較する。

## BinaryBrain4 の不整合

[binarybrain4-issues.md](binarybrain4-issues.md) にまとめた。

## 学習結果（MNIST LUT-CNN、8 エポック）

| epoch | BinaryBrain5 GPU test acc | BinaryBrain4 ノートブック記録 test acc |
|---|---|---|
| 0 | 0.9594 | 0.948 |
| 1 | 0.9608 | 0.966 |
| 2 | 0.9649 | 0.965 |
| 3 | 0.9557 | 0.971 |
| 4 | 0.9660 | 0.969 |
| 5 | 0.9683 | 0.964 |
| 6 | 0.9681 | 0.970 |
| 7 | 0.9599 | 0.969 |

`python examples/mnist_lut_cnn.py --data-path ../data`（8 エポック、GPU）。
train loss 1.5585 → 1.5039、1 エポックの学習時間 159〜173 s
（BinaryBrain4 は約 219 s）。
最良 0.968、最終 0.960。Ver4 ノートブックの記録（最良 0.971、最終 0.969）と同水準。
エポックごとのばらつき（±0.006 程度）は、当時の Python 既定の `momentum=0.0` により
推論用 BN 統計が最後のミニバッチだけで決まるためで、Ver4 の .py 実行ログ
（0.925〜0.957）と同じ性質（既定値は binarybrain4-issues.md の 9 を直して 0.9 にした）。

## 性能（MNIST LUT-CNN、ミニバッチ 64、RTX PRO 2000 Blackwell）

| 実装 | 学習速度 |
|---|---|
| BinaryBrain4 GPU（BIT 型） | 4.27 it/s |
| BinaryBrain5 GPU（F32 型） | 約 9.5 it/s（1 エポック 101〜109 s） |
| BinaryBrain5 GPU（BIT 型、`bin_dtype=BIT`。サンプルの既定） | 約 11.7 it/s（1 エポック 80 s） |
| BinaryBrain4 CPU（host_only） | 16 枚のミニバッチで forward 15.7 s / backward 302 s |
| BinaryBrain5 CPU（6 コア） | 16 枚のミニバッチで forward 約 1 s / backward 約 1.6 s |
