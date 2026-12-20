# BinaryBrain4 の不具合・不整合

BinaryBrain5 への移植中に見つけた BinaryBrain4（4.3.2）の不具合と、型や実装による
動作の不整合をまとめる。各項目の最後に BinaryBrain5 の扱いを書く。

「確認済み」は、BinaryBrain4 を実行して現象を再現したもの。

BinaryBrain4 リポジトリのブランチ `fix/b5-found-issues` で、1・3・4・8・10・12・13・
15・16・17・19・20・21・22・23・24・25・26・28・29・30・31・32・33・34・35・36・37・38・
39・40・2・27・5・6・7・9・11・41 を修正した（1 件 1 コミット）。修正後の BinaryBrain4 で各現象が解消することを確認済み。
14・18・42 はまだ修正していない。20・21 の修正後は、`MnistStochasticLutCnn` を
同じ初期値から学習すると BinaryBrain4（GPU）と BinaryBrain5 の経過が一致する。

## 不具合

### 1. `BatchNormalization`: フレーム数 1 で `running_var` が NaN になる（確認済み）

不偏分散を `(Σx² − mean²·F) / (F − 1)` で計算するため、`F = 1` では `0 / 0` になる。

- CUDA（`kernal_fp32_BatchNormalization_ForwardTraining`）では `reciprocal1 = 1/(F−1)` が inf になる。
- host 版では 0 除算になる。

その後の推論出力はすべて NaN になる。

```python
m = bb.BatchNormalization(); m.set_input_shape([2])
m.forward(bb.FrameBuffer.from_numpy(np.array([[1.0, 2.0]], np.float32)), train=True)
m.running_var()  # [nan, nan]（GPU・host_only とも）
```

BinaryBrain5 は `F = 1` のとき標本分散（分母 `F`）を使う。

### 2. `Binarize`: 保存・読み込みで `binary_low` / `binary_high` が失われる（確認済み）

`DumpObjectData` / `LoadObjectData` は `binary_th`・`hardtanh_min`・`hardtanh_max`
だけを保存する。`binary_low=0, binary_high=1` で作った層を `dump_bytes` →
`load_bytes` すると、出力が `0/1` から既定の `-1/+1` に変わる。

修正版では `Binarize` の保存形式をバージョン 2 にし、`hardtanh_max` の後に
`binary_low`・`binary_high` を double で追加した（`ReLU`・`Sigmoid`・`HardTanh` の
`Binarize` 部分も同じ）。BIT 型の値は double にすると ±1 になるので、BIT 型では
`-1`・`+1` が入る。バージョン 1 のデータも読める。

BinaryBrain5 もバージョン 2 で保存し、バージョン 1・2 の両方を読む（BIT 型の出力は
保存された値によらず 0/1）。修正版の BinaryBrain4 と保存データがバイト単位で一致する。

### 3. `Binarize::ForwardNode` が `Forward` と異なる値を返す

`Forward` は `binary_low` / `binary_high` を出力するが、ノード単位の評価
`ForwardNode` は `hardtanh_min` / `hardtanh_max` を返す。既定値（すべて ±1）では
一致するが、`binary_low=0` などを指定すると食い違う。`ForwardNode` は Verilog 出力などの
ノード単位評価で使われる。

BinaryBrain5 は `Forward` の仕様（`binary_low` / `binary_high`）に従う。

### 4. Python の `HardTanh()` が引数なしで生成できない（確認済み）

`models.py` の `HardTanh.__init__` は引数なしで `core_creator()` を呼ぶが、
C++ 側の `create` は `hardtanh_min` と `hardtanh_max` が必須である。
そのため `bb.HardTanh()` は `TypeError` になる。Python 側に
`hardtanh_min` / `hardtanh_max` 引数もない。

BinaryBrain5 の `HardTanh(hardtanh_min=-1.0, hardtanh_max=1.0)` は引数なしでも
生成できる。

## 実装による動作の不整合

### 5. `DifferentiableLut`: BN なし・2 値モードで FP32 型 CUDA だけ 2 値化しない

CPU と BIT 型 CUDA は出力を 2 値化する。一方、FP32 型 CUDA
（`bbcu_fp32_StochasticLut_Forward`）は `[0, 1]` にクリップするだけで 2 値化しない。

修正版では FP32 型 CUDA でも、カーネルの後に出力を `0.5` で 2 値化する。

BinaryBrain5 は CPU・BIT 型の仕様に従う。

### 6. FP32 型での 2 値の表現が層によって違う

FP32 型では `RealToBinary`・`AverageLut` は 2 値を `±1` で扱うが、
`DifferentiableLut` は `0/1` を出力する。そのため FP32 型で
`DifferentiableLut → AverageLut` とつなぐと、多数決ではなく実質 OR になる。
BIT 型では整合している。`BitEncode`・`MaxLut` の FP32 型も `±1` を出力する。

修正版では FP32 型の `RealToBinary`・`AverageLut`・`MaxLut`・`BitEncode` を
`0/1`（しきい値 `0.5`）にそろえた。`AverageLut` は出力を 2 値化するとき入力も
2 値化して 1 の数で多数決をとり（同数は 0）、host 版も CUDA 版と同じく平均を
出力する（修正前の host 版は合計を出力していた）。`Binarize`（と 2 値化した
`ReLU`）の既定の出力レベルは `±1` のまま。BIT 型を FP32 型に変換したときの
`±1` 展開（`DenseAffine` などが BIT 入力を受けるとき）も変えていない。

BinaryBrain5 も同じく LUT 層の 2 値を BIT 型の仕様（`0/1`、多数決）にそろえる。
修正前の BinaryBrain4 とは、FP32 型の `RealToBinary` の直後に `DenseAffine` を
置くと結果が異なる（修正前は `±1` を受け取る）。BIT 型ではどちらも
`DenseAffine` などの FP32 層が BIT を `±1` に展開するため一致する
（Cifar10DenseCnn の 2 値パターンは BIT 型）。

### 7. `MaxPooling` の backward が型で異なる

窓内がすべて 0 のとき、BIT 型は勾配を捨て、FP32 型は先頭要素に渡す。

修正版では FP32 型も、窓内がすべて 0 なら勾配を捨てる（forward で argmax を
`-1` にする）。

BinaryBrain5 も同じく、どちらの型でも窓内がすべて 0 なら勾配を捨てる。それ以外は
`fw_dtype` に応じて、FP32 型は最初の最大値、BIT 型は最初の 1 に勾配を渡す
（既定は FP32 型）。

### 8. `BatchNormalization` の `rstd` が CUDA と host で異なる

CUDA は `1/sqrt(var + 1e-7)` に Newton 補正を 1 回かけるが、補正式には
`var + 1e-7` ではなく `var` を使う。host 版は補正しない。差は通常 1 ulp 程度だが、
`var` が `1e-7` に近いときは大きくなる。

BinaryBrain5 は CPU・GPU とも `1/sqrt(var + 1e-7)` を使う。

### 9. Python の `DifferentiableLut` の既定 `momentum` が C++ と異なる

Python の既定は `0.0`、C++ の既定は `0.9`。`0.0` では推論用の BN 統計が最後の
ミニバッチだけで決まり、テスト精度がエポックごとにばらつく原因になる。C++ でも
`CreatePy` と `DifferentiableLutDiscreteN` の既定は `0.0` だった。

修正版ではこれらの既定を `0.9`（`DifferentiableLutN::create` や他の
BatchNormalization と同じ）にした。

BinaryBrain5 も既定を `0.9` にする。

### 10. `BinaryLut` の FP32 型 forward が `x != 0` で 2 値化する

FP32 型の `BinaryLutN` は、入力が `0` 以外なら 1 とする。FP32 型の 2 値を
`±1` で表す層（`RealToBinary` など、6 を参照）から入力すると、`-1` も 1 に
なり、`BinaryLut` の出力がほぼ固定される。

BinaryBrain5 は `x > 0.5` を 1 とする。0/1 の入力では BinaryBrain4 と同じ結果
になる。

### 11. LUT テーブル化（`ForwardNode`）と推論で BN の ε の扱いが違う

推論時の `rstd` の計算が経路ごとに違っていた。

- host 版の推論と `DifferentiableLutN::ForwardNode`（LUT テーブル化）: `1/sqrt(running_var)`（ε なし）
- CUDA 版の推論: `1/(sqrt(running_var) + 1e-7)`
- `parameter_lock` 時の backward: `1/sqrt(running_var + 1e-7)`

そのため `running_var` が非常に小さいノードでは、`BinaryLut` や Verilog に変換した
結果が CUDA 版の推論と一致しない場合がある。ただし学習時の分散は `1e-5` 以上に
制限されるため、実際の差はごく小さい。

修正版では、推論（host・CUDA）とテーブル化をすべて一般的な
`1/sqrt(running_var + 1e-7)` にそろえた。MNIST LUT-CNN の学習済みネットワーク
（3 エポック、テスト精度 0.9618）では、修正の前後でテスト精度・全テスト画像の出力・
出力した Verilog がすべて変わらなかった。

BinaryBrain5 も、推論とテーブル化で同じく `1/sqrt(running_var + 1e-7)` を使う。

### 12. `MetricsMeanSquaredError` の `m_frames` が未初期化（確認済み）

コンストラクタで `m_frames` を初期化していない。`clear()` を呼ぶ前に
`calculate()` → `get()` とすると、不定値で割った値になる。

再現手順: 同じデータで `clear()` を呼ばずに測ると、1 回目は 0.727、2 回目以降は
1.357 になった。`clear()` を先に呼ぶと 1.357 になる。

BinaryBrain5 は 0 で初期化する（`clear()` 後の値と一致する）。

### 13. `LossMeanSquaredError` の NaN の扱いが CUDA と host で異なる

host 版は誤差が NaN の要素を損失に加えないが、CUDA 版は加える（損失が NaN に
なる）。

BinaryBrain5 は CPU・GPU とも、host 版と同じく NaN の要素を加えない。

### 14. `padding="same"` で stride が 2 以上のとき backward が誤る（確認済み）

`ConvolutionIm2Col::Backward`（host 版・CUDA 版とも）は、`fy` を `y % stride` から
`stride` 刻みでたどる。そのうえで `iy = y - fy + y_offset` を `iy / stride` で
出力位置に変換している。`y_offset = (filter - 1) / 2` が stride の倍数でないと、
`iy` が stride で割り切れない。その結果、正しくない出力位置の勾配を集めてしまう。

確認結果: filter 3×3、stride 2 の `"same"` で、dx が numpy の参照実装と一致
しなかった（全境界モード、FP32・BIT とも）。forward は一致した。

BinaryBrain5 は、`(iy + offset - fy)` が stride で割り切れる位置だけから勾配を
集める（参照実装と一致する）。

### 15. Python の `Convolution2d` / `ConvolutionIm2Col` で `border_value` が効かない（確認済み）

C++ の `CreatePy` に `border_value` 引数がない。そのため Python で
`border_value` を指定しても、`"constant"` 境界の値は常に 0 になる。

BinaryBrain5 は指定された `border_value` を使う。保存形式にも書く。

### 16. `padding="same"` の出力幅を `stride[0]` で計算している（確認済み）

Python の `Convolution2d.set_input_shape` では、`"same"` の出力幅が
`(input_w + stride[1] - 1) // stride[0]` になっている（正しくは `stride[1]`）。
縦横で stride が異なると col2im のサイズが合わず、`BB_ASSERT` で停止する
（filter 4×3、stride (1, 2) で再現）。

BinaryBrain5 は縦横それぞれの stride で計算する。

### 17. `StochasticMaxPooling2x2` の CUDA backward で奇数サイズの端の勾配が 0 になる（確認済み）

CUDA kernel は窓の値を `in_sig = 1 - x` として保持し、画像外の要素を `0` で
初期化している。そのため、入力の高さか幅が奇数で窓が画像からはみ出すと、
窓内の他の要素への勾配（`dy * Π in_sig`）が 0 になる。host 版は画像外を `1`
として扱い、正しく計算する。入力 `[2, 5, 7]` で、CUDA と host の dx の差は
最大 3.0。

BinaryBrain5 は画像外の要素を積から除く（host 版と同じ）。

### 18. 2x2 以外の `StochasticMaxPooling` は backward が未実装（確認済み）

`StochasticMaxPooling::Backward` の汎用版は「未着手」のコメントとともに
`BB_ASSERT(0)` で止まる（filter 3x3 で再現）。

BinaryBrain5 は任意の窓サイズで `dy * Π_{j≠i}(1 - x_j)` を計算する。

### 19. `StochasticMaxPooling2x2` を読み込むと入力形状が逆順になる（確認済み）

`LoadObjectData` は幅・高さ・チャネルの順に保存した値から入力形状を作るが、
`[w, h, c]` の順のまま設定している。読み込み直後に
`make_verilog_lut_cnv_layers` を呼ぶと、プーリングのチャネル数を誤った
Verilog（`M_TDATA_WIDTH = 12` など）が出力される。一度 forward すれば
正しい形状に戻る。

BinaryBrain5 は `[c, h, w]` の順で復元する。

### 20. 確率的 LUT（LUT2/4/6）の CUDA backward で、入力 0 が 0 か 1 のとき全入力の勾配が 0 になる（確認済み）

`StochasticLut.cuh` の LUT6・LUT4・LUT2 特殊化は、各入力の dx を書く前に
`if ( xp[0] == 0 || xp[0] == 1 ) { dx = 0; }` としている。添字が `i` でなく
`0` なので、入力 0 が飽和しているだけで全入力の勾配が 0 になる。host 版には
この判定がない。MNIST の画素は 0 と 1 が多いため影響が大きく、
`MnistStochasticLutCnn` の 1 ステップ目で第 1 層の dx が host 版と最大 1e-1
ずれる（勾配の絶対値の最大は 1e-1 程度）。汎用版（N=5 など）は正しい。

BinaryBrain5 は host 版と同じく判定を行わない（x は [0, 1] に clamp して計算）。

### 21. 確率的 LUT2 の CUDA 実装が誤った式を使う（確認済み）

LUT2 特殊化の `NodeForward` / `NodeBackward` は LUT4 版の式を流用しており、
`W[0] * x10 * x00` のように 2 入力の積を 2 つ掛けている。forward・dW・dx は
x の値によらず誤り、入力 `[40]`・出力 `[30]` で host 版と dx が最大 1.45
ずれる。

BinaryBrain5 は任意の N で同じ式を使う。

### 22. CUDA 版の量子化が負の値を 0 方向に丸める（確認済み）

`Tensor::Quantize`（`DepthwiseDenseAffineQuantize` の `WQ`・`bQ` と入力の量子化）
は、host 版が `floor(v / scale + 0.5)` で丸めるのに対し、CUDA 版
（`kernal_Tensor_Quantize`）は `(int)(v / scale + 0.5)` で丸める。`int` への変換は
0 方向の切り捨てなので、負の値は 1 段階大きくなる（例: `-2.3` 段 → `-2` 段に
なるべきところが `-1` 段）。CUDA 版は `host_only` にしても、テンソルが GPU に
あれば使われる。重み 640 個の `MnistDifferentiableLutHls` で、出力が参照実装と
最大 0.086 ずれた。

BinaryBrain5 は CPU・GPU とも host 版の式で丸める。

### 23. `Cifar10DenseCnn.ipynb` の `depth=` パターンが深さ方向変調を使わない

学習パターンの `depth=3`・`depth=7`・`depth=15` は `frame_modulation_size`
だけを指定し、`depth_modulation_size` を渡していない。そのため `frame=3`・
`frame=7`・`frame=15` と同じ学習になり、深さ方向変調の比較になっていない。

BinaryBrain5 の `examples/cifar10_dense_cnn.py` は `depth=D` を
`depth_modulation_size=D`、`frame_modulation_size=1` として実行する。


### 24. `LossCrossEntropy` の損失に教師値 `t` が掛からない

`t > 0` のノードで、勾配は `dy = -t / y` なのに、損失は `-log(y)` を足す（`t` を
掛けない）。one-hot の教師では同じだが、ソフトラベルでは損失と勾配が食い違う。

BinaryBrain5 は損失を `-t log(y)` にする（one-hot では BinaryBrain4 と一致）。

### 25. `BitEncode` の CPU 版が入力を `[0, 1]` にクリップしない

CUDA 版（`bbcu_bit_BitEncode`）は `[0, 1]` にクリップしてから
`(int)(x * (2^bit_size - 1))` を求めるが、CPU 版はクリップしない。範囲外の入力では
`int` への変換結果が負や桁あふれになり、CPU と GPU で出力が違う。

BinaryBrain5 は CPU・GPU ともクリップする。

### 26. `InsertBitError` が入力バッファを書き換える（確認済み）

forward は受け取った `x_buf` をその場で書き換えて返し、backward も `dy_buf` を
書き換える。呼び出し元が持つ入力（前の層の出力や、別の層にも渡すバッファ）まで
ビット誤りが入る。`InsertBitError(1.0)` に `[1, 0, 1]` を通すと、元の
FrameBuffer が `[0, 1, 0]` になる。

BinaryBrain5 は新しいバッファに書き、入力は変えない。

### 27. `InsertBitError` が `mask_mode` を保存しない

`DumpObjectData` は `error_rate` だけを書くため、読み込んだ層は `mask_mode` が
生成時の値のまま残る（既定は `false`）。

修正版では保存形式をバージョン 2 にし、`error_rate` の後に `mask_mode`（bool）を
追加した。バージョン 1 のデータも読める（`mask_mode` は生成時の値のまま）。

BinaryBrain5 も同じバージョン 2 で保存し、バージョン 1・2 の両方を読む。

### 28. `Concatenate` が入力形状のリストをポインタごと保存する（確認済み）

`SaveValue(os, std::vector<indices_t>)` は汎用の `std::vector<T>` 版が選ばれ、
`std::vector` オブジェクト自体（ポインタ 3 つ、24 バイト）を生のまま書く。保存
データにはヒープのアドレスが入り、読み込むと不正なポインタを持つ vector になる
（未定義動作）。

BinaryBrain5 は同じバイト配置で、その 24 バイトを 0 で書く（BinaryBrain4 では空の
vector として読める）。読み込み時はこの部分を読み飛ばし、入力形状は次の forward で
決める。

### 29. `Concatenate` の host 版 backward が `cudaMemcpy` を使う

host 版（`汎用版`）の backward も `cudaMemcpy(..., cudaMemcpyDeviceToDevice)` で
コピーする。host メモリに対しては失敗し、CUDA なしのビルドではコンパイルできない。

BinaryBrain5 は host では memcpy、device では CUDA でコピーする。

### 30. Python の `Model.forward` にリストを渡すと `train` が無視される

`forward(x_buf, train)` は、`x_buf` がリストのとき `forward_multi(x_buf)` を
`train` なしで呼ぶため、常に学習モード（`train=True`）になる。

BinaryBrain5 の `Concatenate.forward` は `train` を渡す。

### 31. `MaxLut` / `AverageLut` の `binarize` / `binarize_input` が効かない（確認済み）

`MaxLut(create_t)` と `AverageLut(create_t)` のコンストラクタは
`create.binarize_input` と `create.binarize_output` をメンバに写さない。そのため
Python の `MaxLut(..., binarize=..., binarize_input=...)`・`AverageLut(...)` は
指定しても既定値（`binarize_input=false`、`binarize_output=true`）のままになる。
コマンド `binarize_input` / `binarize_output` で切り替えたときだけ効く。
確認結果: `AverageLut(binarize=False)` の出力は `±1` だった。

BinaryBrain5 はコンストラクタの引数をそのまま使う。

### 32. `MaxLut::GetLutTable` が多数決を返す

`GetLutTable` は `AverageLut` からコピーされたままで、入力のうち 1 の数が過半数の
ときに 1 を返す。`MaxLut` の forward（BIT 型は OR）とは違う関数になるので、
Verilog / HLS に出力した LUT が学習時の動作と一致しない。

BinaryBrain5 は OR（入力のどれかが 1 なら 1）を返す。

### 33. `MaxLut` の CPU 版 forward が最大値の初期値に `-1` を使う

CPU 版は最大値の初期値を `BB_BINARY_LO`（`-1`）とする。GPU 版は float の最小値を
使う。そのため全入力が `-1` 未満のとき、CPU 版だけ `-1` を返す。また CPU 版は
`binarize_input` を見ない。

BinaryBrain5 は CPU・GPU とも float の最小値から始め、`binarize_input` を使う
（2 値は BinaryBrain5 の規約どおり 0/1、しきい値 0.5）。

### 34. `DifferentiableLutBlock` が引数の `output_shape` を書き換える（確認済み）

`output_shape[0] *= 6` を引数のリストそのものに対して行う。そのため呼び出し側の
リストが `6 ** depth` 倍に変わり、同じリストで 2 つ目のブロックを作ると形が変わる。

BinaryBrain5 はコピーに対して計算する。

### 35. 量子化付きの層が入力バッファを書き換える（確認済み）

`DenseAffineQuantize` と `DepthwiseDenseAffineQuantize` の `Forward` は、
`input_bits > 0` のとき `x_buf.Quantize_inplace(...)` で入力を量子化する。
`FrameBuffer` はコピーしてもメモリを共有するため、呼び出し側のバッファ（前の層の
出力や、ユーザーが渡したデータ）が量子化された値に書き換わる。

BinaryBrain5 は量子化した値を新しいバッファに書く。

### 36. `BinaryToReal` の `output_shape` が Python の既定値では無視される（確認済み）

`SetInputShape` は `depth_integration_size > 0` のとき、出力ノード数が
`入力ノード数 × depth_integration_size` と等しくなければ出力形状を入力形状から
作り直す（`×` は `÷` の誤りと思われる）。Python の既定は
`depth_integration_size=1` なので、`BinaryToReal(output_shape=[4])` に 12 ノードを
入れると出力は `[12]` になる（指定が効くのは `depth_integration_size=0` のときだけ）。

BinaryBrain5 は `depth_integration_size > 1` ならそれに従い、そうでなければ
`output_shape` に従う。

### 37. Python の `Tensor` の統計メソッドがすべて例外になる（確認済み）

`tensor.py` の `sum`・`mean`・`var`・`std`・`min`・`max`・`isnan` は、core が返す
`float`（`isnan` は `bool`）を `Tensor(core_tensor=...)` で包む。そのため
`AttributeError: 'float' object has no attribute 'get_type'` で必ず失敗する。

BinaryBrain5 は `float`（`isnan` は `bool`）を返す。

### 38. `Tensor::Var` が分散ではなく二乗平均を返す（確認済み）

`Var()` は `(*this * *this).Mean()` で、平均を引いていない。`[1, 2, 3]` の
`var()` は `0.667` ではなく `4.667` になる（`Std()` も同じ値の平方根）。

BinaryBrain5 の `Tensor.var()` / `std()` は母分散（`numpy.var` と同じ）とその平方根を返す。

### 39. UINT8 の NumPy 変換が符号付きになる（確認済み）

core の `Tensor` の `numpy_uint8`・`set_numpy_uint8` と `FrameBuffer` の
`numpy_uint8` が `std::int8_t` で登録されている（`Tensor::Numpy<std::int8_t>`。
16〜64 ビットは正しい）。
`Tensor.from_numpy(np.array([200], np.uint8)).numpy()` は `int8` の `[-56]` になる。
BIT 型の `FrameBuffer.numpy()` も同じ理由で `int8` になる。

BinaryBrain5 は元の型（BIT の詰めたデータは `uint8`）で返す。

### 40. host_only の FP32 `Tensor` の `quantize` が停止する（確認済み）

`Quantize(Tensor_<float>)` は出力テンソル側の `IsDeviceAvailable()` で CUDA 版を
選ぶ。出力は host_only でないので、入力が host_only でも CUDA 版に進み、
`LockDeviceMemoryConst` が `BB_ASSERT(0)`（`Memory.h` 660 行）で止まる。

BinaryBrain5 の `quantize` は入力の置き場所によらず同じ計算（host 版の式）をする。

### 41. BIT 出力の `RealToBinary` の CUDA カーネルが出力範囲外に書き込む（確認済み）

`kernal_bit_RealToBinary_Forward` は、グリッドを丸めて増えた端数のスレッドも最後の
`y_ptr[y_unit] = y_bit` を実行する（範囲チェックがない）。たとえば `point_size` 784 を
`block.z` の倍数に切り上げた分のスレッドが、出力バッファの後ろのデバイスメモリに書き込む。
compute-sanitizer の memcheck で「Invalid __global__ write … after allocation」が 225 件出る。

デバイスメモリは `bbcuLocalHeap` のプールから再利用されるため、壊れる場所は確保の順序で
変わる。1 回目の forward は正しく、2 回目以降の forward で隣の層のデータが壊れて
結果が変わることがある。MNIST の LUT-CNN（`mom09`）のテスト 1 万枚では、GPU 推論の正解率が
0.9606（host 版は 0.9618）になり、6002 枚の出力が host 版と異なった。

修正後は memcheck の指摘が 0 件になり、GPU 推論の正解率は 0.9618 で host 版と同じになる。
GPU 版と host 版の出力に残る差は、`BinaryToReal` の計算順序による 1ulp 程度の差（GPU は
`sum*gain`、host は `sum/n`。最大 6e-8）だけで、argmax は 1 万枚すべて一致する。

BinaryBrain5 のカーネルは出力範囲を確認しており、この不具合はない（GPU 版の出力は host 版、
修正後の BinaryBrain4 と argmax がすべて一致する）。

### 42. 一部の層が forward のデータをスタックに積まない

BinaryBrain4 の層は、学習時の forward のデータを `PushFrameBuffer` でスタックに積み、
backward で `PopFrameBuffer` で取り出す。同じ層を 1 ステップで何度も通す（RNN の展開）
と、各 backward はそれぞれの forward のデータを使う。ところが次のデータはスタックに
積まず、最後の forward の値だけを持つ。

- `DifferentiableLutN` の BN のバッチ統計量（`m_mean`・`m_rstd`）と、
  `StochasticBatchNormalization` の `m_mean` など
- `Dropout` のマスク、`Softmax` の出力、`StochasticLutN`・`StochasticMaxPooling`・
  `MicroMlpAffine` の入力など、単一の `m_x_buf` / `m_y_buf` を使う層

そのため、これらの層を同じステップで複数回通すと、最後の forward 以外の backward が
誤った値で勾配を計算する（コードを読んで確認した。実行しての確認はしていない）。

BinaryBrain5 は、backward に使うデータ（BN の統計量やマスクを含む）をすべての層で
スタックに積む（`docs/layers.md`）。

### 43. `device="RTL"` などの Verilog 出力が `bb_lut` に無いパラメータを渡す（確認済み）

`ExportVerilog.h` の `ExportVerilog_LutModel`（`device` に `"RTL"` や Xilinx の
デバイスを指定したとき）は、`bb_lut` のインスタンスに `INIT_REG` パラメータを渡す。
しかし、BinaryBrain4 の `samples/verilog/mnist/common/bb_lut.v` にも、jelly の
各プロジェクトの `bb_lut.v`（7 個）にも、`INIT_REG` パラメータが無い。

このため、厳密なツールではエラーになり、出力した Verilog を動かせない。
例えば Verilator 5.052 は `PINNOTFOUND` エラーになる。

BinaryBrain5 は、出力の互換性を保つため、BinaryBrain4 と同じ Verilog を出力する。
その代わり、BinaryBrain5 の `examples/verilog/common/bb_lut.v` に、使わない
`INIT_REG` パラメータを追加した。`tests/test_verilog.py` で、`device=""` と
`"RTL"` の出力を Verilator、Icarus Verilog、xsim で動かし、BinaryBrain5 の推論と
一致することを確認している。

### 44. Verilog サンプルのシミュレーション設定が jelly の古いディレクトリを指す（確認済み）

`samples/verilog/mnist/*/` の iverilog、Verilator、xsim の設定ファイル
（`iverilog_cmd.txt`、`verilator_cmd.txt`、`xvlog_cmd.txt`）は、jelly のモジュールを
`jelly/rtl/library`、`jelly/rtl/image` などから探す。しかし、サブモジュールで
固定している jelly（70f97f69）では、これらは `jelly/rtl/v1/` の下に移動している。
このため、LUT-CNN とセグメンテーションのテストベンチは、jelly のモジュールが
見つからずに動かない。

BinaryBrain5 の `examples/verilog/` は `jelly/rtl/v1/` を探す（jelly は同じ
70f97f69 をサブモジュールとして固定している）。
