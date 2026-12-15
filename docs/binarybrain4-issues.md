# BinaryBrain4 の不具合・不整合

BinaryBrain5 への移植中に見つけた BinaryBrain4（4.3.2）の不具合と、型や実装による
動作の不整合をまとめる。各項目の最後に BinaryBrain5 の扱いを書く。

「確認済み」は、BinaryBrain4 を実行して現象を再現したもの。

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

BinaryBrain5 では保存形式の実装時に全パラメータを保存する。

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

BinaryBrain5 は CPU・BIT 型の仕様に従う。

### 6. FP32 型での 2 値の表現が層によって違う

FP32 型では `RealToBinary`・`AverageLut` は 2 値を `±1` で扱うが、
`DifferentiableLut` は `0/1` を出力する。そのため FP32 型で
`DifferentiableLut → AverageLut` とつなぐと、多数決ではなく実質 OR になる。
BIT 型では整合している。

BinaryBrain5 は LUT 層の 2 値を BIT 型の仕様（`0/1`、多数決）にそろえる。

### 7. `MaxPooling` の backward が型で異なる

窓内がすべて 0 のとき、BIT 型は勾配を捨て、FP32 型は先頭要素に渡す。

BinaryBrain5 は `fw_dtype` に応じて両方を実装する（既定は FP32 型）。

### 8. `BatchNormalization` の `rstd` が CUDA と host で異なる

CUDA は `1/sqrt(var + 1e-7)` に Newton 補正を 1 回かけるが、補正式には
`var + 1e-7` ではなく `var` を使う。host 版は補正しない。差は通常 1 ulp 程度だが、
`var` が `1e-7` に近いときは大きくなる。

BinaryBrain5 は CPU・GPU とも `1/sqrt(var + 1e-7)` を使う。

### 9. Python の `DifferentiableLut` の既定 `momentum` が C++ と異なる

Python の既定は `0.0`、C++ の既定は `0.9`。`0.0` では推論用の BN 統計が最後の
ミニバッチだけで決まり、テスト精度がエポックごとにばらつく原因になる。

BinaryBrain5 は Python 版の既定値（`0.0`）に合わせる。

### 10. `BinaryLut` の FP32 型 forward が `x != 0` で 2 値化する

FP32 型の `BinaryLutN` は、入力が `0` 以外なら 1 とする。FP32 型の 2 値を
`±1` で表す層（`RealToBinary` など、6 を参照）から入力すると、`-1` も 1 に
なり、`BinaryLut` の出力がほぼ固定される。

BinaryBrain5 は `x > 0.5` を 1 とする。0/1 の入力では BinaryBrain4 と同じ結果
になる。

### 11. LUT テーブル化（`ForwardNode`）と推論で BN の ε の扱いが違う

`DifferentiableLutN::ForwardNode` は `rstd = 1/sqrt(running_var)` で ε を
加えない。一方、通常の推論は `1/sqrt(running_var + 1e-7)` を使う。そのため
`running_var` が非常に小さいノードでは、`BinaryLut` や Verilog に変換した結果が、
変換前の推論と一致しない場合がある。MNIST の学習済みネットワークでは差は
出なかった。

BinaryBrain5 は、Verilog とテーブルを BinaryBrain4 と一致させるため、
`ForwardNode` と同じく ε なしで計算する。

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
