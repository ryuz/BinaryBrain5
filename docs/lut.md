# BinaryBrain4 互換 LUT ネットワーク（`binarybrain5.lut`）

`src/lut/`（Python では `binarybrain5.lut`）は、BinaryBrain4 の LUT-Network
の構成要素を **BinaryBrain4 と同じ数値仕様** で再実装したモジュールである。
既存の `binarybrain5.DifferentiableLut` などの簡易版演算子（`src/operators/`）
とは別物で、BinaryBrain4 のサンプルと結果を比較するときはこちらを使う。

## 構成要素

| 層 | BinaryBrain4 での対応 | 仕様 |
|---|---|---|
| `DifferentiableLut` | `DifferentiableLutN<6>` | 確率的 LUT + BatchNorm + 2 値化。既定値は Python 版と同じ（`connection='random'`, `batch_norm=True`, `momentum=0.0`, `gamma=0.3`, `beta=0.5`, `seed=1`, `N=6`） |
| `AverageLut` | `AverageLut` | 2 値化時は厳密な多数決（同数は 0。BIT 型と同じ）。backward は `dy/N` |
| `MaxPooling` | `MaxPooling` | 重なりなし窓、出力サイズは切り上げ。2 値の forward は OR、backward は窓内で最初に 1 の入力へ勾配を渡す（BIT 型と同じ） |
| `Convolution2d` | `Convolution2d` | im2col → 任意のサブネットワーク → col2im。`padding="valid"` のみ |
| `RealToBinary` | `RealToBinary` | 変調フレーム `f` は `(x - f/M)*M > 0.5`（= `x > (f+0.5)/M`） |
| `BinaryToReal` | `BinaryToReal` | `M` フレームの平均。backward は `dy/M` |
| `Sequential` | `Sequential` | 順に forward、逆順に backward |
| `OptimizerAdam` | `OptimizerAdam` | `lr_t = lr*sqrt(1-β2^t)/(1-β1^t)`、`p -= lr_t*m/(sqrt(v)+1e-7)`。更新後に勾配をクリア |

2 値は F32 フレームバッファ上の `0.0` / `1.0` で表す。BinaryBrain4 の BIT 型
と同じ意味であり、BinaryBrain4 の FP32 型の 2 値表現（`-1` / `+1`）は使わない
（理由は「BinaryBrain4 の不整合」を参照）。

## 使い方（Python）

```python
import binarybrain5 as bb
import binarybrain5.lut as lut

net = lut.Sequential([
    lut.RealToBinary(frame_modulation_size=7),
    lut.Convolution2d(lut.Sequential([
        lut.DifferentiableLut([36 * 6], connection="random"),
        lut.AverageLut([36], connection="serial"),
    ]), filter_size=(3, 3)),
    lut.MaxPooling(filter_size=(2, 2)),
    # ...
    lut.BinaryToReal(frame_integration_size=7),
])
net.set_input_shape([1, 28, 28])

optimizer = lut.OptimizerAdam()
optimizer.set_model(net)

y = net.forward(x_buf, train=True)        # x_buf: bb.FrameBuffer
dy = loss.calculate(y, t_buf, mini_batch_size=64)
net.backward(dy)
optimizer.update()
```

層オブジェクトはコンテナに入れた後も同じ実体を指す（`Arc<Mutex<…>>`）ので、
`DifferentiableLut.W()`、`dW()`、`get_node_connection_index()`、
`set_W()`、`set_node_connection_index()` で途中の状態を読み書きできる。

入力フレームバッファが device 上にある（`host_only=False` で作成し CUDA が
使える）場合は GPU で、host のみの場合は CPU（フレーム方向にマルチスレッド）
で実行する。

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
パラメータ（W, dW, Adam の状態）と 64 パターン単位の小さな計算は host に置き、
フレーム数に比例する処理（パターン計算、表引き、出現数・勾配和の集計、
dx の scatter、im2col など）を GPU で行う。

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

## BinaryBrain4 の不整合（参考）

- `DifferentiableLut` で BN なし・2 値モードのとき、CPU と BIT 型 CUDA は出力を
  2 値化するが、FP32 型 CUDA カーネル（`bbcu_fp32_StochasticLut_Forward`）は
  `[0,1]` にクリップするだけで 2 値化しない。BinaryBrain5 は CPU/BIT の仕様に
  従う。
- FP32 型では `RealToBinary`・`AverageLut` は 2 値を `±1` で扱うが、
  `DifferentiableLut` は `0/1` を出力するため、FP32 型で
  `DifferentiableLut → AverageLut` とつなぐと実質 OR になる。BIT 型では整合
  している。BinaryBrain5 は BIT 型の仕様（0/1、多数決）に従う。
- `MaxPooling` の backward は、窓内がすべて 0 のとき BIT 型では勾配を捨て、
  FP32 型では先頭要素に渡す。BinaryBrain5 は BIT 型に従う。
- Python の `DifferentiableLut` の既定 `momentum=0.0` は C++ の既定値 0.9 と
  異なる。0.0 では推論時の BN 統計が最後のミニバッチだけで決まる。
  BinaryBrain5 は Python 版の既定値に合わせている。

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
エポックごとのばらつき（±0.006 程度）は、Python 既定の `momentum=0.0` により
推論用 BN 統計が最後のミニバッチだけで決まるためで、Ver4 の .py 実行ログ
（0.925〜0.957）と同じ性質。

## 性能（MNIST LUT-CNN、ミニバッチ 64、RTX PRO 2000 Blackwell）

| 実装 | 学習速度 |
|---|---|
| BinaryBrain4 GPU（BIT 型） | 4.27 it/s |
| BinaryBrain5 GPU | 約 5.1 it/s |
| BinaryBrain4 CPU（host_only） | 16 枚のミニバッチで forward 15.7 s / backward 302 s |
| BinaryBrain5 CPU（6 コア） | 16 枚のミニバッチで forward 約 1 s / backward 約 1.6 s |
