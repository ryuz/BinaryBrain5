[English version](README.en.md)

# BinaryBrain Version 5<br> --binary neural networks platform for LUT-networks

## 概要

BinaryBrain は、主に当サイトが研究している LUT（Look-up Table）-Network を実験する
ために作成したディープラーニング用のプラットフォームです。

FPGA の LUT を、Stochastic 計算に由来する微分可能回路記述（differentiable circuit
description）で直接学習させることで、高い密度で FPGA に実装できるネットワークの学習を
目指しています。

LUT-Network の評価を目的に作成していますが、それ以外の用途にも利用できます。

主な特徴は次のとおりです。

- FPGA 回路のディープラーニング学習を主なターゲットにしている
- 微分可能 LUT モデルにより、FPGA の回路素子である LUT を直接学習できる
- 極めて軽量で低遅延な FPGA 用のソース（Verilog）を出力できる
- バイナリネットワークでありながら、バイナリ変調（Stochastic 計算）により回帰分析や
  Autoencoder などの多値出力が可能
- Python でネットワークを記述して学習できる（Rust からも利用可能）
- GPU（CUDA）に対応しており、高速に学習できる

BinaryBrain5 は、C++ で書かれた [BinaryBrain Version 4](https://github.com/ryuz/BinaryBrain)
を Rust で作り直したものです。Python API・保存ファイル・Verilog 出力は Version 4 と
互換性があり、学習も高速になっています（[BinaryBrain5 について](#binarybrain5-について)）。


## 微分可能回路記述（differentiable circuit description）

デジタル回路は 0 か 1 の値しかとらないため、通常は微分することができません。

一方で、入出力を 0 や 1 ではなく「1 になる確率」としてアナログ的に扱う手法があり、
Stochastic 計算と呼ばれます。ニューラルネットワークは学習の中で多くの対象の尤度を
扱うため、この考え方と相性がよいと言えます。

Stochastic 計算では、例えば AND ゲートは 2 つの入力が同時に 1 になる確率、すなわち
確率の乗算器として振る舞います。このように、すべてのデジタル回路を Stochastic 計算に
置き換えることができます。

![stochastic_and.png](docs/images/stochastic_and.png "Stochastic AND")

FPGA は、LUT と呼ばれる小さなメモリと、このメモリの出力を選ぶ回路の集合体です。
メモリの内容を書き換えることで、プログラマブルな回路を実現します。この LUT 回路を
微分可能回路記述に置き換え、メモリにあたる部分を学習対象の重み係数として学習する
ネットワークが LUT-Network です。

BinaryBrain は、LUT-Network が学習可能であることを実証するために作られたプラット
フォームです。


## 性能紹介

フルバイナリネットワークで、遅延数ミリ秒（1000 fps）での画像認識の例です。

![fpga_environment.jpg](docs/images/fpga_environment.jpg "sample's photo image")
![block_diagram.png](docs/images/block_diagram.png "sample's block diagram")

下記のような微小なリソース量で動作します（Xilinx XC7Z020。BinaryBrain Version 4 で
学習したネットワークでの実測）。
例えば MNIST の Simple DNN では、ニューラルネットワーク部分はわずか 1,460 個の LUT で
88% の認識率になります。1024-360-60-10 の 4 層構造で、200 MHz で動かせば 4 サイクル
（20 ns）で認識が終わります。

![fpga_resource.png](docs/images/fpga_resource.png "FPGA resource")

パーセプトロンとは異なる、下記のネットワークモデルが利用できます
（もちろん従来のパーセプトロンモデルも利用できます）。

![differentiable-lut_model.png](docs/images/differentiable-lut_model.png "Differentiable LUT model")

下記のようなリアルタイムのセマンティックセグメンテーションも実現できています。

[![セマンティックセグメンテーション](https://img.youtube.com/vi/f78qxm15XYA/0.jpg)](https://www.youtube.com/watch?v=f78qxm15XYA)


## LUT-Network とは？

### デザインフロー

FPGA の回路は LUT で構成されています。BinaryBrain は、この LUT を直接学習させます。

![LutNet_design_flow.png](docs/images/LutNet_design_flow.png "design flow")

BinaryBrain5 では、学習から RTL シミュレーションまでを次の流れで行えます
（[docs/fpga.md](docs/fpga.md)）。

1. Python で LUT-Network を記述して学習する（CPU / GPU）
2. 学習した `DifferentiableLut` を、推論専用の `BinaryLut`（LUT のテーブル）に変換する
3. Verilog を出力する（全結合は LUT の組み合わせ回路かパイプライン、畳み込みは
   AXI4-Stream の画像処理モジュール）。C++ 高位合成（HLS）用のソースも出力できる
4. RTL シミュレーション（Verilator、Icarus Verilog、Vivado xsim）で、出力が
   BinaryBrain5 の推論とビット単位で一致することを確かめる

### 特徴

ソフトウェアの最適化技法に、入力の組み合わせすべてについて計算済みの結果を表に
しておく「テーブル化」があります。

バイナリネットワークでは、各層の入出力が 2 値化されています。例えば 32 入力・32 出力の
層なら、32 ビットで表せる 4G ビットのテーブルを 32 個持てば、その間がどんな計算で
あってもテーブル化できます。4G ビットでは大きすぎますが、テーブルの大きさは入力数の
2 のべき乗なので、6 入力程度であればたった 64 ビットのテーブルに収まります。

そこで、ネットワークを少ない入力数の単位に細分化し、小さなテーブルをたくさん並べて
ネットワークを記述しようというのが LUT-Network です。FPGA はハードウェア素子として
LUT を大量に持ち、そのテーブルを書き換えてあらゆる回路を実現しています。特に
ディープラーニングに使われる大規模な FPGA では、4〜6 入力の LUT が主流です。

「テーブルを引く」ことを微分して逆伝搬で学習させる、というと不思議に思われるかも
しれません。しかし、テーブルを引くことは、回路としてはメモリをマルチプレクサで選ぶ
ことにすぎません。デジタル回路は AND や OR などの論理回路で、これらは Stochastic 計算に
当てはめると乗算などの一般的な計算に帰着します。Stochastic 計算を行うには演算対象が
確率的でなければなりませんが、ディープラーニングで扱う値はもともと「もっともらしさ
（尤度）」であり、バイナリ化しても失われるものではありません。

BinaryBrain では、4〜6 入力の LUT を使ったネットワークを逆伝搬で直接学習させます。
これにより、GPU 向けのネットワークを FPGA に移植するよりもはるかに高い効率で実行できる
ネットワークが得られます。LUT は単独で XOR を表現できるなど、パーセプトロンのモデルより
高密度な演算ができます。また、2 入力の LUT は、デジタル LSI の基本ゲート素子そのもの
なので、ASIC 設計にも応用できる可能性があります。

結合数が LUT の入力数で制限されるため疎結合になりますが、それ以外の点では従来並みの
学習能力を持ち、推論では特に FPGA で高い性能を発揮します。

### Stochastic-LUT 演算

LUT は回路としては単なるマルチプレクサなので、一度デジタル回路として考えたあとで
Stochastic 計算に置き換えると、下記のような微分可能な計算で表せます。

![stochastic_lut.png](docs/images/stochastic_lut.png "Stochastic LUT")

$n$ 入力の LUT で、入力 $x_i$ を「入力 $i$ が 1 である確率」、テーブルの値 $W_k$ を
「テーブルの $k$ 番目の値が 1 である確率」とすると、出力 $y$（出力が 1 である確率）は
次のようになります（$k_i$ は $k$ の第 $i$ ビット）。

$$
y = \sum_{k=0}^{2^n-1} W_k \prod_{i=0}^{n-1} x_i^{k_i} (1 - x_i)^{1 - k_i}
$$

$y$ は $W_k$ と $x_i$ のどちらについても微分できるので、逆伝搬で学習できます。入力どうしに
相関がなく、純粋に確率として扱える範囲では正しく機能し、ネットワーク全体を、出力が
一定の確率で 1 になるように学習させられます。テーブルの値を 2 値化して学習すれば、
学習後のテーブルはそのまま LUT の内容になります。

### Differentiable-LUT モデル

Stochastic-LUT の計算を、Stochastic 性を持たないデータにも広く使えるようにしたのが
Differentiable-LUT モデルです。Stochastic-LUT の後に Batch Normalization と 2 値化
活性化（forward は `x > 0.5` で 0/1、backward は hard-tanh）を置きます
（「性能紹介」の Differentiable LUT model の図）。推論時には、BN と 2 値化をまとめて
1 つの LUT の内容に変換できるので、学習したノード 1 つが FPGA の LUT 1 つにそのまま
対応します。

BinaryBrain の `DifferentiableLut` は、下記の 3 つの使い方に対応しています。

![differentiable_lut_app.png](docs/images/differentiable_lut_app.png "Differentiable LUT applications")

- Stochastic な値を扱うネットワークの学習
- 非バイナリ（FP32 など）の疎結合ネットワーク。従来のパーセプトロンより高性能に機能する
- バイナリ疎結合ネットワーク。LUT に置き換えられるモデルとして学習する

入力のつなぎ方（`connection`）は、ランダム（`random`）、順番（`serial`）、同じチャネル
内から選ぶ `depthwise`、同じ画素位置のチャネルから選ぶ `pointwise` から選べます。
`Convolution2d` は任意のサブネットワークをフィルタにできるので、LUT だけで畳み込み
ネットワーク（LUT-CNN、MobileNet 型の LUT-CNN など）を構成できます。また、2 値化した
全結合層で学習したあと 1 層ずつ LUT に置き換える蒸留（`Switcher`）にも対応しています。

### バイナリ変調モデル

BinaryBrain は、バイナリ変調したデジタル値を扱えます。変調をかけずに普通のバイナリ
ネットワークを学習することももちろんできますが、その場合は 2 値しか扱えないため、
回帰分析などの多値のフィッティングが困難になります。

バイナリ変調モデルは下記のとおりです。

![modulation_model.png](docs/images/modulation_model.png "modulation model")

特に難しい話ではなく、D 級アンプ（デジタルアンプ）や 1 ビット ADC など、広く使われて
いるバイナリ変調の応用にすぎません。デジタルアンプは内部では 2 値を扱っているのに、
人間の耳にはアナログの美しい音として聞こえます。

バイナリ変調では、量子化するときに高い周波数でオーバーサンプリングすることで、元の
情報を劣化させずにバイナリ信号の中に収めます。元の多値に従った確率で 0 と 1 をとる
確率変数に変換して扱う、すなわち Stochastic 性を与えるものと理解できます。
BinaryBrain では `RealToBinary`（変調）と `BinaryToReal`（積分）がこれにあたります。

下記は、通常の Dense CNN の ReLU を 2 値化に置き換え、入力もバイナリ化してフル
バイナリネットワークにしたものでの実験結果です。binary_x1 は変調なし、binary_x3〜x31
は 3〜31 倍のオーバーサンプリングです。回路の規模は変わらず、同じ回路に変調したデータを
より高いフレームレートで通すだけで、認識率が回復します。

![binary_modulation.png](docs/images/binary_modulation.png "binary modulation")

この技術により、入力から出力まですべての層がバイナリのネットワークで、Autoencoder の
ような多値出力も扱えます（下記は MNIST の Autoencoder）。

![autoencoder_mnist.png](docs/images/autoencoder_mnist.png "autoencoder")

### LUT-Network の歴史

活性化をバイナリ化すると FPGA に適したネットワークになりますが、従来の全結合層を
FPGA 向けに合成すると、下記のように複数の LUT がカスケードされた回路になります。

![dense_affine.png](docs/images/dense_affine.png "dense affine")

接続数を 6 に制限するなど超疎結合にすれば、下記のように疎な LUT が生成されます。
しかし、これでは例えば XOR を学習できないなど、LUT の表現能力を使い切れません。

![sparse_affine.png](docs/images/sparse_affine.png "sparse affine")

そこで、中間層を持つ多層パーセプトロンを LUT 1 つの学習に使う Micro-MLP を考案しました。
学習の計算時間やメモリ消費は大きいものの、LUT の性能を活かしたネットワークが作れる
ようになりました。

![micro_mlp.png](docs/images/micro_mlp.png "micro MLP")

そして現在の微分可能（Differentiable）な LUT モデルに至り、Micro-MLP より省メモリで
高速な学習ができるようになりました。

![differentiable_lut.png](docs/images/differentiable_lut.png "differentiable LUT")


## BinaryBrain5 について

BinaryBrain5 は、BinaryBrain Version 4（C++ / CUDA / pybind11）を Rust と PyO3 で
作り直したものです。

- **互換性**: Python のクラス名と引数は Version 4 と同じで、`import binarybrain as bb` を
  `import binarybrain5 as bb` に置き換えるだけで動きます。数値計算は乱数を除いて
  Version 4 と一致させています。保存ファイル（`.bb_net`）は相互に読み書きでき、
  Verilog と HLS の出力は Version 4 と同じ文字列です
  （[docs/compatibility.md](docs/compatibility.md)）。
- **検証**: Verilog サンプル 4 種（LUT-MLP、LUT-CNN、セマンティックセグメンテーション、
  セグメンテーションと分類）を RTL シミュレーションし、BinaryBrain5 の推論と
  ビット単位で一致することを確かめています（[docs/fpga.md](docs/fpga.md)）。
- **速度**: 同じネットワークの 1 エポックの学習時間です（GPU、RTX PRO 2000 Blackwell。
  [docs/samples.md](docs/samples.md)、[docs/layers.md](docs/layers.md)）。

| サンプル | BinaryBrain5 | Version 4 |
|---|---|---|
| MNIST LUT-MLP | 1.7 s | 5.3 s |
| MNIST LUT-CNN | 80 s | 約 219 s |
| MNIST 確率的 LUT-CNN | 16 s | 約 110 s |
| MNIST MobileNet 型 LUT-CNN | 180 s | 515 s |
| CIFAR-10 LUT-CNN | 558 s | 1190 s |

- **Version 4 の不具合**: 移植の過程で見つかった Version 4 の不具合は再現せず、
  [docs/binarybrain4-issues.md](docs/binarybrain4-issues.md) にまとめています。


## 使い方

### ビルド

Rust（stable）と Python 3、[maturin](https://www.maturin.rs/) が必要です。GPU を使う
場合は CUDA Toolkit も必要です（[docs/cuda.md](docs/cuda.md)）。

```bash
git clone --recursive https://github.com/ryuz/BinaryBrain5.git
cd BinaryBrain5
pip install maturin numpy

maturin develop --release                          # CPU 版
maturin develop --release --features cuda,python   # CUDA 版
```

`--recursive` は、Verilog サンプルが使う [jelly](https://github.com/ryuz/jelly) を
取得するためのものです（学習だけなら不要です）。Rust のテストは `cargo test` で
実行できます。

### MNIST サンプル

```bash
python examples/mnist_differentiable_lut_simple.py --data-path ./data   # LUT-MLP
python examples/mnist_lut_cnn.py --data-path ./data                     # LUT-CNN
```

MNIST が `--data-path` に無ければダウンロードします。`--device cpu` で CPU 実行、
`--smoke` で少数データでの動作確認になります。ほかのサンプル（確率的 LUT、MobileNet 型、
Autoencoder、セマンティックセグメンテーション、CIFAR-10 など）と学習結果は
[docs/samples.md](docs/samples.md) にあります。

LUT-MLP のネットワークは次のように書きます。

```python
import binarybrain5 as bb

net = bb.Sequential([
    bb.RealToBinary(frame_modulation_size=15),    # バイナリ変調
    bb.DifferentiableLut([6 * 6 * 64]),
    bb.DifferentiableLut([6 * 64]),
    bb.DifferentiableLut([64]),
    bb.DifferentiableLut([6 * 6 * 10]),
    bb.DifferentiableLut([6 * 10]),
    bb.DifferentiableLut([10]),
    bb.BinaryToReal(frame_integration_size=15),   # 多値に戻す
])
net.set_input_shape([1, 28, 28])

loss = bb.LossSoftmaxCrossEntropy()
optimizer = bb.OptimizerAdam()
optimizer.set_variables(net.get_parameters(), net.get_gradients())

y = net.forward(x_buf, train=True)
net.backward(loss.calculate(y, t_buf))
optimizer.update()
```

### Verilog の出力と RTL シミュレーション

```bash
D=examples/verilog/mnist_lut_simple
python examples/mnist_differentiable_lut_simple.py --data-path ./data \
    --verilog $D/MnistLutSimple.v --readmemb $D/mnist_test.txt \
    --rtl-expect $D/mnist_test_expect.txt
python $D/run_sim.py --simulator verilator
```

学習したネットワークを Verilog に出力し、RTL シミュレーションの出力を BinaryBrain5 の
推論と照合します。手順の詳細と、LUT-CNN・セグメンテーションの例は
[docs/fpga.md](docs/fpga.md) にあります。


## ドキュメント

ドキュメントは <https://ryuz.github.io/BinaryBrain5/> で読めます（ソースは `docs/`。
英語版は <https://ryuz.github.io/BinaryBrain5/en/>）。
LUT-Network の理論は「[はじめに](https://ryuz.github.io/BinaryBrain5/introduction.html)」に、
もう少し詳しく書いています。

| ドキュメント | 内容 |
|---|---|
| [docs/layers.md](docs/layers.md) | 層の一覧と仕様 |
| [docs/samples.md](docs/samples.md) | サンプルと学習結果 |
| [docs/fpga.md](docs/fpga.md) | 保存・読み込み、`BinaryLut`、Verilog / HLS 出力、RTL シミュレーション |
| [docs/compatibility.md](docs/compatibility.md) | BinaryBrain Version 4 との互換性 |
| [docs/rust-api.md](docs/rust-api.md) | Rust からの利用 |
| [docs/cuda.md](docs/cuda.md) | CUDA の対応状況 |
| [docs/design.md](docs/design.md) | 内部設計 |
| [docs/known-issues.md](docs/known-issues.md) | 既知の制約 |
| [docs/binarybrain4-issues.md](docs/binarybrain4-issues.md) | BinaryBrain Version 4 の不具合一覧 |


## 発表

### ICCE-Berlin 2019

[@FIssiki](https://twitter.com/fissiki) 様の多大なるご協力のもと、ICCE-Berlin 2019 にて
発表しました。

R. Fuchikami and F. Issiki, "Fast and Light-weight Binarized Neural Network Implemented
in an FPGA using LUT-based Signal Processing and its Time-domain Extension for Multi-bit
Processing," 2019 IEEE 9th International Conference on Consumer Electronics
(ICCE-Berlin), pp. 120-121, 2019.
<[IEEE Xplore](https://ieeexplore.ieee.org/document/8966187)>
<[slide](https://www.slideshare.net/ryuz88/fast-and-lightweight-binarized-neural-network-implemented-in-an-fpga-using-lutbased-signal-processing-and-its-timedomain-extension-for-multibit-processing)>

引用する場合は次をお使いください。

```bibtex
@inproceedings{fuchikami2019lutnet,
  author    = {Fuchikami, Ryuji and Issiki, Fumio},
  title     = {Fast and Light-weight Binarized Neural Network Implemented in an {FPGA}
               using {LUT}-based Signal Processing and its Time-domain Extension
               for Multi-bit Processing},
  booktitle = {2019 IEEE 9th International Conference on Consumer Electronics (ICCE-Berlin)},
  pages     = {120--121},
  year      = {2019},
  doi       = {10.1109/ICCE-Berlin47944.2019.8966187}
}
```

### fpgax #11 + TFUG ハード部：DNN 専用ハードについて語る会（2019/02/02）

<https://fpgax.connpass.com/event/115446/>


## ライセンス

Copyright (C) 2018-2026 by Ryuji Fuchikami

BinaryBrain5 は次のデュアルライセンスで提供しています。

- [PolyForm Small Business License 1.0.0](LICENSE.md): 個人と小規模事業者が無償で利用できます
  （従業員と業務委託者が合わせて 100 人未満、かつ前年度の総収入が 1,000,000 米ドル未満）。
- 商用ライセンス: 上の条件に当たらない企業・組織向けです。
  [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) を参照してください。

バイナリに含まれる第三者のソフトウェアのライセンスは
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) にまとめています。


## 作者情報

渕上 竜司（Ryuji Fuchikami）

- e-mail : ryufuchi@gmail.com
- github : https://github.com/ryuz/
- web-site : https://rtc-lab.com/
- blog : https://blog.rtc-lab.com/
- X(twitter) : https://x.com/ryuz88/
- facebook : https://www.facebook.com/ryuji.fuchikami/
- linkedin : https://www.linkedin.com/in/ryujifuchikami/


## 参考にさせて頂いた情報

- バイナリニューラルネットとハードウェアの関係<br>
  https://www.slideshare.net/kentotajiri/ss-77136469
- BinaryConnect: Training Deep Neural Networks with binary weights during propagations<br>
  https://arxiv.org/pdf/1511.00363.pdf
- Binarized Neural Networks<br>
  https://arxiv.org/abs/1602.02505
- Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1<br>
  https://arxiv.org/abs/1602.02830
- XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks<br>
  https://arxiv.org/abs/1603.05279
- Xilinx UltraScale Architecture Configurable Logic Block User Guide<br>
  https://japan.xilinx.com/support/documentation/user_guides/ug574-ultrascale-clb.pdf
