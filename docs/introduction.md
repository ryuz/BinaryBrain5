# はじめに

## BinaryBrain とは

BinaryBrain は、主に当サイトが研究している LUT（Look-up Table）-Network を実験する
ために作成したディープラーニング用のプラットフォームです。LUT-Network の評価を目的に
作成していますが、それ以外の用途にも利用できます。

主な特徴は次のとおりです。

- ニューラルネットワークの FPGA 化を主なターゲットにしている
- 独自の Differentiable-LUT モデルにより、LUT の性能を最大限に引き出す学習ができる
- バイナリネットワークでありながら、バイナリ変調により Autoencoder や回帰分析が可能
- 学習したネットワークを、極めて軽量で低遅延な Verilog として出力できる
- Python でネットワークを記述して学習できる（Rust からも利用可能）
- GPU（CUDA）に対応している

基本的な使い方は、Python でネットワークを記述して学習し、その結果を Verilog などに
出力して FPGA に組み込む、というものです（[クイックスタート](quick-start.md)）。

BinaryBrain5 は、C++ で書かれた
[BinaryBrain Version 4](https://github.com/ryuz/BinaryBrain) を Rust で作り直した
ものです。Version 4 との関係は[互換性](compatibility.md)にまとめています。


## LUT-Network とは

### 概要

LUT-Network とは、パーセプトロンのモデルの代わりに LUT（ルックアップテーブル）の
モデルを使うディープニューラルネットワークです。重みの乗算の代わりにテーブルを引く
ので、パーセプトロンでは学習できない XOR のようなパターンも柔軟に学習できます。
乗算を使わないため、低性能な計算環境でも高速に推論できます。

特にこれをバイナリ化した Binary LUT-Network は、FPGA の LUT に直接変換できるため、
極めて高い演算効率を実現できます。さらに、バイナリ化の弱点をバイナリ変調で補います。

- 入力の初段からフルバイナリのネットワークにでき、効率が高い
- 出力を多値に戻せるため、回帰分析や Autoencoder などにも適用できる
- FPGA では 1 層の計算が 1 サイクルで終わるため、ナノ秒単位で認識できる
- 安価で低消費電力な小型 FPGA から適用できる

高価な乗算器アレイが要らないので、電力、リアルタイム性、コストが課題となる
エッジコンピューティングで、ちょっとした認識を実現するのに適しています。

### デザインフロー

FPGA の回路は LUT で構成されています。BinaryBrain は、この LUT を直接学習させます。

![LUT-Network のデザインフロー](images/LutNet_design_flow.png)

1. Python で LUT-Network を記述し、CPU または GPU で学習する
2. 学習した `DifferentiableLut` を、推論専用の `BinaryLut`（LUT のテーブル）に変換する
3. Verilog（または C++ 高位合成用のソース）を出力する
4. FPGA の開発ツールで論理合成する。出力した Verilog は、RTL シミュレーションで
   BinaryBrain の推論とビット単位で一致することを確かめられる（[FPGA 向け出力](fpga.md)）

### テーブル化という考え方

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

LUT は単独で XOR を表現できるなど、パーセプトロンより高密度な演算ができます。
また、2 入力の LUT はデジタル LSI の基本ゲート素子そのものなので、ASIC 設計にも
応用できる可能性があります。結合数が LUT の入力数で制限されるため疎結合になりますが、
それ以外の点では従来並みの学習能力を持ち、推論では特に FPGA で高い性能を発揮します。


## Differentiable-LUT モデル

LUT のテーブル参照を誤差逆伝搬で学習させる、というと奇妙に感じられるかもしれません。
デジタル回路は AND や OR などの組み合わせ回路で実現されるので、そのままでは微分して
逆伝搬することはできません。

しかし、機械学習で扱う値の多くは尤度であり、一定の条件のもとでは、デジタル回路は
Stochastic 計算に置き換えても機能します。ここに着想を得て、FPGA の LUT 回路を微分し、
テーブルの中身を学習できるようにしたうえで、なるべく広い条件で使えるよう工夫したものが
Differentiable-LUT モデルです。

### Stochastic 計算

Stochastic 計算とは、0/1 が確率的に入力されるデジタル回路が、その確率値に対して
乗算などの演算子として働くことに着目したものです。例えば AND ゲートは、確率値に
対しては乗算器として働きます。

![Stochastic 計算による AND](images/stochastic_and.png)

後述するバイナリ変調は、データを確率的な 0/1 の列に変換するので、Stochastic 計算を
用いたモデルを有効に機能させることにも役立ちます。

### Stochastic-LUT 演算

LUT は回路としては単なるマルチプレクサなので、一度デジタル回路として考えたあとで
Stochastic 計算に置き換えると、微分可能な計算で表せます。

![Stochastic-LUT](images/stochastic_lut.png)

$n$ 入力の LUT で、入力 $x_j$ を「入力 $j$ が 1 である確率」、テーブルの値 $W_k$ を
「テーブルの $k$ 番目の値が 1 である確率」とします。出力が 1 になる確率 $y$ は、
テーブルの各エントリが選ばれる確率で $W_k$ を重み付けした和になります（$k_j$ は $k$ の
第 $j$ ビット）。

$$
y = \sum_{k=0}^{2^n-1} W_k \prod_{j=0}^{n-1} x_j^{k_j} (1 - x_j)^{1 - k_j}
$$

$y$ は $W_k$ についても $x_j$ についても多項式なので微分でき、逆伝搬で学習できます。

$$
\frac{\partial y}{\partial W_k} = \prod_{j=0}^{n-1} x_j^{k_j} (1 - x_j)^{1 - k_j}, \qquad
\frac{\partial y}{\partial x_j} = \sum_{k=0}^{2^n-1} (2 k_j - 1) \, W_k \prod_{i \ne j} x_i^{k_i} (1 - x_i)^{1 - k_i}
$$

入力どうしに相関がなく、純粋に確率として扱える範囲では正しく機能し、ネットワーク
全体を、出力が一定の確率で 1 になるように学習させられます。

### Differentiable-LUT モデルの全体像

Stochastic-LUT の計算を、Stochastic 性を持たないデータにも広く使えるようにしたのが
Differentiable-LUT モデルです。Stochastic-LUT の後に Batch Normalization と 2 値化
活性化を置きます。

![Differentiable-LUT モデル](images/differentiable-lut_model.png)

`DifferentiableLut` の 2 値モード（既定）の forward は次のとおりです。

1. 2 値の入力を確率に写す。入力が 1 なら $x_j = 0.5 + b$、0 なら $x_j = 0.5 - b$
   （$b$ は既定 0.25）。
2. Stochastic-LUT で $y$ を計算する。
3. Batch Normalization: $\hat{y} = \gamma \dfrac{y - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$
   （既定 $\gamma = 0.3$、$\beta = 0.5$、$\epsilon = 10^{-7}$）。学習時はミニバッチの統計、
   推論時は移動平均の統計を使う。
4. 2 値化: $\hat{y} > 0.5$ なら 1、そうでなければ 0。backward では hard-tanh
   （$0 < \hat{y} < 1$ の範囲だけ勾配を通す）として扱う。

テーブル $W$ は $N(0.5, 0.01)$ で初期化し、更新のたびに $[0, 1]$ に切り詰めます。

### 推論時の LUT への変換

2 値モードでは、ノードの入力は $2^n$ 通りのパターンしかとりません。推論時の
Batch Normalization は固定の 1 次関数なので、それぞれのパターンについて上の 1〜4 を
計算すれば、ノードの出力は $2^n$ ビットの表として完全に書き表せます。

つまり、Stochastic-LUT、Batch Normalization、2 値化を合わせた 1 ノードが、FPGA の
$n$ 入力 LUT 1 個にそのまま対応します。BinaryBrain の `BinaryLut` はこの表を持つ推論
専用の層で、Verilog の出力はこの表を LUT の初期値として書き出したものです。

このため、学習時に使う統計はノードごとに 1 組でなければなりません。例えば同じ層を
何度も通るネットワークで、通るたびに別の Batch Normalization 統計を持たせると、
1 ノードを 1 つの LUT に変換できなくなります。

### 3 つの使い方

`DifferentiableLut` は下記の 3 つの使い方に対応しています。

![Differentiable-LUT の使い方](images/differentiable_lut_app.png)

- Stochastic な値を扱うネットワークの学習
- 非バイナリ（FP32 など）の疎結合ネットワーク（`binarize=False`）。従来の
  パーセプトロンより高性能に機能する
- バイナリ疎結合ネットワーク。LUT に置き換えられるモデルとして学習する

Stochastic 用やフルバイナリ用に使った場合は、FPGA の LUT 1 個に割り当てられる
モデルとして学習できます。特にフルバイナリ用は、広く汎用的に応用できます。

### 結合の方法

各ノードがどの入力につながるか（`connection`）は、学習の前に決まっていて、学習中は
変わりません。

| `connection` | 入力の選び方 |
|---|---|
| `random`（既定） | 前の層の全ノードからランダムに選ぶ |
| `serial` | 前の層のノードを順番に選ぶ |
| `depthwise` | `[C, H, W]` の同じチャネルの中からランダムに選ぶ |
| `pointwise` | 同じ画素位置のチャネルの中からランダムに選ぶ |

`Convolution2d` は任意のサブネットワークをフィルタにできるので、LUT だけで
畳み込みネットワーク（LUT-CNN）を構成できます。`depthwise` と `pointwise` を
組み合わせると MobileNet 型の LUT-CNN になります。


## バイナリ変調

バイナリ変調は、LUT-Network に限らず広くバイナリネットワークに適用できる技術です。
バイナリ変調とフルバイナリネットワークの組み合わせは、本サイトの提唱する技術の 1 つで、
入出力に多値のデータが要求される場合にバイナリネットワークを適用するための手法です。

### 従来のバイナリネットワーク

従来のバイナリネットワークでは、多値画像の認識などのために、入力側のいくつかの層を
バイナリ化せずに多値のまま扱っていました。一定の効果はあるものの、入力層には乗算器が
必要でリソースが大きく増えるうえに、出力はバイナリなので、クラス分類くらいにしか
応用できないという課題がありました。

### バイナリ変調モデル

信号処理の分野には、バイナリ変調という技術があります。例えばデジタルオーディオでは、
1 ビット ADC や D 級アンプの技術が非常に重要です。信号をオーバーサンプリングして高い
周波数の 1 ビットのデータに量子化することで、信号処理自体はバイナリで行いながら、
入出力には 16 ビット以上の高品質な信号を得ます。

![バイナリ変調モデル](images/modulation_model.png)

もっとも簡単な方法は、多値を乱数の閾値で 2 値化することです。結果は元の値に応じた
確率で 1 と 0 になるので、扱いたい値がそのまま Stochastic 計算の対象になります。
ただし、確率的な振る舞いはデータ数が十分多いときに現れるので、オーバーサンプリングが
重要になります。

BinaryBrain では、次の 2 つの層がこれにあたります。

- `RealToBinary`（変調）: 1 枚の入力を $M$ フレームに広げ、フレーム $f$ では
  $x > (f + 0.5) / M$ を 1 とする（`frame_modulation_size` $= M$）。
- `BinaryToReal`（積分）: $M$ フレームの出力を平均して多値に戻す
  （`frame_integration_size` $= M$）。

### 効果

下記は、通常の Dense CNN の ReLU を 2 値化に置き換え、入力もバイナリ化してフル
バイナリネットワークにしたもので、バイナリ変調の効果を調べた結果です。

![バイナリ変調の効果](images/binary_modulation.png)

binary_x1 は変調なし、すなわち単純にフルバイナリ化したもので、FP32 に比べて認識率が
大きく下がります。binary_x3、x7、x15、x31 はそれぞれ 3、7、15、31 倍のオーバー
サンプリングで、認識率がある程度回復しています。

同じ回路に、変調したデータをより高いフレームレートで通すだけなので、スループットは
下がりますが、回路のリソースは一切変わらずに認識率だけが上がります。


## 事例紹介

以下は BinaryBrain Version 4 で学習したネットワークでの結果です。

### リアルタイム認識

フルバイナリネットワークで、遅延数ミリ秒（1000 fps）での画像認識の例です。

![実装の様子](images/fpga_environment.jpg)

![ブロック図](images/block_diagram.png)

いくつかの認識について、Xilinx XC7Z020 での実験結果を示します。

![FPGA リソース](images/fpga_resource.png)

カメラや OLED の制御回路を含んだものもありますが、例えば MNIST の Simple DNN では、
ニューラルネットワーク部分はわずか 1,460 個の LUT で 88% の認識率になります。
これは、入手できる Xilinx の最も小さな FPGA にも十分収まる大きさです。

これは 1024-360-60-10 の 4 層構造で、200 MHz で動かせば 4 サイクル（20 ns）で
認識が終わります。28×28 の画像を毎サイクル供給できれば、コア自体は 200 Mfps で
動作できます。1 つの対象を条件を変えながら何度も認識できる帯域なので、1 回の認識率が
低くても、結果を二次加工して実用的な認識率を目指すこともできます。

### セマンティックセグメンテーション

リアルタイムのセマンティックセグメンテーションも実現できています。

[![セマンティックセグメンテーション](https://img.youtube.com/vi/f78qxm15XYA/0.jpg)](https://www.youtube.com/watch?v=f78qxm15XYA)

### Autoencoder

通常のバイナリネットワークは出力もバイナリなので、Autoencoder のような多値出力が
必要な用途には応用が困難です。BinaryBrain では、バイナリ変調により、入力から出力まで
全層がバイナリのネットワークで多値データを扱えます。

下記は MNIST での Autoencoder の結果です。MNIST の画像自体が 2 値に近いのですが、
輪郭付近にやや滑らかさが出ています。

![MNIST の Autoencoder](images/autoencoder_mnist.png)


## LUT-Network の歴史

現在の Differentiable-LUT モデルに至るまでの、BinaryBrain の開発における
LUT-Network の歴史を紹介します。

活性化をバイナリ化すると FPGA に適したネットワークになりますが、従来の全結合層
（DenseAffine）を FPGA 向けに合成すると、下記のように複数の LUT がカスケードされた
回路になります。

![全結合層の合成結果](images/dense_affine.png)

接続数を 6 に制限するなど超疎結合にすれば、下記のように疎な LUT が生成されます。
しかし、これでは例えば XOR を学習できないなど、LUT の表現能力を使い切れません。

![疎結合層の合成結果](images/sparse_affine.png)

そこで、中間層を持つ多層パーセプトロンを LUT 1 つの学習に使う Micro-MLP（Multi
Layer Perceptron）を考案しました。学習の計算時間やメモリ消費は大きいものの、LUT の
性能を活かしたネットワークが作れるようになりました。

![Micro-MLP](images/micro_mlp.png)

そして現在の微分可能（Differentiable）な LUT モデルに至り、Micro-MLP より省メモリで
高速な学習ができるようになりました。

![Differentiable-LUT](images/differentiable_lut.png)


## 発表

R. Fuchikami and F. Issiki, "Fast and Light-weight Binarized Neural Network Implemented
in an FPGA using LUT-based Signal Processing and its Time-domain Extension for Multi-bit
Processing," 2019 IEEE 9th International Conference on Consumer Electronics
(ICCE-Berlin), pp. 120-121, 2019.
[IEEE Xplore](https://ieeexplore.ieee.org/document/8966187)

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


## 参考にさせて頂いた情報

- [バイナリニューラルネットとハードウェアの関係](https://www.slideshare.net/kentotajiri/ss-77136469)
- [BinaryConnect: Training Deep Neural Networks with binary weights during propagations](https://arxiv.org/pdf/1511.00363.pdf)
- [Binarized Neural Networks](https://arxiv.org/abs/1602.02505)
- [Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1](https://arxiv.org/abs/1602.02830)
- [XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks](https://arxiv.org/abs/1603.05279)
- [Xilinx UltraScale Architecture Configurable Logic Block User Guide](https://japan.xilinx.com/support/documentation/user_guides/ug574-ultrascale-clb.pdf)
