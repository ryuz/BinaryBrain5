# クイックスタート

## インストール

Rust（stable）と Python 3、[maturin](https://www.maturin.rs/) が必要です。GPU を使う
場合は CUDA Toolkit も必要です（[CUDA](cuda.md)）。

```bash
git clone --recursive https://github.com/ryuz/BinaryBrain5.git
cd BinaryBrain5
pip install maturin numpy

maturin develop --release                          # CPU 版
maturin develop --release --features cuda,python   # CUDA 版
```

- `--recursive` は、Verilog のサンプルが使う [jelly](https://github.com/ryuz/jelly) を
  取得するためのものです。学習だけなら要りません。
- `maturin develop` は、今の Python 環境（venv など）に `binarybrain5` を入れます。
  wheel を作る場合は `maturin build --release` です。
- GPU が使えるかは `python -c "import binarybrain5 as bb; print(bb.is_device_available())"`
  で確かめられます。

## サンプルを動かす

```bash
python examples/mnist_differentiable_lut_simple.py --data-path ./data   # LUT-MLP
python examples/mnist_lut_cnn.py --data-path ./data                     # LUT-CNN
```

- MNIST が `--data-path` に無ければダウンロードします。
- `--device cpu` で CPU 実行、`--smoke` で少数データの動作確認になります。
- `--save-path DIR` で学習結果を保存し、`--load` で続きから学習します。

ほかのサンプルと学習結果は[サンプル](samples.md)にあります。

## ネットワークを書く

LUT-MLP を学習して、Verilog を出力するまでの全体です。リポジトリの直下で実行すると、
GPU（RTX PRO 2000 Blackwell）で約 40 秒、テスト精度は 0.92 程度になります。

```python
import sys
sys.path.insert(0, "examples")          # examples/mnist_data.py を使う

import numpy as np
import binarybrain5 as bb
from mnist_data import load_mnist

# データ（無ければ ./data にダウンロード）
train_x, train_t, test_x, test_t = load_mnist("./data")
onehot = np.eye(10, dtype=np.float32)

# ネットワーク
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
metrics = bb.MetricsCategoricalAccuracy()
optimizer = bb.OptimizerAdam()
optimizer.set_variables(net.get_parameters(), net.get_gradients())

batch_size = 64
for epoch in range(4):
    # 学習
    order = np.random.permutation(len(train_x))
    for i in range(0, len(order), batch_size):
        index = order[i : i + batch_size]
        x = bb.FrameBuffer.from_numpy(train_x[index])
        t = bb.FrameBuffer.from_numpy(onehot[train_t[index]])
        y = net.forward(x, train=True)
        net.backward(loss.calculate(y, t))
        optimizer.update()

    # 評価
    metrics.clear()
    for i in range(0, len(test_x), batch_size):
        x = bb.FrameBuffer.from_numpy(test_x[i : i + batch_size])
        t = bb.FrameBuffer.from_numpy(onehot[test_t[i : i + batch_size]])
        metrics.calculate(net.forward(x, train=False), t)
    print(f"epoch {epoch}: test accuracy = {metrics.get():.4f}")

# 保存と Verilog 出力
bb.save_networks("./runs/quick_start", net)
with open("MnistLutSimple.v", "w") as f:
    f.write("`timescale 1ns / 1ps\n\n")
    bb.dump_verilog_lut_layers(f, module_name="MnistLutSimple", net=net)
```

- `RealToBinary` が入力を 15 フレームの 0/1 に変調し、`DifferentiableLut` の 6 層が
  それを処理し、`BinaryToReal` が 15 フレームを平均して 10 クラスのスコアに戻します
  （[はじめに](introduction.md)）。
- `DifferentiableLut([6 * 6 * 64])` の引数は出力の形です。入力の数は前の層から決まり、
  各ノードは前の層の 6 ノードにランダムにつながります。
- `FrameBuffer.from_numpy` の先頭の次元がフレーム（ミニバッチ）です。GPU があれば
  自動で GPU で計算します（`host_only=True` で CPU に限定）。
- BinaryBrain Version 4 のコードは、`import binarybrain as bb` を
  `import binarybrain5 as bb` に置き換えればそのまま動きます。層の一覧は[層](layers.md)
  にあります。

## Verilog を確かめる

出力した `MnistLutSimple.v` は、28×28 の 2 値画像（784 ビット）を受け取り、10 ビットの
認識結果を返す回路です。`DifferentiableLut` の各ノードは、学習結果から作った
6 入力 LUT 1 個になります。

RTL シミュレーションで、出力が BinaryBrain5 の推論とビット単位で一致することを
確かめられます。

```bash
D=examples/verilog/mnist_lut_simple
python examples/mnist_differentiable_lut_simple.py --data-path ./data \
    --verilog $D/MnistLutSimple.v --readmemb $D/mnist_test.txt \
    --rtl-expect $D/mnist_test_expect.txt
python $D/run_sim.py --simulator verilator
```

Verilator、Icarus Verilog、Vivado xsim を使えます。LUT-CNN やセグメンテーションの
例、`BinaryLut` への変換、保存形式は [FPGA 向け出力](fpga.md)にあります。
