[Japanese version](README.md)

# BinaryBrain Version 5<br> --binary neural networks platform for LUT-networks

## Overview

BinaryBrain is a deep learning platform built mainly to experiment with the
LUT (Look-up Table)-Network that we are researching.

It trains the LUTs of an FPGA directly, through a differentiable circuit
description derived from stochastic computing, to obtain networks that can be
implemented on an FPGA at high density.

It was made to evaluate LUT-Networks, but can be used for other purposes too.

Features:

- The main target is deep learning of FPGA circuits.
- The differentiable LUT model trains LUTs, the circuit elements of FPGAs, directly.
- It outputs source code (Verilog) for very small, low-latency FPGA circuits.
- Although the network is binary, binary modulation (stochastic computing) allows
  multi-valued outputs such as regression and autoencoders.
- Networks are described and trained in Python (also usable from Rust).
- Training is accelerated with GPUs (CUDA).

BinaryBrain5 is a Rust rewrite of [BinaryBrain Version 4](https://github.com/ryuz/BinaryBrain),
which was written in C++. Its Python API, saved files and Verilog output are
compatible with Version 4, and it trains faster (see [About BinaryBrain5](#about-binarybrain5)).


## Differentiable circuit description

Digital circuits take only the values 0 and 1, so they normally cannot be
differentiated.

There is, however, a method called stochastic computing that treats inputs and
outputs not as 0 or 1 but, in an analog way, as "the probability of being 1".
Neural networks handle the likelihood of many things during training, so this
idea fits them well.

In stochastic computing, an AND gate, for example, outputs the probability that
both inputs are 1 at the same time: it acts as a multiplier of probabilities.
In this way every digital circuit can be replaced by a stochastic computation.

![stochastic_and.png](docs/images/stochastic_and.png "Stochastic AND")

An FPGA is a collection of small memories called LUTs and of the circuits that
select their outputs; rewriting the memories makes the circuit programmable.
A LUT-Network replaces these LUT circuits with a differentiable circuit
description and trains the part that corresponds to the memory as weights.

BinaryBrain is a platform built to show that LUT-Networks can be trained.


## Performance

Image recognition with a fully binary network, a few milliseconds of latency (1000 fps).

![fpga_environment.jpg](docs/images/fpga_environment.jpg "sample's photo image")
![block_diagram.png](docs/images/block_diagram.png "sample's block diagram")

It runs with very few resources (measured on a Xilinx XC7Z020 with networks
trained by BinaryBrain Version 4). For the MNIST Simple DNN, the neural network
uses only 1,460 LUTs and recognizes 88% of the test images. It has four layers
(1024-360-60-10); at 200 MHz a recognition takes 4 cycles (20 ns).

![fpga_resource.png](docs/images/fpga_resource.png "FPGA resource")

The following network model, different from the perceptron, is available
(conventional perceptron models are available too).

![differentiable-lut_model.png](docs/images/differentiable-lut_model.png "Differentiable LUT model")

Real-time semantic segmentation has been achieved as well.

[![semantic segmentation](https://img.youtube.com/vi/f78qxm15XYA/0.jpg)](https://www.youtube.com/watch?v=f78qxm15XYA)


## What is a LUT-Network?

### Design flow

FPGA circuits are built from LUTs. BinaryBrain trains these LUTs directly.

![LutNet_design_flow.png](docs/images/LutNet_design_flow.png "design flow")

With BinaryBrain5 the flow from training to RTL simulation is
(see [FPGA output](https://ryuz.github.io/BinaryBrain5/en/fpga.html)):

1. Describe and train a LUT-Network in Python (CPU / GPU).
2. Convert the trained `DifferentiableLut` layers to `BinaryLut`, the
   inference-only LUT tables.
3. Output Verilog (combinational or pipelined LUT circuits for fully connected
   layers, AXI4-Stream image modules for convolutions). C++ source for
   high-level synthesis (HLS) can be output too.
4. Run an RTL simulation (Verilator, Icarus Verilog, Vivado xsim) and check
   that its output equals BinaryBrain5's inference bit for bit.

### Features

Software optimization has a technique called tabulation: the results for every
combination of inputs are computed in advance and stored in a table.

In a binary network the inputs and outputs of each layer are binarized. A layer
with 32 inputs and 32 outputs, for example, can be tabulated whatever it
computes, with 32 tables of 4G bits addressed by the 32 input bits. 4G bits is
too large, but the table size is 2 to the power of the number of inputs, so a
table for about 6 inputs fits in just 64 bits.

The LUT-Network therefore divides the network into units with few inputs and
describes it with many small tables. An FPGA has a large number of LUTs as
hardware elements and realizes any circuit by rewriting their tables. The large
FPGAs used for deep learning mostly have 4- to 6-input LUTs.

Training "table lookups" by differentiation and backpropagation may sound
strange. But looking up a table is, as a circuit, only selecting a memory with
a multiplexer. Digital circuits are logic such as AND and OR, and in stochastic
computing these reduce to ordinary arithmetic such as multiplication. Stochastic
computing needs probabilistic operands, but the values handled in deep learning
are likelihoods in the first place, and binarization does not lose that.

BinaryBrain trains networks of 4- to 6-input LUTs directly by backpropagation.
This gives networks that run far more efficiently on an FPGA than GPU networks
ported to it. A single LUT can express XOR, so a LUT computes more densely than
a perceptron. A 2-input LUT is itself a basic gate of digital LSIs, so the
approach may also apply to ASIC design.

The number of connections is limited by the LUT size, so the network is sparse,
but otherwise it has learning capacity comparable to conventional networks, and
its inference performs especially well on FPGAs.

### Stochastic-LUT computation

A LUT is only a multiplexer as a circuit, so if it is first seen as a digital
circuit and then replaced by stochastic computation, it becomes the following
differentiable computation.

![stochastic_lut.png](docs/images/stochastic_lut.png "Stochastic LUT")

For an $n$-input LUT, let $x_i$ be the probability that input $i$ is 1 and
$W_k$ the probability that table entry $k$ is 1. The probability $y$ that the
output is 1 is ($k_i$ is bit $i$ of $k$):

$$
y = \sum_{k=0}^{2^n-1} W_k \prod_{i=0}^{n-1} x_i^{k_i} (1 - x_i)^{1 - k_i}
$$

$y$ is differentiable with respect to both $W_k$ and $x_i$, so it can be
trained by backpropagation. As long as the inputs are uncorrelated and can be
treated purely as probabilities, this works correctly, and the whole network
can be trained so that each output is 1 with a given probability. When the
table values are binarized during training, the trained table is directly the
contents of a LUT.

### Differentiable-LUT model

The Differentiable-LUT model makes the stochastic-LUT computation usable for
data without stochastic properties. It follows the stochastic LUT with batch
normalization and a binary activation (forward: 0/1 by `x > 0.5`; backward:
hard-tanh), as in the Differentiable LUT model figure under Performance. For
inference, the batch normalization and binarization fold into the contents of
one LUT, so each trained node maps to exactly one FPGA LUT.

BinaryBrain's `DifferentiableLut` supports three uses:

![differentiable_lut_app.png](docs/images/differentiable_lut_app.png "Differentiable LUT applications")

- training networks that handle stochastic values,
- non-binary (such as FP32) sparse networks, which work better than conventional perceptrons,
- binary sparse networks, trained as models that can be replaced by LUTs.

The input connection (`connection`) can be `random`, `serial`, `depthwise`
(from the same channel) or `pointwise` (from the channels of the same pixel).
`Convolution2d` takes any sub-network as its filter, so convolutional networks
can be built from LUTs only (LUT-CNN, MobileNet-style LUT-CNN and so on).
Distillation, training with binarized dense layers and then replacing them by
LUTs layer by layer (`Switcher`), is supported too.

### Binary modulation model

BinaryBrain can handle binary-modulated digital values. It can of course train
ordinary binary networks without modulation, but then only two values are
available, which makes multi-valued fitting such as regression difficult.

The binary modulation model is:

![modulation_model.png](docs/images/modulation_model.png "modulation model")

There is nothing special about it: it is an application of binary modulation,
as widely used in class-D (digital) amplifiers and 1-bit ADCs. A digital
amplifier handles two values inside, yet the sound reaching our ears is a
beautiful analog one.

Binary modulation oversamples at a high frequency when quantizing, so that the
original information is kept, without degradation, inside the binary signal.
It can be understood as converting a multi-valued input into a random variable
that is 0 or 1 with a probability given by the value, that is, as giving it a
stochastic property. In BinaryBrain, `RealToBinary` (modulation) and
`BinaryToReal` (integration) do this.

Below is an experiment with a fully binary network: an ordinary dense CNN whose
ReLUs are replaced by binarization and whose input is binarized. binary_x1 is
without modulation; binary_x3 to x31 oversample 3 to 31 times. The circuit size
does not change; passing modulated data through the same circuit at a higher
frame rate recovers the accuracy.

![binary_modulation.png](docs/images/binary_modulation.png "binary modulation")

With this technique, networks whose every layer from input to output is binary
can produce multi-valued outputs such as autoencoders (below, an MNIST autoencoder).

![autoencoder_mnist.png](docs/images/autoencoder_mnist.png "autoencoder")

### History of the LUT-Network

Binarizing the activations gives networks suited to FPGAs, but synthesizing a
conventional fully connected layer for an FPGA gives cascades of LUTs:

![dense_affine.png](docs/images/dense_affine.png "dense affine")

A very sparse network, with for example 6 connections per node, gives sparse
LUTs. But then the expressive power of a LUT is not used up; XOR, for example,
cannot be learned.

![sparse_affine.png](docs/images/sparse_affine.png "sparse affine")

So we devised the Micro-MLP, which uses a multilayer perceptron with a hidden
layer to train one LUT. Training takes much computation and memory, but
networks that make use of the LUT's capacity became possible.

![micro_mlp.png](docs/images/micro_mlp.png "micro MLP")

This led to the current differentiable LUT model, which trains faster and with
less memory than the Micro-MLP.

![differentiable_lut.png](docs/images/differentiable_lut.png "differentiable LUT")


## About BinaryBrain5

BinaryBrain5 rewrites BinaryBrain Version 4 (C++ / CUDA / pybind11) in Rust and PyO3.

- **Compatibility**: The Python class names and arguments are those of
  Version 4; replacing `import binarybrain as bb` with `import binarybrain5 as bb`
  is enough. The numerics match Version 4 except for random numbers. Saved files
  (`.bb_net`) can be read and written by both, and the Verilog and HLS outputs
  are the same text as Version 4's (see [Compatibility](https://ryuz.github.io/BinaryBrain5/en/compatibility.html)).
- **Verification**: The four Verilog samples (LUT-MLP, LUT-CNN, semantic
  segmentation, and segmentation with classification) are simulated at RTL and
  checked bit for bit against BinaryBrain5's inference (see [FPGA output](https://ryuz.github.io/BinaryBrain5/en/fpga.html)).
- **Speed**: Training time per epoch for the same network (GPU, RTX PRO 2000
  Blackwell; see [Samples](https://ryuz.github.io/BinaryBrain5/en/samples.html) and [Layers](https://ryuz.github.io/BinaryBrain5/en/layers.html)).

| Sample | BinaryBrain5 | Version 4 |
|---|---|---|
| MNIST LUT-MLP | 1.7 s | 5.3 s |
| MNIST LUT-CNN | 80 s | about 219 s |
| MNIST stochastic LUT-CNN | 16 s | about 110 s |
| MNIST MobileNet-style LUT-CNN | 180 s | 515 s |
| CIFAR-10 LUT-CNN | 558 s | 1190 s |

- **Version 4 issues**: Issues of Version 4 found during the port are not
  reproduced; they are listed in [BinaryBrain4 issues](https://ryuz.github.io/BinaryBrain5/en/binarybrain4-issues.html).


## Usage

### Build

Rust (stable), Python 3 and [maturin](https://www.maturin.rs/) are required.
The CUDA Toolkit is also required for GPUs (see [CUDA](https://ryuz.github.io/BinaryBrain5/en/cuda.html)).

```bash
git clone --recursive https://github.com/ryuz/BinaryBrain5.git
cd BinaryBrain5
pip install maturin numpy

maturin develop --release                          # CPU
maturin develop --release --features cuda,python   # CUDA
```

`--recursive` fetches [jelly](https://github.com/ryuz/jelly), which the Verilog
samples use (not needed for training only). The Rust tests run with `cargo test`.

### MNIST samples

```bash
python examples/mnist_differentiable_lut_simple.py --data-path ./data   # LUT-MLP
python examples/mnist_lut_cnn.py --data-path ./data                     # LUT-CNN
```

MNIST is downloaded when it is not in `--data-path`. `--device cpu` runs on the
CPU, and `--smoke` runs a quick check on a few samples. The other samples
(stochastic LUT, MobileNet style, autoencoder, semantic segmentation, CIFAR-10
and more) and their results are in [Samples](https://ryuz.github.io/BinaryBrain5/en/samples.html).

The LUT-MLP network is written as:

```python
import binarybrain5 as bb

net = bb.Sequential([
    bb.RealToBinary(frame_modulation_size=15),    # binary modulation
    bb.DifferentiableLut([6 * 6 * 64]),
    bb.DifferentiableLut([6 * 64]),
    bb.DifferentiableLut([64]),
    bb.DifferentiableLut([6 * 6 * 10]),
    bb.DifferentiableLut([6 * 10]),
    bb.DifferentiableLut([10]),
    bb.BinaryToReal(frame_integration_size=15),   # back to multi-valued
])
net.set_input_shape([1, 28, 28])

loss = bb.LossSoftmaxCrossEntropy()
optimizer = bb.OptimizerAdam()
optimizer.set_variables(net.get_parameters(), net.get_gradients())

y = net.forward(x_buf, train=True)
net.backward(loss.calculate(y, t_buf))
optimizer.update()
```

### Verilog output and RTL simulation

```bash
D=examples/verilog/mnist_lut_simple
python examples/mnist_differentiable_lut_simple.py --data-path ./data \
    --verilog $D/MnistLutSimple.v --readmemb $D/mnist_test.txt \
    --rtl-expect $D/mnist_test_expect.txt
python $D/run_sim.py --simulator verilator
```

This outputs the trained network as Verilog and compares the RTL simulation's
output with BinaryBrain5's inference. Details, and the LUT-CNN and segmentation
examples, are in [FPGA output](https://ryuz.github.io/BinaryBrain5/en/fpga.html).


## Documents

The documents are at <https://ryuz.github.io/BinaryBrain5/en/> (the Japanese
original is at <https://ryuz.github.io/BinaryBrain5/>; sources in `docs/`).
The API reference is in Japanese only.

| Document | Contents |
|---|---|
| [Layers](https://ryuz.github.io/BinaryBrain5/en/layers.html) | Layers and their specifications |
| [Samples](https://ryuz.github.io/BinaryBrain5/en/samples.html) | Samples and results |
| [FPGA output](https://ryuz.github.io/BinaryBrain5/en/fpga.html) | Save/load, `BinaryLut`, Verilog / HLS output, RTL simulation |
| [Compatibility](https://ryuz.github.io/BinaryBrain5/en/compatibility.html) | Compatibility with BinaryBrain Version 4 |
| [Rust API](https://ryuz.github.io/BinaryBrain5/en/rust-api.html) | Using it from Rust |
| [CUDA](https://ryuz.github.io/BinaryBrain5/en/cuda.html) | CUDA support |
| [Design](https://ryuz.github.io/BinaryBrain5/en/design.html) | Internal design |
| [Known limitations](https://ryuz.github.io/BinaryBrain5/en/known-issues.html) | Known limitations |
| [BinaryBrain4 issues](https://ryuz.github.io/BinaryBrain5/en/binarybrain4-issues.html) | Issues of BinaryBrain Version 4 |


## Publications

### ICCE-Berlin 2019

Presented at ICCE-Berlin 2019 with the great help of [@FIssiki](https://twitter.com/fissiki).

R. Fuchikami and F. Issiki, "Fast and Light-weight Binarized Neural Network Implemented
in an FPGA using LUT-based Signal Processing and its Time-domain Extension for Multi-bit
Processing," 2019 IEEE 9th International Conference on Consumer Electronics
(ICCE-Berlin), pp. 120-121, 2019.
<[IEEE Xplore](https://ieeexplore.ieee.org/document/8966187)>
<[slide](https://www.slideshare.net/ryuz88/fast-and-lightweight-binarized-neural-network-implemented-in-an-fpga-using-lutbased-signal-processing-and-its-timedomain-extension-for-multibit-processing)>

To cite:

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

### fpgax #11 + TFUG hardware: DNN dedicated hardware (2019/02/02)

<https://fpgax.connpass.com/event/115446/>


## License

Copyright (C) 2018-2026 by Ryuji Fuchikami

BinaryBrain5 is dual licensed:

- [PolyForm Small Business License 1.0.0](LICENSE.md): free for individuals and
  small businesses (fewer than 100 employees and contractors combined, and less
  than USD 1,000,000 total revenue in the prior tax year).
- Commercial license: for companies and organizations outside these conditions.
  See [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Licenses of third-party software included in the binaries are listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).


## Author

Ryuji Fuchikami

- e-mail : ryufuchi@gmail.com
- github : https://github.com/ryuz/
- web-site : https://rtc-lab.com/
- blog : https://blog.rtc-lab.com/
- X(twitter) : https://x.com/ryuz88/
- facebook : https://www.facebook.com/ryuji.fuchikami/
- linkedin : https://www.linkedin.com/in/ryujifuchikami/


## References

- バイナリニューラルネットとハードウェアの関係 (Binary neural networks and hardware, in Japanese)<br>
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
