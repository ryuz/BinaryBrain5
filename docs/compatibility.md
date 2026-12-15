# BinaryBrain4 / BinaryBrain5 対応状況

| 領域 | 状態 |
|---|---|
| Memory、Tensor、FrameBuffer | 基盤実装済み。view/offset と全互換試験は未完了 |
| DataType | BIT/BINARY、浮動小数、整数を実装 |
| LUT ネットワーク（`binarybrain5.lut`） | DifferentiableLut（BN・2 値化）、AverageLut、MaxPooling、Convolution2d、RealToBinary、BinaryToReal、Sequential、Adam を BinaryBrain4 と同じ数値仕様で CPU/CUDA 実装。BinaryBrain4 と数値比較済み（[lut.md](lut.md)） |
| RealToBinary / DifferentiableLut / BinaryToReal（`operators`） | MNIST 用の簡易版。`RealToBinary` の閾値は BinaryBrain4 と異なる（`(i+1)/(M+1)`、BinaryBrain4 は `(i+0.5)/M`） |
| AverageLut | LUT 出力をグループ平均する CPU forward/backward を実装 |
| DenseAffine / ReLU / Sigmoid / Softmax | Rust/Python の CPU forward/backward を実装 |
| MaxPooling / AveragePooling | `[channels, height, width]` の CPU 2D pooling を実装 |
| Reshape / UpSampling | CPU の形状変換と 2D nearest-neighbor 拡大を実装 |
| Convolution2d | CPU の f32 valid/same 畳み込みと backward を実装 |
| Sequential | 実装済みモデルの順次 forward/backward、SGD、層別 Adam 更新を実装 |
| データローダ | MNIST IDX / gzip IDX の Rust/Python 読み込みを実装 |
| Loss / Metrics / Adam | Softmax Cross Entropy、Categorical Accuracy、LUT とモデル層の更新を実装 |
| CUDA | FP32 加算と LUT forward/backward を実装 |
| Python / NumPy | PyO3/maturin と NumPy 変換を実装 |
| Dense、Convolution、Pooling、Normalization | 未実装 |
| 保存、Verilog/HLS、PyTorch/DLPack | 未実装 |

数値一致が必要な機能は、BinaryBrain4 の CPU 結果を fixture として Rust テスト
に追加する。GPU の並列演算と乱数については許容差を明示する。
