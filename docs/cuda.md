# BinaryBrain5 CUDA

`cuda` feature は CUDA Runtime と `cuda/*.cu` のカーネルを有効にする。
CUDA が利用できない場合は成功形の fallback を返さず、利用不能または演算ごとの
明示的エラーにする。

## CUDA 境界の構成

CUDA の呼出しは `src/cuda/` に集約し、他のモジュールは `extern "C"` を宣言しない。

| Rust 側 | CUDA 側 | 内容 |
|---|---|---|
| `src/cuda/runtime.rs` | `cuda/runtime.cu` | CUDA Runtime（確保・転送）、共有ストリーム、プリフェッチ |
| `src/cuda/kernels/tensor.rs` | `cuda/tensor.cu` | Tensor 加算・ゼロクリア |
| `src/cuda/kernels/lut.rs` | `cuda/lut.cu` | DifferentiableLut / AverageLut / RealToBinary / BinaryToReal / MaxPooling / Convolution2d（im2col・col2im）/ Adam |
| `src/cuda/kernels/models.rs` | `cuda/models.cu` | DenseAffine / ReLU |
| `src/cuda/kernels/losses.rs` | `cuda/losses.cu` | Softmax Cross Entropy |
| `src/cuda/kernels/metrics.rs` | `cuda/metrics.cu` | Categorical Accuracy |
| — | `cuda/common.cuh` | ストリーム宣言、共有の静的カーネル |

`build.rs` は `cuda/*.cu` をファイルごとに nvcc でコンパイルし、
`libbb5_cuda_kernels.a` にまとめてリンクする。

### Rust 製カーネルへの置換方針

`src/cuda/kernels/*.rs` の各ラッパー関数が置換単位である。NVIDIA の Rust CUDA
（cuda-oxide 等）が安定した時点で、ラッパー単位で `.cu` 実装を Rust 実装に
置き換え、CPU/GPU 一致テストで検証する。呼出し側のコードは変更不要。

## ストリームと同期の規則

- 全カーネルは `bb5_cuda_stream()`（`cudaStreamNonBlocking`）上で実行する。
- Non-blocking ストリームはレガシー既定ストリームと同期しないため、
  Host→Device 転送とメモリクリアも同じ計算ストリーム上で行う
  （`bb5_cuda_memcpy_h2d` / `bb5_cuda_memset`）。素の `cudaMemcpy` / `cudaMemset`
  で Host→Device を行ってはならない。
- デバイスメモリはプールで再利用されるため、プリフェッチ用 copy ストリームは
  計算ストリームのイベントを待ってから書き込む。
- Device→Host の読み出しは計算ストリームを同期してから行う。

## 対応状況

- FP32 Tensor / FrameBuffer 加算
- DifferentiableLut（2 値モード）、AverageLut、RealToBinary、BinaryToReal、
  MaxPooling、Convolution2d（im2col / col2im）の forward/backward
- DenseAffine、ReLU、Reshape の forward/backward
- Softmax Cross Entropy、Categorical Accuracy、Adam（device パラメータ）
- Host/Device 同期と明示的な device guard

CUDA で学習した DenseAffine ではデバイス側のパラメータが正となり、
`weights()` などはデバイスから読み戻す。

非 2 値モードの DifferentiableLut、Sigmoid/Softmax 層、AveragePooling、
UpSampling の CUDA 対応は今後の段階で追加する（現在は host で計算する）。
