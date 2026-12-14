# BinaryBrain5 CUDA

`cuda` feature は CUDA Runtime と `src/cuda_kernels.cu` を有効にする。
CUDA 呼出しは Memory と演算子の backend に閉じ込め、CUDA が利用できない場合
は成功形の fallback を返さず、利用不能または演算ごとの明示的エラーにする。

現時点の CUDA 対応は次のとおり。

- FP32 Tensor / FrameBuffer 加算
- FP32 DifferentiableLut forward/backward
- FP32 DenseAffine and Convolution2d forward/backward
- FP32 MaxPooling2d forward/backward
- Host/Device 同期と明示的な device guard

Vector、Matrix、Normalization、Loss の CUDA 対応は今後の段階で追加する。
