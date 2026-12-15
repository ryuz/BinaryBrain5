# BinaryBrain5 既知の制約

- BinaryBrain4 の全モデル層・全 CUDA kernel はまだ移植されていない
  （BatchNormalization、Binarize など）。
- 非 2 値モードの DifferentiableLut、Sigmoid、Softmax、AveragePooling、
  UpSampling は CPU 実装のみ。
- LUT 層は 2 値を F32（0/1）で保持しており、BIT パッキングによる省メモリ・
  高速化は未対応。
- BinaryBrain4 の保存形式、Verilog/HLS 出力、PyTorch/DLPack は未対応。
- 実 CUDA デバイスでの全演算の数値一致試験は未完了。
- Python API はクラス名と主な引数を BinaryBrain4 に合わせているが、完全互換ではない（[compatibility.md](compatibility.md)）。
- `examples/framebuffer.ipynb` は既存の未追跡ファイルであり、構成変更では編集しない。
- cuBLAS（CUDA 13 では `libcublas.so.13`）が実行時に必要。ビルド時の CUDA の
  `lib64` を rpath に入れているため、別の環境に持ち出すと読み込めない場合がある
  （その場合は `LD_LIBRARY_PATH` で指定する）。
- 開発環境（WSL2）の `/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1` は
  Linux 用ドライバ 560.35 の残骸で、WSL のドライバ（620.70）と版が合わない。
  共有版 `libcudart.so.13` を使うと、自明なプログラムでも `cudaGetDeviceCount`
  の中で `free(): invalid pointer` により異常終了する。BinaryBrain5 は cudart を
  静的リンクし、全アーキテクチャの機械語を埋め込むため影響を受けない。
  PTX JIT を使う他のソフトウェアのために、このファイルを削除し、
  `/usr/lib/wsl/drivers/.../libnvidia-ptxjitcompiler.so.1` が使われるようにすることを推奨。
