# BinaryBrain5 既知の制約

- BinaryBrain4 の全モデル層・全 CUDA kernel はまだ移植されていない。
- DenseAffine と ReLU は現在 CPU 実装であり、CUDA kernel は未対応。
- BinaryBrain4 の保存形式、Verilog/HLS 出力、PyTorch/DLPack は未対応。
- 実 CUDA デバイスでの全演算の数値一致試験は未完了。
- 既存の Python API は BinaryBrain4 の完全互換ではなく、対応表を維持する。
- `examples/framebuffer.ipynb` は既存の未追跡ファイルであり、構成変更では編集しない。
