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
- 速度が BinaryBrain4 を下回るケースがある（[samples.md](samples.md)）。
  - FP32 CNN（`Convolution2d(DenseAffine)`）: `DenseAffine` の CUDA カーネルが
    最適化されていないためと推定され、BinaryBrain4 より約 35 倍遅い。
  - フレーム数の少ない LUT ネットワーク（LUT-MLP、960 フレーム/ステップ）:
    約 8 倍遅い（層ごとの固定オーバーヘッドと推定）。フレーム数の多い LUT-CNN では
    BinaryBrain4 より速い。
