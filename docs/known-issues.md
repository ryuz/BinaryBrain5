# BinaryBrain5 既知の制約

- BinaryBrain4 の全モデル層はまだ移植されていない（`BinaryDenseAffine`、
  `DenseAffineQuantize`、`MaxLut` などと、MicroMlp など C++ 版のみの層。
  [compatibility.md](compatibility.md)）。
- Sigmoid、Softmax、AveragePooling は CPU 実装のみ。
- BIT 型（`bin_dtype=BIT`）の LUT 層は、GPU では BIT のまま計算する。CPU では
  F32 に展開して計算するため、速度は F32 と変わらない。
- `binary_low=0, binary_high=1` の `Binarize` は `Binarize_bit_fp32` として保存する
  （BinaryBrain4 は `Binarize_fp32_fp32` として保存し、読み込むと出力が `±1` に
  戻る。binarybrain4-issues.md の 2）。そのため、この層を含むネットの保存データは
  BinaryBrain4 とバイト単位では一致しない。
- PyTorch/DLPack は未対応。保存は `.bb_net` 形式のみで、
  `write_layers=True`、`.bin` / `.pickle` 形式、`RealToBinary` の値生成器は
  未対応（[fpga.md](fpga.md)）。
- 実 CUDA デバイスでの全演算の数値一致試験は未完了。
- Python API はクラス名と主な引数を BinaryBrain4 に合わせているが、完全互換ではない（[compatibility.md](compatibility.md)）。
- `examples/framebuffer.ipynb` は既存の未追跡ファイルであり、構成変更では編集しない。
- GPU で DenseAffine を使うには cuBLAS（`libcublas.so.13`）が必要。
  `pip install binarybrain5[cuda]` で入る pip の `nvidia-cublas`、CUDA Toolkit、
  `BB5_CUBLAS_PATH` のどれかで見つからない場合、DenseAffine だけ CPU で計算する
  （遅くなる。[cuda.md](cuda.md)）。
- WSL2 に Linux 用 NVIDIA ドライバのライブラリ（`/lib/x86_64-linux-gnu/libcuda.so.*`、
  `libnvidia-ptxjitcompiler.so.*` など）が残っていると、WSL ドライバと版が合わない。
  共有版 `libcudart.so.13` が `cudaGetDeviceCount` の中で `free(): invalid pointer`
  により異常終了する。BinaryBrain5 は cudart を静的リンクし、全アーキテクチャの
  機械語を埋め込むため影響を受けない。開発環境では 2026-12-15 に 560.35 の残骸を
  退避して解消済み。
- `send_command("binary false")` は RealToBinary / BinaryToReal では無視する
  （非 2 値モードの変調は未実装）。
- `get_parameters()` が対象にするのは `OptimizerAdam.update()` 時点のパラメータ
  （BinaryBrain4 では `get_parameters()` を呼んだ時点）。
