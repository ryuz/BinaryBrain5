# BinaryBrain4 / BinaryBrain5 対応状況

| 領域 | 状態 |
|---|---|
| Memory、Tensor、FrameBuffer | 基盤実装済み。view/offset と全互換試験は未完了 |
| DataType | BIT/BINARY、浮動小数、整数を実装。LUT 層は `bin_dtype=BIT` で BIT フレームバッファを受け渡す（GPU は BIT のまま計算） |
| 層 API | BinaryBrain4 と同じモデルインターフェース（`set_input_shape`、`forward(x, train)`、`backward`、`get_parameters`/`get_gradients`、`OptimizerAdam.set_variables`）。LUT 層と FP32 層を同じ `Sequential` に混在可能（[layers.md](layers.md)） |
| LUT ネットワーク | DifferentiableLut（BN・2 値化）、AverageLut（`binarize_input` を含む）、RealToBinary（深さ方向変調を含む）、BinaryToReal（`depth_integration_size`・`output_shape` によるチャネル方向の積算を含む）を BinaryBrain4 と同じ数値仕様で CPU/CUDA 実装。BinaryBrain4 と数値比較済み（RealToBinary・ReLU の保存形式はバイト単位で一致） |
| Convolution2d / MaxPooling / Sequential | BinaryBrain4 と同じコンテナ型 Convolution2d（`padding="valid"` / `"same"`、境界モード 5 種、`border_value`。BinaryBrain4 の stride ≥ 2 の backward などの不具合は直した実装。[binarybrain4-issues.md](binarybrain4-issues.md) の 14〜16）。MaxPooling は FP32 型・BIT 型の backward を `fw_dtype` で切り替え。CPU/CUDA |
| DenseAffine / ReLU | CPU/CUDA。DenseAffine の初期化方式は BinaryBrain4 と同じ（乱数系列は異なる）。入力形状が決まる前の層の保存データも BinaryBrain4 と同じ（BatchNormalization・DepthwiseDenseAffine も同様）。`ReLU(bin_dtype=BIT)` と `binary` コマンドによる 2 値化、BIT 入力の `±1` 展開も BinaryBrain4 と同じ。Cifar10DenseCnn 型の BIT ネットワークは同一パラメータで 1 ステップ学習後の出力まで BinaryBrain4 と一致 |
| BatchNormalization / Binarize / HardTanh | CPU/CUDA。BinaryBrain4 と数値比較済み（BatchNormalization は相対誤差 1e-6 以下、Binarize・HardTanh は完全一致） |
| UpSampling | BinaryBrain4 と同じ（`fill`、BIT）。CPU/CUDA。BinaryBrain4 と完全一致・保存形式も同一 |
| Switcher / send_command | `Switcher`、`send_command`（`parameter_lock`、`switch_model`、`binary` など）、`name=`（保存データに書く）、Sequential のサブクラス化、`get_info`・`get_input_shape`・`get_output_shape`。Switcher の保存形式は BinaryBrain4 と同一（MNIST セグメンテーションの 30 層 Switcher ネットワーク 5.3 MB がバイト単位で一致）。`parameter_lock` 時の forward は完全一致、backward は相対 1e-5（加算順序） |
| Sigmoid / Softmax / AveragePooling / Reshape | CPU（CUDA 入力は host で計算） |
| Optimizer | `OptimizerSgd`、`OptimizerAdaGrad`、`OptimizerAdam`。BinaryBrain4 の更新式。`update`（= `step` + `zero_grad`）、`step`、`zero_grad`、`set_learning_rate`。host パラメータは CPU、device パラメータは CUDA で更新。基底クラス `bb.Optimizer` |
| Loss / Metrics | `LossSoftmaxCrossEntropy`、`LossMeanSquaredError`（`reduction`）、`LossSigmoidCrossEntropy`、`LossCrossEntropy`、`LossBinaryCrossEntropy`（CPU/CUDA）。基底クラス `bb.LossFunction` / `bb.Metrics`。`MetricsCategoricalAccuracy`、`MetricsBinaryCategoricalAccuracy`、`MetricsMeanSquaredError`（`get_metrics_string()` 付き）。BinaryBrain4 と数値比較済み（CPU は完全一致）。`LossSoftmaxCrossEntropy` と `MetricsCategoricalAccuracy` は BinaryBrain4 と同じく形状の先頭軸をチャネルとして画素ごとに計算し（`[C, H, W]` のセグメンテーション出力）、勾配は教師の和（one-hot なら frame 数）で割る。`mini_batch_size` を渡すと代わりにその値で割る（BinaryBrain5 の拡張） |
| データローダ | MNIST IDX / gzip IDX の Rust/Python 読み込みを実装。CIFAR-10 はサンプル（`examples/cifar10_data.py`、バイナリ版）で読み込む |
| Python / NumPy | PyO3/maturin と NumPy 変換。FrameBuffer の `+ - * /`（FrameBuffer・数値。CPU/CUDA）。`bb.DType`・`bb.Border` は BinaryBrain4 と同じ値。`get_version_string`、`get_device_name`、`set_device`、`get_device_allocated_memory_size`、`garbage_collect_device_memory`、`make_image_tile`、`write_ppm` |
| Python の補助 API | BinaryBrain4 の公開名のうち、次以外はすべて同名・同じ引数で使える（コンストラクタの引数も BinaryBrain4 と同じ）。`int/bool/string_to_bytes`・`*_from_bytes`、`dump_object_header`・`load_object_header`、`dtype_*`、`is_date_string`、`remove_backups`、`get_load_networks_path`、`copy_network_files`、`make_lut_func_name`、`dump_hls_lut_node`、`get_model_list`・`get_model_list_for_rtl`。`bb.Object`・`bb.Model`・`bb.SparseModel` は仮想基底クラスで、`isinstance` で判定できる（BinaryBrain5 の層クラスを登録済み。継承して新しい層を作る用途には使えない）。**非対応**: 保存データから層を新しく組み立てる `object_loads`・`object_load`・`core_object_loads`・`model_creator`・`*_creator_regist`・`framebuffer_creator`（BinaryBrain5 は既存のネットワークに `loads` で読み込む）、C++ core 内部の名前（`search_core_*`、`get_core_*`、`make_core_object_name`、`split_core_object_name`）、`bb.models` などのサブモジュール名（すべて `bb` 直下にある）、空の `FrameBuffer()`、`RealToBinary` の `value_generator`・`framewise`、`Sigmoid`・`HardTanh` の `bin_dtype=BIT` |
| BinaryLut | 推論用 LUT（N=1〜6）。`import_layer` / `from_sparse_model` のテーブルは BinaryBrain4 とバイト単位で一致。CPU/CUDA |
| 保存・読み込み | BinaryBrain4 の `.bb_net` 形式（`save_networks` / `load_networks` / `dumps` / `loads`）。上記の全層で相互に読み書きでき、書き戻しはバイト単位で一致（[fpga.md](fpga.md)） |
| Verilog 出力 | `make_verilog_lut_layers` / `make_verilog_lut_cnv_layers` / `$readmemb` データ。出力は BinaryBrain4 と同一文字列。RTL シミュレーションで推論と一致を確認 |
| 確率的 LUT ネットワーク | 非 2 値モード DifferentiableLut（`lut_binarize` 含む）、StochasticMaxPooling、Reduce。CPU/CUDA。BinaryBrain4 の CPU 実行と比較済み（1 ステップ目の forward は完全一致）。BinaryBrain4 の GPU 実行は backward に不具合があり（binarybrain4-issues.md の 20・21）、BN 付きの forward でも CPU 実行と最大 4e-4 ずれる |
| DepthwiseDenseAffineQuantize | CPU/CUDA。保存形式は BinaryBrain4 と同一。量子化は BinaryBrain4 の CPU 版の式（BinaryBrain4 の CUDA 版は負の値を 0 方向に丸める。binarybrain4-issues.md の 22）。forward・backward は numpy の参照実装と 1e-6 以内で一致 |
| HLS 出力 | `make_hls_lut_layer` / `dump_hls_lut_layer`。出力は BinaryBrain4 と同一文字列 |
| Dropout / Shuffle / BitEncode / InsertBitError / Concatenate | CPU/CUDA。保存形式は BinaryBrain4 と同一（Concatenate は binarybrain4-issues.md の 28 の部分を 0 で書く）。Shuffle・BitEncode・Concatenate・Dropout（推論）は BinaryBrain4 と完全一致。Dropout は BinaryBrain4 と同じくノード単位（ミニバッチの全フレームで同じマスク）。Concatenate は `forward([x0, x1, ...])`・`backward(dy)` で入力勾配のリストを返す。BitEncode・InsertBitError・Concatenate の BinaryBrain4 の不具合は直した実装（binarybrain4-issues.md の 25〜30） |
| MaxLut / ConvolutionIm2Col / ConvolutionCol2Im / DepthwiseDenseAffine / DifferentiableLutBlock | CPU/CUDA。保存形式は BinaryBrain4 と同一（バイト単位で一致を確認）。MaxLut は 0/1 入力で forward・backward とも BinaryBrain4 と一致。LUT テーブルは OR（BinaryBrain4 の不具合は直した実装。binarybrain4-issues.md の 31〜33）。ConvolutionIm2Col / Col2Im は forward・backward とも BinaryBrain4 と一致（`"same"` で stride ≥ 2 の backward を除く。binarybrain4-issues.md の 14）。DepthwiseDenseAffine は 3e-8 以内で一致。DifferentiableLutBlock は BinaryBrain4 の保存データを読み込んで推論結果が一致 |
| DenseAffineQuantize / BinaryDenseAffine | CPU/CUDA。保存形式は BinaryBrain4 と同一（バイト単位で一致を確認）。DenseAffineQuantize は numpy の参照実装と一致（量子化は BinaryBrain4 の CPU 版の式。binarybrain4-issues.md の 22）。入力バッファは書き換えない（同 35）。BinaryDenseAffine は forward・backward・推論とも BinaryBrain4 と 6e-6 以内で一致（`bin_dtype=BIT` の出力も一致） |
| その他の層 | MicroMlp など C++ 版のみの層は未実装 |
| PyTorch/DLPack | 未実装 |

BinaryBrain4 の不具合と型による不整合は [binarybrain4-issues.md](binarybrain4-issues.md)
にまとめている。

数値一致が必要な機能は、BinaryBrain4 の CPU 結果を fixture として Rust テスト
に追加する。GPU の並列演算と乱数については許容差を明示する。
