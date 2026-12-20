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
| `src/cuda/kernels/models.rs` | `cuda/models.cu` | DenseAffine（cuBLAS SGEMM）/ ReLU |
| `src/cuda/kernels/layers.rs` | `cuda/layers.cu` | BatchNormalization / Binarize / HardTanh |
| `src/cuda/kernels/losses.rs` | `cuda/losses.cu` | Softmax Cross Entropy |
| `src/cuda/kernels/metrics.rs` | `cuda/metrics.cu` | Categorical Accuracy |
| — | `cuda/common.cuh` | ストリーム宣言、共有の静的カーネル |

`build.rs` は `cuda/*.cu` をファイルごとに nvcc で並列にコンパイルし、
`libbb5_cuda_kernels.a` にまとめてリンクする。

- CUDA の探索順: `CUDA_PATH` / `CUDA_HOME`、`/usr/local/cuda`（既定の CUDA 13）、
  `/usr/local/cuda-13`、`/usr/local/cuda-12`、`/usr/local/cuda-12.8`。
  BinaryBrain4 と同じく CUDA 13 でビルドするのが標準。
- GPU アーキテクチャ: 既定は `-arch=all`（BinaryBrain4 の setup.py と同じ）。
  対応する全アーキテクチャの機械語と最新の PTX を埋め込み、実行時の PTX JIT を
  不要にする。手元の GPU 専用の速いビルドは `BB5_CUDA_ARCH=native`。
- CUDA Runtime は静的リンク（`cudart_static`、nvcc と BinaryBrain4 の既定）。
  共有版 `libcudart.so.13` は起動時に PTX を JIT コンパイルするため、
  ドライバと版の合わない `libnvidia-ptxjitcompiler` があると異常終了する
  （WSL2 で確認。[known-issues.md](known-issues.md)）。
- cuBLAS（`libcublas.so.13`）はリンクせず、最初の行列演算のときに `dlopen` で
  読み込む。探す順は次のとおり。
  1. 環境変数 `BB5_CUBLAS_PATH`（ファイルを指定すると、それだけを使う）
  2. pip の `nvidia-cublas` パッケージ（`pip install binarybrain5[cuda]` で入る。
     Python モジュールの読み込み時に場所を登録する）
  3. `LD_LIBRARY_PATH`、ビルドに使った CUDA の `lib64`（RUNPATH）、ldconfig

  見つからない場合、DenseAffine は CPU で計算する（他の層は GPU のまま）。
  `bb.is_cublas_available()` で確認できる。

`cuda/lut.cu` は `--fmad=false` でコンパイルする。DifferentiableLut の
ノード単位カーネル（パターン表、BN 統計、出力ビット、backward の係数）を
host 実装と同じ浮動小数点演算順序にし、CPU/GPU で結果をビット一致させるため。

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
- DenseAffine、ReLU、Reshape、BatchNormalization、Binarize、HardTanh の forward/backward
- Softmax Cross Entropy、Categorical Accuracy、Adam（device パラメータ）
- Host/Device 同期と明示的な device guard

CUDA で学習した DenseAffine、BatchNormalization、2 値モードの DifferentiableLut では
デバイス側のパラメータ（DifferentiableLut は W・dW・BN 統計も）が正となり、
`weights()`、`w()`、`running_mean()` などはデバイスから読み戻す。
DifferentiableLut を host 入力で実行するか `set_w()` などで書き換えると、
状態は host に戻る。

## 性能上の設計

- 2 値モードの DifferentiableLut は 1 ステップの host 処理を持たない。
  パターン表（ノード×64 パターン）、BN 統計、出力ビット、backward のマスク・
  係数・dW はノードごとに 1 ブロックのカーネルで計算する。
- DenseAffine は cuBLAS SGEMM（TF32 は使わない）で
  `Y = X·Wᵀ`、`dX = dY·W`、`dW += Xᵀ·dY` を計算する。
- 解放したデバイスメモリはプールに残し、要求以上 2 倍以下で最小の領域を
  再利用する（同じ大きさなら最後に解放したもの）。
  - 合計の上限は `BB5_DEVICE_POOL_MB`（既定はデバイスメモリの 3/4）。
    超えたら解放の古いものから解放する。
  - プールに無く cudaMalloc するとき、空きメモリが「要求 + 予備（全体の
    1/32、最低 256 MB）」に足りなければ、プールの古いものから解放する。
    WSL2（WDDM）では、空きを超えた確保は失敗せずシステムメモリに退避され、
    非常に遅くなるため。
  - それでも確保に失敗したら、プールを空にして再試行する。
  - 以前は同じサイズに限って再利用していた。valid 畳み込みを重ねる
    ネットワーク（セグメンテーションサンプル）では層ごとにバッファが少しずつ
    小さくなるため、ステップごとに約 400 回の cudaMalloc / cudaFree
    （cudaFree はデバイスを同期する）が起き、BinaryBrain4 より遅かった。
  - さらに以前は 64 個までの固定数だった。その頃は、エポック末尾の端数
    ミニバッチのサイズでプールが埋まると、以後のステップで cudaMalloc /
    cudaFree が繰り返され、エポックごとに約 15 % ずつ遅くなっていた。
- DenseAffine・ReLU・AveragePooling2d は、BIT 入力を F32（±1）に変換して
  計算するが、backward 用には変換前の BIT 入力を保持し、backward で変換し
  直す（BinaryBrain4 と同じ）。F32 のまま保持すると 32 倍のメモリを使い、
  セグメンテーションサンプルでは約 11 GB になる。そのぶん CIFAR-10 の
  2 値 Dense CNN は約 10 % 遅くなる。
- frame × node のカーネルは grid の x をフレーム、y × z をノードにする。
  CUDA の gridDim.y・z の上限は 65535 なので、ノード数を y × z に
  ちょうど分解する（84×84 入力の畳み込み出力は 36×82×82 = 242064 ノード）。
  65535 を超える素因数を持つノード数は分解できず、起動に失敗する。
- デバイス上で作られる FrameBuffer は host メモリを確保しない
  （host 側は最初の host アクセス時に遅延確保する）。以前は数十 MB の
  im2col バッファごとに host メモリのゼロクリアが走り、FP32 CNN の
  ステップ時間の大半を占めていた。

非 2 値モードの DifferentiableLut（確率的 LUT。`lut_binarize` を含む）、
StochasticMaxPooling、Reduce、UpSampling は CUDA で計算する。

非 2 値モード DifferentiableLut の kernel は入力数 N（1〜6）ごとの
テンプレートで、配列をすべてレジスタに置く。

- forward は host 版と同じ演算順（`__fmul_rn`/`__fadd_rn`）で、出力は host と
  ビット単位で一致する。
- backward は W を下位の入力から補間した値 A と、dy に上位の入力の因子を
  掛けた値 G を使い、全入力の dx と dW を O(2^N) で求める。dW はスレッド
  ごとに共有メモリへ足し込み、ブロックごとに 1 回だけ atomicAdd する。
- 素朴な実装（入力ごとに 2^N 項を展開）は N=6 で配列がローカルメモリに
  あふれ、MnistStochasticLutCnn が 11 it/s だった。現在は 115 it/s
  （BinaryBrain4 は 17 it/s）。
2 値モード DifferentiableLut の入力勾配は gather 形式で求める。

- 接続表の逆引き（入力ごとに `node * 8 + i` を昇順に並べた CSR）を GPU に
  置き、1 スレッドが 1 つの（入力, フレーム）について接続先ノードの項を
  足す。atomicAdd を使わないため結果は実行ごとに変わらず、加算順は host 版
  （ノード順）と同じ。
- grid は x を入力、y をフレームのチャンクにする。同じフレーム範囲の
  ブロックが続けて走るので、各ノードの pattern / dy の行（n 個の入力で共有）
  は DRAM から 1 回だけ読まれる。
- 以前の scatter 形式（ノードごとに n 個の atomicAdd）は、ファンインが大きい
  層（CIFAR-10 の第 1 層は入力 45 に対し 6912 接続）で同じアドレスへの
  atomic が集中していた。Cifar10DifferentiableLutCnn（ミニバッチ 32）は
  1.97 → 2.99 it/s（BinaryBrain4 は 1.33 it/s）、MNIST の LUT-CNN は
  11.7 → 17.5 it/s になった。

Sigmoid/Softmax 層と AveragePooling の CUDA 対応は今後の段階で追加する
（現在は host で計算する）。
