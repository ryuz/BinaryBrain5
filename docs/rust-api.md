# BinaryBrain5 Rust API

## CPU native

```bash
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_tensor
cargo run --manifest-path BinaryBrain5/Cargo.toml --example native_lut
```

crate の主要な公開型は `Memory`、`Tensor`、`FrameBuffer`、`DType`、LUT
演算子、損失、評価、Adam である。Python は必要なく、`native_tensor` と
`native_lut` は Rust だけで実行できる。

## CUDA

CUDA が利用可能な環境では `--features cuda` を指定する。CUDA の有無は
`Memory::is_device_available` と Tensor/FrameBuffer の device API で確認し、
利用できない場合は `MemoryError` として扱う。
