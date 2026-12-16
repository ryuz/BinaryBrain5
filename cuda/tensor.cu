// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Element-wise Tensor kernels (used by src/cuda/kernels/tensor.rs).

#include "common.cuh"

extern "C" __global__ void bb5_add_f32_kernel(
    const float* lhs, const float* rhs, float* output, unsigned long long size)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) output[index] = lhs[index] + rhs[index];
}

extern "C" int bb5_add_f32(
    const float* lhs, const float* rhs, float* output, unsigned long long size)
{
    if (size == 0) return 0;
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_add_f32_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(lhs, rhs, output, size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" int bb5_zero_f32(float* output, unsigned long long size)
{
    if (size == 0) return 0;
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_zero_f32_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        output, size, size, 1);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

// FrameBuffer arithmetic (BinaryBrain4 operator + - * /): out = lhs op b with
// b = rhs[i] (rhs not null) or `scalar`; `reversed` swaps the operands.
// op: 0 add, 1 sub, 2 mul, 3 div.
extern "C" __global__ void bb5_arith_f32_kernel(
    const float* lhs, const float* rhs, float scalar, float* output,
    unsigned long long size, int op, int reversed)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= size) return;
    float a = lhs[index];
    float b = rhs ? rhs[index] : scalar;
    if (reversed) { const float t = a; a = b; b = t; }
    float y;
    switch (op) {
    case 0: y = a + b; break;
    case 1: y = a - b; break;
    case 2: y = a * b; break;
    default: y = a / b; break;
    }
    output[index] = y;
}

extern "C" int bb5_arith_f32(
    const float* lhs, const float* rhs, float scalar, float* output,
    unsigned long long size, int op, int reversed)
{
    if (size == 0) return 0;
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_arith_f32_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        lhs, rhs, scalar, output, size, op, reversed);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

// Node gather of a node-major frame buffer of any type: destination node k
// (`words` 32-bit words each) is source node table[k], or source node k when
// `table` is null.
extern "C" __global__ void bb5_gather_nodes_kernel(
    const unsigned int* source, unsigned int* destination,
    const unsigned long long* table, unsigned long long nodes, unsigned long long words)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= nodes * words) return;
    const unsigned long long node = index / words;
    const unsigned long long word = index % words;
    const unsigned long long from = table ? table[node] : node;
    destination[node * words + word] = source[from * words + word];
}

extern "C" int bb5_gather_nodes(
    const void* source, void* destination, const unsigned long long* table,
    unsigned long long nodes, unsigned long long words)
{
    const unsigned long long size = nodes * words;
    if (size == 0) return 0;
    const unsigned int block_size = 256;
    const unsigned int grid_size = static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_gather_nodes_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        static_cast<const unsigned int*>(source), static_cast<unsigned int*>(destination), table,
        nodes, words);
    return static_cast<int>(cudaGetLastError());
}
