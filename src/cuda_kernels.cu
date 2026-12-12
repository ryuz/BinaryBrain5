#include <cuda_runtime.h>

extern "C" __global__ void bb5_add_f32_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    unsigned long long size)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = lhs[index] + rhs[index];
    }
}

extern "C" int bb5_add_f32(
    const float* lhs,
    const float* rhs,
    float* output,
    unsigned long long size)
{
    if (size == 0) {
        return 0;
    }
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_add_f32_kernel<<<grid_size, block_size>>>(lhs, rhs, output, size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return static_cast<int>(error);
    }
    error = cudaDeviceSynchronize();
    return static_cast<int>(error);
}
