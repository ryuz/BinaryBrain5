#include <cuda_runtime.h>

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
    bb5_add_f32_kernel<<<grid_size, block_size>>>(lhs, rhs, output, size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return static_cast<int>(cudaDeviceSynchronize());
}

extern "C" __global__ void bb5_lut_forward_kernel(
    const float* input, unsigned long long input_stride, unsigned long long input_nodes,
    const float* table, unsigned long long table_size, unsigned long long lut_input_size,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    unsigned long long seed, int random_connection, int binarize)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * outputs) return;
    const unsigned long long frame = index / outputs;
    const unsigned long long out = index % outputs;
    unsigned long long lut_index = 0;
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        unsigned long long node = out * lut_input_size + bit;
        if (random_connection) {
            unsigned long long value = seed + out * 0x9e3779b97f4a7c15ULL + bit * 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL; value ^= value >> 27;
            node = value % input_nodes;
        } else {
            node %= input_nodes;
        }
        if (input[node * input_stride + frame] >= threshold) lut_index |= 1ULL << bit;
    }
    float value = table[out * table_size + lut_index];
    output[out * output_stride + frame] = binarize ? (value > 0.5f ? 1.0f : 0.0f) : value;
}

extern "C" int bb5_lut_forward_f32(
    const float* input, unsigned long long input_stride, unsigned long long input_nodes,
    const float* table, unsigned long long table_size, unsigned long long lut_input_size,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    unsigned long long seed, int random_connection, int binarize)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * outputs;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_lut_forward_kernel<<<grid_size, block_size>>>(
        input, input_stride, input_nodes, table, table_size, lut_input_size,
        output, output_stride, frames, outputs, threshold, seed, random_connection, binarize);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return static_cast<int>(cudaDeviceSynchronize());
}

extern "C" __global__ void bb5_zero_f32_kernel(
    float* values, unsigned long long size)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) values[index] = 0.0f;
}

extern "C" __global__ void bb5_lut_backward_kernel(
    const float* input, unsigned long long input_stride, unsigned long long input_nodes,
    const float* grad_output, unsigned long long grad_stride,
    float* grad_table, unsigned long long table_size, unsigned long long lut_input_size,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    unsigned long long seed, int random_connection)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * outputs) return;
    const unsigned long long frame = index / outputs;
    const unsigned long long out = index % outputs;
    unsigned long long lut_index = 0;
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        unsigned long long node = out * lut_input_size + bit;
        if (random_connection) {
            unsigned long long value = seed + out * 0x9e3779b97f4a7c15ULL + bit * 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL; value ^= value >> 27;
            node = value % input_nodes;
        } else {
            node %= input_nodes;
        }
        if (input[node * input_stride + frame] >= threshold) lut_index |= 1ULL << bit;
    }
    atomicAdd(&grad_table[out * table_size + lut_index],
              grad_output[out * grad_stride + frame]);
    const float gradient = grad_output[out * grad_stride + frame];
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        unsigned long long node = out * lut_input_size + bit;
        if (random_connection) {
            unsigned long long value = seed + out * 0x9e3779b97f4a7c15ULL + bit * 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL; value ^= value >> 27;
            node = value % input_nodes;
        } else {
            node %= input_nodes;
        }
        atomicAdd(&grad_input[node * grad_input_stride + frame], gradient);
    }
}

extern "C" int bb5_lut_backward_f32(
    const float* input, unsigned long long input_stride, unsigned long long input_nodes,
    const float* grad_output, unsigned long long grad_stride,
    float* grad_table, unsigned long long table_size, unsigned long long lut_input_size,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    unsigned long long seed, int random_connection)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * outputs;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    const unsigned long long input_size = frames * input_nodes;
    const unsigned int input_grid_size =
        static_cast<unsigned int>((input_size + block_size - 1) / block_size);
    bb5_zero_f32_kernel<<<input_grid_size, block_size>>>(grad_input, input_size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) return static_cast<int>(error);
    bb5_lut_backward_kernel<<<grid_size, block_size>>>(
        input, input_stride, input_nodes, grad_output, grad_stride,
        grad_table, table_size, lut_input_size, grad_input, grad_input_stride,
        frames, outputs, threshold, seed, random_connection);
    error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return static_cast<int>(cudaDeviceSynchronize());
}
