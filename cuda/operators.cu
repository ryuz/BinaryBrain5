// Binarization, LUT and Adam kernels (used by src/cuda/kernels/operators.rs).

#include "common.cuh"

extern "C" __global__ void bb5_real_to_binary_forward_kernel(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size, float threshold)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long output_frames = frames * modulation_size;
    if (index >= output_frames * nodes) return;
    const unsigned long long frame = index / nodes;
    const unsigned long long node = index % nodes;
    const unsigned long long source_frame = frame / modulation_size;
    const unsigned long long modulation = frame % modulation_size;
    const float cutoff = modulation_size == 1
        ? threshold
        : static_cast<float>(modulation + 1) / static_cast<float>(modulation_size + 1);
    output[node * output_stride + frame] =
        input[node * input_stride + source_frame] > cutoff ? 1.0f : 0.0f;
}

extern "C" int bb5_real_to_binary_forward_f32(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size, float threshold)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * modulation_size * nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_real_to_binary_forward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, nodes, modulation_size, threshold);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_real_to_binary_backward_kernel(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const unsigned long long frame = index / nodes;
    const unsigned long long node = index % nodes;
    float sum = 0.0f;
    for (unsigned long long modulation = 0; modulation < modulation_size; ++modulation) {
        sum += grad_output[node * grad_output_stride + frame * modulation_size + modulation];
    }
    grad_input[node * grad_input_stride + frame] = sum;
}

extern "C" int bb5_real_to_binary_backward_f32(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_real_to_binary_backward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        grad_output, grad_output_stride, grad_input, grad_input_stride,
        frames, nodes, modulation_size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_binary_to_real_forward_kernel(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size, float negative, float positive)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const unsigned long long frame = index / nodes;
    const unsigned long long node = index % nodes;
    float sum = 0.0f;
    for (unsigned long long modulation = 0; modulation < integration_size; ++modulation) {
        const float value =
            input[node * input_stride + frame * integration_size + modulation];
        sum += value > 0.0f ? positive : negative;
    }
    output[node * output_stride + frame] = sum / static_cast<float>(integration_size);
}

extern "C" int bb5_binary_to_real_forward_f32(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size, float negative, float positive)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_binary_to_real_forward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, nodes,
        integration_size, negative, positive);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_binary_to_real_backward_kernel(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * integration_size * nodes) return;
    const unsigned long long expanded_frame = index / nodes;
    const unsigned long long node = index % nodes;
    const unsigned long long frame = expanded_frame / integration_size;
    grad_input[node * grad_input_stride + expanded_frame] =
        grad_output[node * grad_output_stride + frame] / static_cast<float>(integration_size);
}

extern "C" int bb5_binary_to_real_backward_f32(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * integration_size * nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_binary_to_real_backward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        grad_output, grad_output_stride, grad_input, grad_input_stride,
        frames, nodes, integration_size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_average_lut_forward_kernel(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * output_nodes) return;
    const unsigned long long frame = index / output_nodes;
    const unsigned long long output_node = index % output_nodes;
    const unsigned long long group_size = input_nodes / output_nodes;
    float sum = 0.0f;
    for (unsigned long long offset = 0; offset < group_size; ++offset) {
        sum += input[(output_node * group_size + offset) * input_stride + frame];
    }
    output[output_node * output_stride + frame] = sum / static_cast<float>(group_size);
}

extern "C" int bb5_average_lut_forward_f32(
    const float* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * output_nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_average_lut_forward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, input_nodes, output_nodes);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_average_lut_backward_kernel(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * input_nodes) return;
    const unsigned long long frame = index / input_nodes;
    const unsigned long long input_node = index % input_nodes;
    const unsigned long long group_size = input_nodes / output_nodes;
    const unsigned long long output_node = input_node / group_size;
    grad_input[input_node * grad_input_stride + frame] =
        grad_output[output_node * grad_output_stride + frame] / static_cast<float>(group_size);
}

extern "C" int bb5_average_lut_backward_f32(
    const float* grad_output, unsigned long long grad_output_stride,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * input_nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_average_lut_backward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        grad_output, grad_output_stride, grad_input, grad_input_stride,
        frames, input_nodes, output_nodes);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_lut_forward_kernel(
    const float* input, unsigned long long input_stride,
    const int* connection_indices,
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
        const unsigned long long node =
            static_cast<unsigned long long>(connection_indices[out * lut_input_size + bit]);
        if (input[node * input_stride + frame] >= threshold) lut_index |= 1ULL << bit;
    }
    float value = table[out * table_size + lut_index];
    output[out * output_stride + frame] = binarize ? (value > 0.5f ? 1.0f : 0.0f) : value;
}

extern "C" int bb5_lut_forward_f32(
    const float* input, unsigned long long input_stride,
    const int* connection_indices,
    const float* table, unsigned long long table_size, unsigned long long lut_input_size,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    unsigned long long seed, int random_connection, int binarize)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * outputs;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_lut_forward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, connection_indices, table, table_size, lut_input_size,
        output, output_stride, frames, outputs, threshold, seed, random_connection, binarize);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_lut_backward_kernel(
    const float* input, unsigned long long input_stride,
    const int* connection_indices,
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
        const unsigned long long node =
            static_cast<unsigned long long>(connection_indices[out * lut_input_size + bit]);
        if (input[node * input_stride + frame] >= threshold) lut_index |= 1ULL << bit;
    }
    atomicAdd(&grad_table[out * table_size + lut_index],
              grad_output[out * grad_stride + frame]);
    const float gradient = grad_output[out * grad_stride + frame];
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        const unsigned long long node =
            static_cast<unsigned long long>(connection_indices[out * lut_input_size + bit]);
        atomicAdd(&grad_input[node * grad_input_stride + frame], gradient);
    }
}

extern "C" int bb5_lut_backward_f32(
    const float* input, unsigned long long input_stride,
    const int* connection_indices,
    unsigned long long input_nodes,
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
    const unsigned int input_grid_size =
        static_cast<unsigned int>((frames * input_nodes + block_size - 1) / block_size);
    bb5_zero_f32_kernel<<<input_grid_size, block_size, 0, bb5_cuda_stream()>>>(
        grad_input, grad_input_stride, frames, input_nodes);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    bb5_lut_backward_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, connection_indices, grad_output, grad_stride,
        grad_table, table_size, lut_input_size, grad_input, grad_input_stride,
        frames, outputs, threshold, seed, random_connection);
    error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_adam_update_kernel(
    float* table, float* gradient, float* first_moment, float* second_moment,
    unsigned long long size, float learning_rate, float beta1, float beta2,
    float correction1, float correction2, float epsilon)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= size) return;
    const float value = gradient[index];
    const float m = beta1 * first_moment[index] + (1.0f - beta1) * value;
    const float v = beta2 * second_moment[index] + (1.0f - beta2) * value * value;
    first_moment[index] = m;
    second_moment[index] = v;
    table[index] -= learning_rate * (m / correction1) /
        (sqrtf(v / correction2) + epsilon);
}

extern "C" int bb5_adam_update_f32(
    float* table, float* gradient, float* first_moment, float* second_moment,
    unsigned long long size, float learning_rate, float beta1, float beta2,
    float correction1, float correction2, float epsilon)
{
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_adam_update_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        table, gradient, first_moment, second_moment, size, learning_rate, beta1, beta2,
        correction1, correction2, epsilon);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_real_to_binary_forward_bit_kernel(
    const float* input, unsigned long long input_stride,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size, float threshold)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long output_frames = frames * modulation_size;
    const unsigned long long packed_frames = (output_frames + 7) / 8;
    if (index >= nodes * packed_frames) return;
    const unsigned long long node = index / packed_frames;
    const unsigned long long byte_index = index % packed_frames;
    unsigned char value = 0;
    for (unsigned long long bit = 0; bit < 8; ++bit) {
        const unsigned long long frame = byte_index * 8 + bit;
        if (frame >= output_frames) break;
        const unsigned long long source_frame = frame / modulation_size;
        const unsigned long long modulation = frame % modulation_size;
        const float cutoff = modulation_size == 1
            ? threshold
            : static_cast<float>(modulation + 1) /
              static_cast<float>(modulation_size + 1);
        if (input[node * input_stride + source_frame] > cutoff)
            value |= static_cast<unsigned char>(1U << bit);
    }
    output[node * output_stride + byte_index] = value;
}

extern "C" int bb5_real_to_binary_forward_bit(
    const float* input, unsigned long long input_stride,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long modulation_size, float threshold)
{
    const unsigned int block_size = 256;
    const unsigned long long size = nodes * ((frames * modulation_size + 7) / 8);
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_real_to_binary_forward_bit_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, nodes, modulation_size, threshold);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_binary_to_real_forward_bit_kernel(
    const unsigned char* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size, float negative, float positive)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const unsigned long long frame = index / nodes;
    const unsigned long long node = index % nodes;
    float sum = 0.0f;
    for (unsigned long long modulation = 0; modulation < integration_size; ++modulation) {
        const unsigned long long expanded_frame = frame * integration_size + modulation;
        const unsigned char packed =
            input[node * input_stride + expanded_frame / 8];
        const bool active = (packed & (1U << (expanded_frame % 8))) != 0;
        sum += active ? positive : negative;
    }
    output[node * output_stride + frame] =
        sum / static_cast<float>(integration_size);
}

extern "C" int bb5_binary_to_real_forward_bit(
    const unsigned char* input, unsigned long long input_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes,
    unsigned long long integration_size, float negative, float positive)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * nodes;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_binary_to_real_forward_bit_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, nodes,
        integration_size, negative, positive);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_average_lut_forward_bit_kernel(
    const unsigned char* input, unsigned long long input_stride,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long packed_frames = (frames + 7) / 8;
    if (index >= output_nodes * packed_frames) return;
    const unsigned long long output_node = index / packed_frames;
    const unsigned long long byte_index = index % packed_frames;
    const unsigned long long group_size = input_nodes / output_nodes;
    unsigned char value = 0;
    for (unsigned long long bit = 0; bit < 8; ++bit) {
        const unsigned long long frame = byte_index * 8 + bit;
        if (frame >= frames) break;
        unsigned long long sum = 0;
        for (unsigned long long offset = 0; offset < group_size; ++offset) {
            const unsigned long long node = output_node * group_size + offset;
            const unsigned char packed = input[node * input_stride + frame / 8];
            sum += (packed & (1U << (frame % 8))) != 0;
        }
        if (sum > 0) value |= static_cast<unsigned char>(1U << bit);
    }
    output[output_node * output_stride + byte_index] = value;
}

extern "C" int bb5_average_lut_forward_bit(
    const unsigned char* input, unsigned long long input_stride,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long input_nodes,
    unsigned long long output_nodes)
{
    const unsigned int block_size = 256;
    const unsigned long long size = output_nodes * ((frames + 7) / 8);
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_average_lut_forward_bit_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, input_nodes, output_nodes);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_lut_forward_bit_kernel(
    const unsigned char* input, unsigned long long input_stride,
    const int* connection_indices, const float* table,
    unsigned long long table_size, unsigned long long lut_input_size,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    int binarize)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long packed_frames = (frames + 7) / 8;
    if (index >= outputs * packed_frames) return;
    const unsigned long long out = index / packed_frames;
    const unsigned long long byte_index = index % packed_frames;
    unsigned char value = 0;
    for (unsigned long long bit = 0; bit < 8; ++bit) {
        const unsigned long long frame = byte_index * 8 + bit;
        if (frame >= frames) break;
        unsigned long long lut_index = 0;
        for (unsigned long long lut_bit = 0; lut_bit < lut_input_size; ++lut_bit) {
            const unsigned long long node =
                static_cast<unsigned long long>(
                    connection_indices[out * lut_input_size + lut_bit]);
            const unsigned char packed = input[node * input_stride + frame / 8];
            if ((packed & (1U << (frame % 8))) != 0)
                lut_index |= 1ULL << lut_bit;
        }
        const float table_value = table[out * table_size + lut_index];
        if (binarize ? (table_value > 0.5f) : (table_value >= threshold))
            value |= static_cast<unsigned char>(1U << bit);
    }
    output[out * output_stride + byte_index] = value;
}

extern "C" int bb5_lut_forward_bit(
    const unsigned char* input, unsigned long long input_stride,
    const int* connection_indices, const float* table,
    unsigned long long table_size, unsigned long long lut_input_size,
    unsigned char* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long outputs, float threshold,
    int binarize)
{
    const unsigned int block_size = 256;
    const unsigned long long size = outputs * ((frames + 7) / 8);
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_lut_forward_bit_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, connection_indices, table, table_size, lut_input_size,
        output, output_stride, frames, outputs, threshold, binarize);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_lut_backward_bit_kernel(
    const unsigned char* input, unsigned long long input_stride,
    const int* connection_indices, const float* grad_output,
    unsigned long long grad_stride, float* grad_table,
    unsigned long long table_size, unsigned long long lut_input_size,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long outputs)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * outputs) return;
    const unsigned long long frame = index / outputs;
    const unsigned long long out = index % outputs;
    unsigned long long lut_index = 0;
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        const unsigned long long node =
            static_cast<unsigned long long>(connection_indices[out * lut_input_size + bit]);
        const unsigned char packed = input[node * input_stride + frame / 8];
        if ((packed & (1U << (frame % 8))) != 0) lut_index |= 1ULL << bit;
    }
    const float gradient = grad_output[out * grad_stride + frame];
    atomicAdd(&grad_table[out * table_size + lut_index], gradient);
    for (unsigned long long bit = 0; bit < lut_input_size; ++bit) {
        const unsigned long long node =
            static_cast<unsigned long long>(connection_indices[out * lut_input_size + bit]);
        atomicAdd(&grad_input[node * grad_input_stride + frame], gradient);
    }
}

extern "C" int bb5_lut_backward_bit(
    const unsigned char* input, unsigned long long input_stride,
    const int* connection_indices, unsigned long long input_nodes,
    const float* grad_output, unsigned long long grad_stride,
    float* grad_table, unsigned long long table_size, unsigned long long lut_input_size,
    float* grad_input, unsigned long long grad_input_stride,
    unsigned long long frames, unsigned long long outputs)
{
    const unsigned int block_size = 256;
    const unsigned long long size = frames * outputs;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    const unsigned int input_grid_size =
        static_cast<unsigned int>((frames * input_nodes + block_size - 1) / block_size);
    bb5_zero_f32_kernel<<<input_grid_size, block_size, 0, bb5_cuda_stream()>>>(
        grad_input, grad_input_stride, frames, input_nodes);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    bb5_lut_backward_bit_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, connection_indices, grad_output, grad_stride,
        grad_table, table_size, lut_input_size, grad_input, grad_input_stride,
        frames, outputs);
    error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}
