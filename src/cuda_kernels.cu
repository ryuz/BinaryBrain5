#include <cuda_runtime.h>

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
    bb5_real_to_binary_forward_kernel<<<grid_size, block_size>>>(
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
    bb5_real_to_binary_backward_kernel<<<grid_size, block_size>>>(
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
    bb5_binary_to_real_forward_kernel<<<grid_size, block_size>>>(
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
    bb5_binary_to_real_backward_kernel<<<grid_size, block_size>>>(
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
    bb5_average_lut_forward_kernel<<<grid_size, block_size>>>(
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
    bb5_average_lut_backward_kernel<<<grid_size, block_size>>>(
        grad_output, grad_output_stride, grad_input, grad_input_stride,
        frames, input_nodes, output_nodes);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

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
    return 0;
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
    return 0;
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
    bb5_lut_backward_kernel<<<grid_size, block_size>>>(
        input, input_stride, input_nodes, grad_output, grad_stride,
        grad_table, table_size, lut_input_size, grad_input, grad_input_stride,
        frames, outputs, threshold, seed, random_connection);
    error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    return 0;
}

extern "C" __global__ void bb5_softmax_cross_entropy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;

    float maximum = -1.0e30f;
    for (unsigned long long node = 0; node < nodes; ++node) {
        maximum = fmaxf(maximum, logits[node * logits_stride + frame]);
    }
    float sum = 0.0f;
    for (unsigned long long node = 0; node < nodes; ++node) {
        sum += expf(logits[node * logits_stride + frame] - maximum);
    }
    sum = fmaxf(sum, 1.0e-20f);

    float target_sum = 0.0f;
    for (unsigned long long node = 0; node < nodes; ++node) {
        target_sum += target[node * target_stride + frame];
    }
    float loss = 0.0f;
    if (target_sum > 0.0f) {
        for (unsigned long long node = 0; node < nodes; ++node) {
            const float probability =
                expf(logits[node * logits_stride + frame] - maximum) / sum;
            const float label = target[node * target_stride + frame];
            if (label > 0.0f) loss -= label * logf(probability + 1.0e-7f);
            gradient[node * gradient_stride + frame] =
                (target_sum * probability - label) / target_sum;
        }
    } else {
        for (unsigned long long node = 0; node < nodes; ++node) {
            gradient[node * gradient_stride + frame] = 0.0f;
        }
    }
    statistics[frame] = loss;
    statistics[statistics_stride + frame] = target_sum;
}

extern "C" int bb5_softmax_cross_entropy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_softmax_cross_entropy_kernel<<<grid_size, block_size>>>(
        logits, logits_stride, target, target_stride, gradient, gradient_stride,
        statistics, statistics_stride, frames, nodes);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

extern "C" __global__ void bb5_categorical_accuracy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;

    unsigned long long predicted = 0;
    unsigned long long expected = 0;
    float predicted_value = -1.0e30f;
    float expected_value = -1.0e30f;
    bool valid = false;
    for (unsigned long long node = 0; node < nodes; ++node) {
        const float prediction = logits[node * logits_stride + frame];
        const float label = target[node * target_stride + frame];
        if (prediction > predicted_value) {
            predicted_value = prediction;
            predicted = node;
        }
        if (label > expected_value) {
            expected_value = label;
            expected = node;
        }
        valid = valid || label > 0.0f;
    }
    statistics[frame] = valid && predicted == expected ? 1.0f : 0.0f;
    statistics[statistics_stride + frame] = valid ? 1.0f : 0.0f;
}

extern "C" int bb5_categorical_accuracy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_categorical_accuracy_kernel<<<grid_size, block_size>>>(
        logits, logits_stride, target, target_stride, statistics, statistics_stride,
        frames, nodes);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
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
    gradient[index] = 0.0f;
}

extern "C" int bb5_adam_update_f32(
    float* table, float* gradient, float* first_moment, float* second_moment,
    unsigned long long size, float learning_rate, float beta1, float beta2,
    float correction1, float correction2, float epsilon)
{
    const unsigned int block_size = 256;
    const unsigned int grid_size =
        static_cast<unsigned int>((size + block_size - 1) / block_size);
    bb5_adam_update_kernel<<<grid_size, block_size>>>(
        table, gradient, first_moment, second_moment, size, learning_rate, beta1, beta2,
        correction1, correction2, epsilon);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}
