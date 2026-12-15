// Dense, convolution, pooling and ReLU kernels (used by src/cuda/kernels/models.rs).

#include "common.cuh"

extern "C" __global__ void bb5_relu_forward_kernel(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, unsigned long long frames,
    unsigned long long nodes)
{
    const auto index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const auto frame = index / nodes;
    const auto node = index % nodes;
    output[node * output_stride + frame] =
        input[node * input_stride + frame] > 0.0f
            ? input[node * input_stride + frame]
            : 0.0f;
}

extern "C" int bb5_relu_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, unsigned long long frames,
    unsigned long long nodes)
{
    const unsigned int block_size = 256;
    const auto size = frames * nodes;
    bb5_relu_forward_kernel<<<static_cast<unsigned int>(
        (size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames, nodes);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) return static_cast<int>(launch_error);
    return static_cast<int>(cudaStreamSynchronize(bb5_cuda_stream()));
}

extern "C" __global__ void bb5_relu_backward_kernel(
    const float* input, unsigned long long input_stride,
    const float* gradient, unsigned long long gradient_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const auto index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const auto frame = index / nodes;
    const auto node = index % nodes;
    output[node * output_stride + frame] =
        input[node * input_stride + frame] > 0.0f
            ? gradient[node * gradient_stride + frame]
            : 0.0f;
}

extern "C" int bb5_relu_backward_f32(
    const float* input, unsigned long long input_stride,
    const float* gradient, unsigned long long gradient_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned int block_size = 256;
    const auto size = frames * nodes;
    bb5_relu_backward_kernel<<<static_cast<unsigned int>(
        (size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, gradient, gradient_stride, output, output_stride,
        frames, nodes);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) return static_cast<int>(launch_error);
    return static_cast<int>(cudaStreamSynchronize(bb5_cuda_stream()));
}

extern "C" __global__ void bb5_dense_forward_kernel(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, const float* weights, const float* bias,
    unsigned long long frames, unsigned long long input_size, unsigned long long output_size)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * output_size) return;
    const unsigned long long frame = index / output_size;
    const unsigned long long output_node = index % output_size;
    float value = bias[output_node];
    for (unsigned long long input_node = 0; input_node < input_size; ++input_node)
        value += weights[output_node * input_size + input_node] *
            input[input_node * input_stride + frame];
    output[output_node * output_stride + frame] = value;
}

extern "C" int bb5_dense_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, const float* weights, const float* bias,
    unsigned long long frames, unsigned long long input_size, unsigned long long output_size)
{
    const unsigned int block_size = 256;
    const auto size = frames * output_size;
    bb5_dense_forward_kernel<<<static_cast<unsigned int>((size + block_size - 1) / block_size),
        block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, weights, bias, frames, input_size, output_size);
    return static_cast<int>(cudaGetLastError());
}

extern "C" __global__ void bb5_dense_input_gradient_kernel(
    const float* gradient, unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, const float* weights,
    unsigned long long frames, unsigned long long input_size, unsigned long long output_size)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * input_size) return;
    const unsigned long long frame = index / input_size;
    const unsigned long long input_node = index % input_size;
    float value = 0.0f;
    for (unsigned long long output_node = 0; output_node < output_size; ++output_node)
        value += gradient[output_node * gradient_stride + frame] *
            weights[output_node * input_size + input_node];
    input_gradient[input_node * input_gradient_stride + frame] = value;
}

extern "C" __global__ void bb5_dense_weight_gradient_kernel(
    const float* input, unsigned long long input_stride, const float* gradient,
    unsigned long long gradient_stride, float* grad_weights, float* grad_bias,
    unsigned long long frames, unsigned long long input_size, unsigned long long output_size)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < output_size * input_size) {
        const unsigned long long output_node = index / input_size;
        const unsigned long long input_node = index % input_size;
        float value = 0.0f;
        for (unsigned long long frame = 0; frame < frames; ++frame)
            value += input[input_node * input_stride + frame] *
                gradient[output_node * gradient_stride + frame];
        grad_weights[index] += value;
    }
    if (index < output_size) {
        float value = 0.0f;
        for (unsigned long long frame = 0; frame < frames; ++frame)
            value += gradient[index * gradient_stride + frame];
        grad_bias[index] += value;
    }
}

extern "C" int bb5_dense_backward_f32(
    const float* input, unsigned long long input_stride, const float* gradient,
    unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, float* grad_weights, float* grad_bias,
    const float* weights, unsigned long long frames, unsigned long long input_size,
    unsigned long long output_size)
{
    const unsigned int block_size = 256;
    const auto input_size_total = frames * input_size;
    bb5_dense_input_gradient_kernel<<<static_cast<unsigned int>(
        (input_size_total + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        gradient, gradient_stride, input_gradient, input_gradient_stride, weights,
        frames, input_size, output_size);
    const auto parameter_size = output_size * input_size;
    const auto launch_size = parameter_size > output_size ? parameter_size : output_size;
    bb5_dense_weight_gradient_kernel<<<static_cast<unsigned int>(
        (launch_size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, gradient, gradient_stride, grad_weights, grad_bias,
        frames, input_size, output_size);
    return static_cast<int>(cudaGetLastError());
}
