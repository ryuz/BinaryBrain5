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

extern "C" __global__ void bb5_conv2d_forward_kernel(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, const float* weights, const float* bias,
    unsigned long long frames, unsigned long long input_channels,
    unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_channels, unsigned long long output_height,
    unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width, unsigned long long stride_height,
    unsigned long long stride_width, unsigned long long pad_y, unsigned long long pad_x)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long output_nodes = output_channels * output_height * output_width;
    if (index >= frames * output_nodes) return;
    const unsigned long long frame = index / output_nodes;
    const unsigned long long node = index % output_nodes;
    const unsigned long long output_channel = node / (output_height * output_width);
    const unsigned long long position = node % (output_height * output_width);
    const unsigned long long output_y = position / output_width;
    const unsigned long long output_x = position % output_width;
    float value = bias[output_channel];
    for (unsigned long long input_channel = 0; input_channel < input_channels; ++input_channel)
        for (unsigned long long filter_y = 0; filter_y < filter_height; ++filter_y) {
            const auto y = output_y * stride_height + filter_y;
            if (y < pad_y || y - pad_y >= input_height) continue;
            for (unsigned long long filter_x = 0; filter_x < filter_width; ++filter_x) {
                const auto x = output_x * stride_width + filter_x;
                if (x < pad_x || x - pad_x >= input_width) continue;
                const auto input_node = (input_channel * input_height + y - pad_y) * input_width + x - pad_x;
                const auto weight_node =
                    ((output_channel * input_channels + input_channel) * filter_height + filter_y) *
                    filter_width + filter_x;
                value += weights[weight_node] * input[input_node * input_stride + frame];
            }
        }
    output[node * output_stride + frame] = value;
}

extern "C" int bb5_conv2d_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, const float* weights, const float* bias,
    unsigned long long frames, unsigned long long input_channels,
    unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_channels, unsigned long long output_height,
    unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width, unsigned long long stride_height,
    unsigned long long stride_width, unsigned long long pad_y, unsigned long long pad_x)
{
    const unsigned int block_size = 256;
    const auto size = frames * output_channels * output_height * output_width;
    bb5_conv2d_forward_kernel<<<static_cast<unsigned int>((size + block_size - 1) / block_size),
        block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, weights, bias, frames, input_channels,
        input_height, input_width, output_channels, output_height, output_width, filter_height,
        filter_width, stride_height, stride_width, pad_y, pad_x);
    return static_cast<int>(cudaGetLastError());
}

extern "C" __global__ void bb5_conv2d_input_gradient_kernel(
    const float* gradient, unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, const float* weights, unsigned long long frames,
    unsigned long long input_channels, unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_channels, unsigned long long output_height, unsigned long long output_width,
    unsigned long long filter_height, unsigned long long filter_width, unsigned long long stride_height,
    unsigned long long stride_width, unsigned long long pad_y, unsigned long long pad_x)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto input_nodes = input_channels * input_height * input_width;
    if (index >= frames * input_nodes) return;
    const auto frame = index / input_nodes;
    const auto input_node = index % input_nodes;
    const auto input_channel = input_node / (input_height * input_width);
    const auto position = input_node % (input_height * input_width);
    const auto input_y = position / input_width;
    const auto input_x = position % input_width;
    float value = 0.0f;
    for (unsigned long long output_channel = 0; output_channel < output_channels; ++output_channel)
        for (unsigned long long output_y = 0; output_y < output_height; ++output_y)
            for (unsigned long long output_x = 0; output_x < output_width; ++output_x)
                for (unsigned long long filter_y = 0; filter_y < filter_height; ++filter_y) {
                    const auto y = output_y * stride_height + filter_y;
                    if (y < pad_y || y - pad_y != input_y) continue;
                    for (unsigned long long filter_x = 0; filter_x < filter_width; ++filter_x) {
                        const auto x = output_x * stride_width + filter_x;
                        if (x < pad_x || x - pad_x != input_x) continue;
                        const auto weight_node =
                            ((output_channel * input_channels + input_channel) * filter_height + filter_y) *
                            filter_width + filter_x;
                        const auto output_node =
                            (output_channel * output_height + output_y) * output_width + output_x;
                        value += gradient[output_node * gradient_stride + frame] * weights[weight_node];
                    }
                }
    input_gradient[input_node * input_gradient_stride + frame] = value;
}

extern "C" __global__ void bb5_conv2d_weight_gradient_kernel(
    const float* input, unsigned long long input_stride, const float* gradient,
    unsigned long long gradient_stride, float* grad_weights, float* grad_bias,
    const float* weights, unsigned long long frames, unsigned long long input_channels,
    unsigned long long input_height, unsigned long long input_width, unsigned long long output_channels,
    unsigned long long output_height, unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width, unsigned long long stride_height, unsigned long long stride_width,
    unsigned long long pad_y, unsigned long long pad_x)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto weight_count = output_channels * input_channels * filter_height * filter_width;
    if (index < weight_count) {
        const auto filter_x = index % filter_width;
        const auto filter_y = (index / filter_width) % filter_height;
        const auto input_channel = (index / (filter_width * filter_height)) % input_channels;
        const auto output_channel = index / (filter_width * filter_height * input_channels);
        float value = 0.0f;
        for (unsigned long long frame = 0; frame < frames; ++frame)
            for (unsigned long long output_y = 0; output_y < output_height; ++output_y) {
                const auto y = output_y * stride_height + filter_y;
                if (y < pad_y || y - pad_y >= input_height) continue;
                for (unsigned long long output_x = 0; output_x < output_width; ++output_x) {
                    const auto x = output_x * stride_width + filter_x;
                    if (x < pad_x || x - pad_x >= input_width) continue;
                    const auto input_node = (input_channel * input_height + y - pad_y) * input_width + x - pad_x;
                    const auto output_node = (output_channel * output_height + output_y) * output_width + output_x;
                    value += input[input_node * input_stride + frame] *
                        gradient[output_node * gradient_stride + frame];
                }
            }
        grad_weights[index] += value;
    }
    if (index < output_channels) {
        float value = 0.0f;
        for (unsigned long long frame = 0; frame < frames; ++frame)
            for (unsigned long long output_y = 0; output_y < output_height; ++output_y)
                for (unsigned long long output_x = 0; output_x < output_width; ++output_x)
                    value += gradient[((index * output_height + output_y) * output_width + output_x) *
                        gradient_stride + frame];
        grad_bias[index] += value;
    }
}

extern "C" int bb5_conv2d_backward_f32(
    const float* input, unsigned long long input_stride, const float* gradient,
    unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, float* grad_weights, float* grad_bias,
    const float* weights, unsigned long long frames, unsigned long long input_channels,
    unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_channels, unsigned long long output_height,
    unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width, unsigned long long stride_height,
    unsigned long long stride_width, unsigned long long pad_y, unsigned long long pad_x)
{
    const unsigned int block_size = 256;
    const auto input_size = frames * input_channels * input_height * input_width;
    bb5_conv2d_input_gradient_kernel<<<static_cast<unsigned int>(
        (input_size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        gradient, gradient_stride, input_gradient, input_gradient_stride, weights, frames,
        input_channels, input_height, input_width, output_channels, output_height, output_width,
        filter_height, filter_width, stride_height, stride_width, pad_y, pad_x);
    const auto weight_count = output_channels * input_channels * filter_height * filter_width;
    const auto launch_size = weight_count > output_channels ? weight_count : output_channels;
    bb5_conv2d_weight_gradient_kernel<<<static_cast<unsigned int>(
        (launch_size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, gradient, gradient_stride, grad_weights, grad_bias, weights, frames,
        input_channels, input_height, input_width, output_channels, output_height, output_width,
        filter_height, filter_width, stride_height, stride_width, pad_y, pad_x);
    return static_cast<int>(cudaGetLastError());
}

extern "C" __global__ void bb5_max_pooling2d_forward_kernel(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, float* argmax, unsigned long long frames,
    unsigned long long channels, unsigned long long input_height,
    unsigned long long input_width, unsigned long long output_height,
    unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto output_nodes = channels * output_height * output_width;
    if (index >= frames * output_nodes) return;
    const auto frame = index / output_nodes;
    const auto node = index % output_nodes;
    const auto channel = node / (output_height * output_width);
    const auto position = node % (output_height * output_width);
    const auto output_y = position / output_width;
    const auto output_x = position % output_width;
    const auto y_start = output_y * filter_height;
    const auto x_start = output_x * filter_width;
    float best = -INFINITY;
    unsigned long long best_node = 0;
    for (unsigned long long filter_y = 0; filter_y < filter_height; ++filter_y) {
        const auto y = y_start + filter_y;
        if (y >= input_height) continue;
        for (unsigned long long filter_x = 0; filter_x < filter_width; ++filter_x) {
            const auto x = x_start + filter_x;
            if (x >= input_width) continue;
            const auto input_node = (channel * input_height + y) * input_width + x;
            const auto value = input[input_node * input_stride + frame];
            if (value > best) {
                best = value;
                best_node = input_node;
            }
        }
    }
    output[node * output_stride + frame] = best;
    argmax[index] = static_cast<float>(best_node);
}

extern "C" int bb5_max_pooling2d_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, float* argmax, unsigned long long frames,
    unsigned long long channels, unsigned long long input_height,
    unsigned long long input_width, unsigned long long output_height,
    unsigned long long output_width, unsigned long long filter_height,
    unsigned long long filter_width)
{
    const unsigned int block_size = 256;
    const auto size = frames * channels * output_height * output_width;
    bb5_max_pooling2d_forward_kernel<<<static_cast<unsigned int>(
        (size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, argmax, frames, channels, input_height,
        input_width, output_height, output_width, filter_height, filter_width);
    return static_cast<int>(cudaGetLastError());
}

extern "C" __global__ void bb5_max_pooling2d_backward_kernel(
    const float* gradient, unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, const float* argmax,
    unsigned long long frames, unsigned long long channels,
    unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_height, unsigned long long output_width)
{
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto input_nodes = channels * input_height * input_width;
    if (index >= frames * input_nodes) return;
    const auto frame = index / input_nodes;
    const auto input_node = index % input_nodes;
    const auto output_nodes = channels * output_height * output_width;
    float value = 0.0f;
    for (unsigned long long output_node = 0; output_node < output_nodes; ++output_node) {
        const auto argmax_index = frame * output_nodes + output_node;
        if (static_cast<unsigned long long>(argmax[argmax_index]) == input_node)
            value += gradient[output_node * gradient_stride + frame];
    }
    input_gradient[input_node * input_gradient_stride + frame] = value;
}

extern "C" int bb5_max_pooling2d_backward_f32(
    const float* gradient, unsigned long long gradient_stride,
    float* input_gradient, unsigned long long input_gradient_stride,
    const float* argmax, unsigned long long frames, unsigned long long channels,
    unsigned long long input_height, unsigned long long input_width,
    unsigned long long output_height, unsigned long long output_width)
{
    const unsigned int block_size = 256;
    const auto size = frames * channels * input_height * input_width;
    bb5_max_pooling2d_backward_kernel<<<static_cast<unsigned int>(
        (size + block_size - 1) / block_size), block_size, 0, bb5_cuda_stream()>>>(
        gradient, gradient_stride, input_gradient, input_gradient_stride, argmax, frames,
        channels, input_height, input_width, output_height, output_width);
    return static_cast<int>(cudaGetLastError());
}
