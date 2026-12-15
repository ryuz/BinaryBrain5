#include <cuda_runtime.h>

static cudaStream_t bb5_cuda_stream()
{
    static cudaStream_t stream = [] {
        cudaStream_t value = nullptr;
        if (cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) != cudaSuccess)
            return static_cast<cudaStream_t>(nullptr);
        return value;
    }();
    return stream;
}

static cudaStream_t bb5_cuda_copy_stream()
{
    static cudaStream_t stream = [] {
        cudaStream_t value = nullptr;
        if (cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) != cudaSuccess)
            return static_cast<cudaStream_t>(nullptr);
        return value;
    }();
    return stream;
}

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

static cudaEvent_t bb5_cuda_compute_event()
{
    static cudaEvent_t event = [] {
        cudaEvent_t value = nullptr;
        if (cudaEventCreateWithFlags(&value, cudaEventDisableTiming) != cudaSuccess)
            return static_cast<cudaEvent_t>(nullptr);
        return value;
    }();
    return event;
}

// The copy stream must not overwrite a (possibly pooled and reused) device
// allocation while kernels queued on the compute stream may still access it.
extern "C" int bb5_cuda_prefetch_h2d(
    void* destination, const void* source, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_copy_stream();
    const cudaStream_t compute = bb5_cuda_stream();
    const cudaEvent_t event = bb5_cuda_compute_event();
    if (stream == nullptr || compute == nullptr || event == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    cudaError_t code = cudaEventRecord(event, compute);
    if (code != cudaSuccess)
        return static_cast<int>(code);
    code = cudaStreamWaitEvent(stream, event, 0);
    if (code != cudaSuccess)
        return static_cast<int>(code);
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, size, cudaMemcpyHostToDevice, stream));
}

// Host-to-device copy ordered on the compute stream. The kernels run on a
// cudaStreamNonBlocking stream, which does not synchronize with the legacy
// default stream used by plain cudaMemcpy.
extern "C" int bb5_cuda_memcpy_h2d(
    void* destination, const void* source, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_stream();
    if (stream == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, size, cudaMemcpyHostToDevice, stream));
}

// Memset ordered on the compute stream (see bb5_cuda_memcpy_h2d).
extern "C" int bb5_cuda_memset(void* destination, int value, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_stream();
    if (stream == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    return static_cast<int>(cudaMemsetAsync(destination, value, size, stream));
}

extern "C" int bb5_cuda_synchronize_copy()
{
    const cudaStream_t stream = bb5_cuda_copy_stream();
    return stream == nullptr
        ? static_cast<int>(cudaErrorInitializationError)
        : static_cast<int>(cudaStreamSynchronize(stream));
}

extern "C" int bb5_cuda_synchronize()
{
    const cudaStream_t stream = bb5_cuda_stream();
    return stream == nullptr
        ? static_cast<int>(cudaSuccess)
        : static_cast<int>(cudaStreamSynchronize(stream));
}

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

extern "C" __global__ void bb5_zero_f32_kernel(
    float* values, unsigned long long stride,
    unsigned long long frames, unsigned long long nodes);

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

extern "C" __global__ void bb5_zero_f32_kernel(
    float* values, unsigned long long stride,
    unsigned long long frames, unsigned long long nodes)
{
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= frames * nodes) return;
    const unsigned long long node = index / frames;
    const unsigned long long frame = index % frames;
    values[node * stride + frame] = 0.0f;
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

extern "C" __global__ void bb5_softmax_cross_entropy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes, double gradient_scale)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;

    double maximum = -1.0e300;
    for (unsigned long long node = 0; node < nodes; ++node) {
        maximum = fmax(maximum, static_cast<double>(logits[node * logits_stride + frame]));
    }
    double sum = 0.0;
    for (unsigned long long node = 0; node < nodes; ++node) {
        sum += exp(static_cast<double>(logits[node * logits_stride + frame]) - maximum);
    }
    sum = fmax(sum, 1.0e-20);

    double target_sum = 0.0;
    for (unsigned long long node = 0; node < nodes; ++node) {
        target_sum += static_cast<double>(target[node * target_stride + frame]);
    }
    double loss = 0.0;
    if (target_sum > 0.0f) {
        for (unsigned long long node = 0; node < nodes; ++node) {
            const double probability =
                exp(static_cast<double>(logits[node * logits_stride + frame]) - maximum) / sum;
            const double label = static_cast<double>(target[node * target_stride + frame]);
            if (label > 0.0) loss -= label * log(probability + 1.0e-7);
            gradient[node * gradient_stride + frame] = static_cast<float>(
                (target_sum * probability - label) * gradient_scale);
        }
    } else {
        for (unsigned long long node = 0; node < nodes; ++node) {
            gradient[node * gradient_stride + frame] = 0.0f;
        }
    }
    statistics[frame] = static_cast<float>(loss);
    statistics[statistics_stride + frame] = static_cast<float>(target_sum);
}

extern "C" int bb5_softmax_cross_entropy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes, double gradient_scale)
{
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_softmax_cross_entropy_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        logits, logits_stride, target, target_stride, gradient, gradient_stride,
        statistics, statistics_stride, frames, nodes, gradient_scale);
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
    bb5_categorical_accuracy_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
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
