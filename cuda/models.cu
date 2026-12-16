// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Dense (cuBLAS GEMM) and ReLU kernels (used by src/cuda/kernels/models.rs).
//
// Frame buffers are node-major: element (frame, node) is at
// node * stride + frame, i.e. a column-major [frames x nodes] matrix with
// leading dimension `stride`. Dense weights are [output][input] row-major,
// i.e. a column-major [input x output] matrix with leading dimension `input`.

#include "common.cuh"

#include <cublas_v2.h>

namespace {

cublasHandle_t dense_handle()
{
    static cublasHandle_t handle = [] {
        cublasHandle_t h = nullptr;
        cublasCreate(&h);
        // Plain FP32 GEMM (no TF32), as BinaryBrain4.
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        return h;
    }();
    cublasSetStream(handle, bb5_cuda_stream());
    return handle;
}

int cublas_status(cublasStatus_t status)
{
    // Distinct from CUDA runtime error codes.
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + static_cast<int>(status);
}

constexpr unsigned kThreads = 256;

__global__ void relu_forward_kernel(
    const float* x, unsigned long long x_stride, float* y, unsigned long long y_stride,
    unsigned long long frames)
{
    const auto frame = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto node = bb5_grid_node();
    if (frame >= frames) return;
    const float v = x[node * x_stride + frame];
    y[node * y_stride + frame] = v > 0.0f ? v : 0.0f;
}

__global__ void relu_backward_kernel(
    const float* x, unsigned long long x_stride, const float* dy, unsigned long long dy_stride,
    float* dx, unsigned long long dx_stride, unsigned long long frames)
{
    const auto frame = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto node = bb5_grid_node();
    if (frame >= frames) return;
    dx[node * dx_stride + frame] =
        x[node * x_stride + frame] > 0.0f ? dy[node * dy_stride + frame] : 0.0f;
}

__global__ void bias_fill_kernel(
    float* y, unsigned long long y_stride, const float* bias, unsigned long long frames)
{
    const auto frame = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto node = bb5_grid_node();
    if (frame >= frames) return;
    y[node * y_stride + frame] = bias[node];
}

// grad_bias[node] += sum over frames of dy (one block per node).
__global__ void bias_gradient_kernel(
    const float* dy, unsigned long long dy_stride, float* grad_bias, unsigned long long frames)
{
    __shared__ float partial[kThreads];
    const auto node = static_cast<unsigned long long>(blockIdx.x);
    float sum = 0.0f;
    for (unsigned long long frame = threadIdx.x; frame < frames; frame += blockDim.x)
        sum += dy[node * dy_stride + frame];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) grad_bias[node] += partial[0];
}

dim3 frame_grid(unsigned long long frames, unsigned long long nodes)
{
    return bb5_node_grid((frames + kThreads - 1) / kThreads, nodes);
}

int launch_status()
{
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int bb5_relu_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, unsigned long long frames,
    unsigned long long nodes)
{
    if (frames == 0 || nodes == 0) return 0;
    relu_forward_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        input, input_stride, output, output_stride, frames);
    return launch_status();
}

extern "C" int bb5_relu_backward_f32(
    const float* input, unsigned long long input_stride,
    const float* gradient, unsigned long long gradient_stride,
    float* output, unsigned long long output_stride,
    unsigned long long frames, unsigned long long nodes)
{
    if (frames == 0 || nodes == 0) return 0;
    relu_backward_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        input, input_stride, gradient, gradient_stride, output, output_stride, frames);
    return launch_status();
}

// y = x W^T + b: Y[F x Out] = X[F x In] * Wcm[In x Out].
extern "C" int bb5_dense_forward_f32(
    const float* input, unsigned long long input_stride, float* output,
    unsigned long long output_stride, const float* weights, const float* bias,
    unsigned long long frames, unsigned long long input_size, unsigned long long output_size)
{
    if (frames == 0 || output_size == 0) return 0;
    bias_fill_kernel<<<frame_grid(frames, output_size), kThreads, 0, bb5_cuda_stream()>>>(
        output, output_stride, bias, frames);
    if (const int status = launch_status()) return status;
    if (input_size == 0) return 0;
    const float one = 1.0f;
    return cublas_status(cublasSgemm(
        dense_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
        static_cast<int>(frames), static_cast<int>(output_size), static_cast<int>(input_size),
        &one, input, static_cast<int>(input_stride), weights, static_cast<int>(input_size),
        &one, output, static_cast<int>(output_stride)));
}

// dX[F x In] = dY[F x Out] * Wcm^T, dWcm[In x Out] += X^T * dY, db += colsum(dY).
extern "C" int bb5_dense_backward_f32(
    const float* input, unsigned long long input_stride, const float* gradient,
    unsigned long long gradient_stride, float* input_gradient,
    unsigned long long input_gradient_stride, float* grad_weights, float* grad_bias,
    const float* weights, unsigned long long frames, unsigned long long input_size,
    unsigned long long output_size)
{
    if (frames == 0 || (input_size == 0 && output_size == 0)) return 0;
    const float zero = 0.0f;
    const float one = 1.0f;
    cublasHandle_t handle = dense_handle();
    if (input_size > 0) {
        if (output_size == 0) {
            bb5_zero_f32_kernel<<<static_cast<unsigned>((frames * input_size + kThreads - 1) / kThreads),
                                  kThreads, 0, bb5_cuda_stream()>>>(
                input_gradient, input_gradient_stride, frames, input_size);
            return launch_status();
        }
        int status = cublas_status(cublasSgemm(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            static_cast<int>(frames), static_cast<int>(input_size), static_cast<int>(output_size),
            &one, gradient, static_cast<int>(gradient_stride), weights,
            static_cast<int>(input_size), &zero, input_gradient,
            static_cast<int>(input_gradient_stride)));
        if (status) return status;
        status = cublas_status(cublasSgemm(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(input_size), static_cast<int>(output_size), static_cast<int>(frames),
            &one, input, static_cast<int>(input_stride), gradient,
            static_cast<int>(gradient_stride), &one, grad_weights,
            static_cast<int>(input_size)));
        if (status) return status;
    }
    if (output_size > 0) {
        bias_gradient_kernel<<<static_cast<unsigned>(output_size), kThreads, 0,
                               bb5_cuda_stream()>>>(gradient, gradient_stride, grad_bias, frames);
    }
    return launch_status();
}
