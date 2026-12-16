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

#include <dlfcn.h>

#include <cstdlib>

#include <mutex>
#include <string>
#include <vector>

// cuBLAS is opened at run time (dlopen) on the first GEMM, so the module
// loads without it: from BB5_CUBLAS_PATH (a file) when set, else from the
// directories added by bb5_cublas_add_search_dir
// (the Python module adds the pip `nvidia-cublas` package), then by soname
// (LD_LIBRARY_PATH, the build-time CUDA Toolkit RUNPATH, ldconfig).

// Returned when libcublas cannot be opened (see TensorError's message).
constexpr int kCublasNotFound = 19999;

namespace {

constexpr const char* kCublasSoname = "libcublas.so.13";

using CreateFn = cublasStatus_t (*)(cublasHandle_t*);
using SetStreamFn = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
using SetMathModeFn = cublasStatus_t (*)(cublasHandle_t, cublasMath_t);
using SgemmFn = cublasStatus_t (*)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const float*,
    const float*, int, const float*, int, const float*, float*, int);

struct Cublas {
    bool tried = false;
    void* library = nullptr;
    SetStreamFn set_stream = nullptr;
    SgemmFn sgemm = nullptr;
    cublasHandle_t handle = nullptr;
};

std::mutex& cublas_mutex()
{
    static std::mutex mutex;
    return mutex;
}

std::vector<std::string>& cublas_dirs()
{
    static std::vector<std::string> dirs;
    return dirs;
}

void* open_cublas()
{
    // BB5_CUBLAS_PATH: the library file to use (nothing else is tried).
    if (const char* path = getenv("BB5_CUBLAS_PATH"); path && *path) {
        return dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    }
    for (const std::string& dir : cublas_dirs()) {
        const std::string path = dir + "/" + kCublasSoname;
        if (void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL)) return library;
    }
    return dlopen(kCublasSoname, RTLD_NOW | RTLD_GLOBAL);
}

// The loaded cuBLAS with its handle, or nullptr when it is not available.
Cublas* cublas()
{
    static Cublas state;
    std::lock_guard<std::mutex> lock(cublas_mutex());
    if (!state.tried) {
        state.tried = true;
        void* library = open_cublas();
        if (library) {
            auto create = reinterpret_cast<CreateFn>(dlsym(library, "cublasCreate_v2"));
            auto set_math_mode =
                reinterpret_cast<SetMathModeFn>(dlsym(library, "cublasSetMathMode"));
            state.set_stream = reinterpret_cast<SetStreamFn>(dlsym(library, "cublasSetStream_v2"));
            state.sgemm = reinterpret_cast<SgemmFn>(dlsym(library, "cublasSgemm_v2"));
            if (create && set_math_mode && state.set_stream && state.sgemm
                && create(&state.handle) == CUBLAS_STATUS_SUCCESS) {
                // Plain FP32 GEMM (no TF32), as BinaryBrain4.
                set_math_mode(state.handle, CUBLAS_DEFAULT_MATH);
                state.library = library;
            } else {
                state.handle = nullptr;
            }
        }
    }
    if (!state.library) return nullptr;
    state.set_stream(state.handle, bb5_cuda_stream());
    return &state;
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
    Cublas* blas = cublas();
    if (!blas) return kCublasNotFound;
    return cublas_status(blas->sgemm(
        blas->handle, CUBLAS_OP_N, CUBLAS_OP_N,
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
    if (input_size > 0) {
        if (output_size == 0) {
            bb5_zero_f32_kernel<<<static_cast<unsigned>((frames * input_size + kThreads - 1) / kThreads),
                                  kThreads, 0, bb5_cuda_stream()>>>(
                input_gradient, input_gradient_stride, frames, input_size);
            return launch_status();
        }
        Cublas* blas = cublas();
        if (!blas) return kCublasNotFound;
        int status = cublas_status(blas->sgemm(
            blas->handle, CUBLAS_OP_N, CUBLAS_OP_T,
            static_cast<int>(frames), static_cast<int>(input_size), static_cast<int>(output_size),
            &one, gradient, static_cast<int>(gradient_stride), weights,
            static_cast<int>(input_size), &zero, input_gradient,
            static_cast<int>(input_gradient_stride)));
        if (status) return status;
        status = cublas_status(blas->sgemm(
            blas->handle, CUBLAS_OP_T, CUBLAS_OP_N,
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

// Adds a directory searched first for libcublas.so.13 (before the first GEMM).
extern "C" int bb5_cublas_add_search_dir(const char* dir)
{
    if (!dir) return 0;
    std::lock_guard<std::mutex> lock(cublas_mutex());
    cublas_dirs().emplace_back(dir);
    return 0;
}

// 1 when cuBLAS can be opened (opens it).
extern "C" int bb5_cublas_available()
{
    return cublas() ? 1 : 0;
}
