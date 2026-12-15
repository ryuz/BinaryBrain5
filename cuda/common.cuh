// Declarations shared by all BinaryBrain5 CUDA translation units.
//
// Every kernel is launched on bb5_cuda_stream(). It is created with
// cudaStreamNonBlocking, so host-to-device copies and memsets must also be
// issued on it (see runtime.cu); the legacy default stream does not
// synchronize with it.
#pragma once

#include <cuda_runtime.h>

// Compute stream shared by all kernels (defined once in runtime.cu).
cudaStream_t bb5_cuda_stream();

// Stream used for host-to-device prefetch copies (defined in runtime.cu).
cudaStream_t bb5_cuda_copy_stream();

// Zero a [nodes][stride] strided buffer. Defined static so that every
// translation unit has its own copy and no relocatable device code is needed.
static __global__ void bb5_zero_f32_kernel(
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

