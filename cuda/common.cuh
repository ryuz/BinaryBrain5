// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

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

// Launch grid of the frame x node kernels: x = frame blocks, y * z = nodes.
// CUDA limits gridDim.y and gridDim.z to 65535, so a larger node count is
// split exactly into y * z (a block's node is bb5_grid_node()). A count with
// a prime factor above 65535 cannot be split: its launch then fails.
static inline dim3 bb5_node_grid(unsigned long long blocks, unsigned long long nodes)
{
    unsigned long long y = nodes, z = 1;
    if (nodes > 65535ull) {
        for (z = (nodes + 65534ull) / 65535ull; z <= 65535ull; ++z) {
            if (nodes % z == 0 && nodes / z <= 65535ull) break;
        }
        if (z > 65535ull) {
            y = nodes;
            z = 1;
        } else {
            y = nodes / z;
        }
    }
    return dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(y),
                static_cast<unsigned>(z));
}

static __device__ __forceinline__ unsigned long long bb5_grid_node()
{
    return static_cast<unsigned long long>(blockIdx.z) * gridDim.y + blockIdx.y;
}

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

