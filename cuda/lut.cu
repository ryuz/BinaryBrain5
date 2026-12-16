// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Kernels of the BinaryBrain4 compatible layers (src/layers).
//
// Frame buffers are `[node][stride]`. F32 buffers hold binary values as
// 0.0 / 1.0; BIT buffers pack 32 frames into each 32-bit word (frame f is bit
// f % 32 of word f / 32), and their stride is counted in words. Binary inputs
// and outputs take a `*_bit` flag that selects the type.
// All kernels run on bb5_cuda_stream() and return cudaGetLastError().
#include "common.cuh"

#include <algorithm>
#include <cstdint>

typedef unsigned long long u64;

namespace {

constexpr int kThreads = 256;

inline dim3 grid_2d(u64 frames, u64 nodes)
{
    return bb5_node_grid((frames + kThreads - 1) / kThreads, nodes);
}

inline int launch_status()
{
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Binary frame access (F32 0/1 or BIT)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool bin_get(const void* p, u64 stride, int bit, u64 node, u64 frame)
{
    if (bit) {
        return (static_cast<const unsigned*>(p)[node * stride + (frame >> 5)] >> (frame & 31)) & 1u;
    }
    return static_cast<const float*>(p)[node * stride + frame] > 0.5f;
}

__device__ __forceinline__ float value_get(const void* p, u64 stride, int bit, u64 node,
                                           u64 frame)
{
    if (bit) return bin_get(p, stride, bit, node, frame) ? 1.0f : 0.0f;
    return static_cast<const float*>(p)[node * stride + frame];
}

// Writes binary value `v` of `frame`. Every lane of the warp must call it (the
// BIT path packs the warp's 32 frames with a ballot), with consecutive frames
// starting at a multiple of 32. Frames past `frames` are written as 0 bits.
__device__ __forceinline__ void bin_put(void* p, u64 stride, int bit, u64 node, u64 frame,
                                        u64 frames, bool v)
{
    if (bit) {
        const unsigned word = __ballot_sync(0xffffffffu, frame < frames && v);
        if ((threadIdx.x & 31) == 0 && frame < frames) {
            static_cast<unsigned*>(p)[node * stride + (frame >> 5)] = word;
        }
    } else if (frame < frames) {
        static_cast<float*>(p)[node * stride + frame] = v ? 1.0f : 0.0f;
    }
}

// Writes `value` (F32) or `value > 0.5` (BIT); same warp rule as bin_put.
__device__ __forceinline__ void value_put(void* p, u64 stride, int bit, u64 node, u64 frame,
                                          u64 frames, float value)
{
    if (bit) {
        bin_put(p, stride, bit, node, frame, frames, value > 0.5f);
    } else if (frame < frames) {
        static_cast<float*>(p)[node * stride + frame] = value;
    }
}

__global__ void convert_kernel(const void* x, u64 x_stride, int x_bit, void* y, u64 y_stride,
                               int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    const float value = frame < frames ? value_get(x, x_stride, x_bit, node, frame) : 0.0f;
    // F32 -> BIT: `value > 0` is 1 (FrameBuffer::from_values / set).
    if (y_bit) {
        bin_put(y, y_stride, 1, node, frame, frames, value > 0.0f);
    } else {
        value_put(y, y_stride, 0, node, frame, frames, value);
    }
}

// BIT -> F32 with the levels `lo` (0) and `hi` (1).
__global__ void bit_levels_kernel(const void* x, u64 x_stride, float* y, u64 y_stride, u64 frames,
                                  float lo, float hi)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    y[node * y_stride + frame] = value_get(x, x_stride, 1, node, frame) > 0.0f ? hi : lo;
}

// ---------------------------------------------------------------------------
// DifferentiableLut (binary mode)
// ---------------------------------------------------------------------------

__global__ void lut_patterns_kernel(
    const void* x, u64 x_stride, int x_bit, const int* table, int n,
    uint8_t* patterns, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    int pattern = 0;
    for (int j = 0; j < n; ++j) {
        const bool value = bin_get(x, x_stride, x_bit, static_cast<u64>(table[node * n + j]), frame);
        pattern |= (value ? 1 : 0) << j;
    }
    patterns[node * frames + frame] = static_cast<uint8_t>(pattern);
}

__global__ void lut_pattern_counts_kernel(
    const uint8_t* patterns, u64 frames, unsigned int* counts)
{
    __shared__ unsigned int local[64];
    const u64 node = bb5_grid_node();
    if (threadIdx.x < 64) local[threadIdx.x] = 0;
    __syncthreads();
    for (u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x; frame < frames;
         frame += static_cast<u64>(gridDim.x) * blockDim.x) {
        atomicAdd(&local[patterns[node * frames + frame]], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 64 && local[threadIdx.x] != 0) {
        atomicAdd(&counts[node * 64 + threadIdx.x], local[threadIdx.x]);
    }
}

__global__ void lut_lookup_kernel(
    const uint8_t* patterns, const float* values, void* y, u64 y_stride, int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    const float value = frame < frames ? values[node * 64 + patterns[node * frames + frame]] : 0.0f;
    value_put(y, y_stride, y_bit, node, frame, frames, value);
}

__global__ void lut_grad_sums_kernel(
    const uint8_t* patterns, const uint8_t* mask, const float* dy, u64 dy_stride,
    u64 frames, float* sums)
{
    __shared__ float local[64];
    const u64 node = bb5_grid_node();
    if (threadIdx.x < 64) local[threadIdx.x] = 0.0f;
    __syncthreads();
    for (u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x; frame < frames;
         frame += static_cast<u64>(gridDim.x) * blockDim.x) {
        const int pattern = patterns[node * frames + frame];
        if (mask[node * 64 + pattern]) {
            atomicAdd(&local[pattern], dy[node * dy_stride + frame]);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64 && local[threadIdx.x] != 0.0f) {
        atomicAdd(&sums[node * 64 + threadIdx.x], local[threadIdx.x]);
    }
}

// Gather form: one thread per (input node, frame) sums the terms of the
// connections of the input (entries `node * 8 + i`) in ascending order, the
// host's accumulation order (no atomics; deterministic). blockIdx.x is the
// input so that the blocks of one frame chunk run together and the pattern /
// dy rows of the chunk are read from DRAM once (they are shared by the n
// inputs of every node).
__global__ void lut_backward_input_kernel(
    const uint8_t* patterns, const float* dy, u64 dy_stride, const int* reverse, u64 inputs,
    int n, const float* scale, const float* offset, const uint8_t* mask,
    const float* coefficients, float* dx, u64 dx_stride, u64 frames)
{
    const u64 input = blockIdx.x;
    const int begin = reverse[input];
    const int end = reverse[input + 1];
    const int* entries = reverse + inputs + 1;
    for (u64 frame = static_cast<u64>(blockIdx.y) * blockDim.x + threadIdx.x; frame < frames;
         frame += static_cast<u64>(gridDim.y) * blockDim.x) {
        // Branch free (the loads of several entries overlap). A zero `g`
        // adds +-0, which leaves the sum unchanged, as the host's skip.
        float sum = 0.0f;
#pragma unroll 4
        for (int e = begin; e < end; ++e) {
            const int k = __ldg(&entries[e]);
            const u64 node = static_cast<u64>(k >> 3);
            const int i = k & 7;
            const u64 index = node * 64 + __ldg(&patterns[node * frames + frame]);
            const float d = __ldg(&dy[node * dy_stride + frame]);
            float g = __ldg(&offset[index]);
            const float masked = __fadd_rn(g, __fmul_rn(__ldg(&scale[node]), d));
            g = __ldg(&mask[index]) ? masked : g;
            sum = __fadd_rn(sum, __fmul_rn(g, __ldg(&coefficients[index * n + i])));
        }
        dx[input * dx_stride + frame] = sum;
    }
}

// ---------------------------------------------------------------------------
// DifferentiableLut: per node work (one block of 64 threads per node).
// Compiled with --fmad=false: the float operation order is the host's
// (DifferentiableLut::pattern_outputs / output_bits / binary_backward_terms).
// ---------------------------------------------------------------------------

struct LutNodeParams {
    int n;
    int batch_norm;
    int train;
    int clamp;
    float lo, hi;
    float momentum, gamma, beta;
    u64 frames;
    int lut_binarize;
};

// BinaryBrain4 `lut_binarize`: the LUT table as 0 / 1.
__device__ inline float lut_weight(float w, int lut_binarize)
{
    return lut_binarize ? (w > 0.5f ? 1.0f : 0.0f) : w;
}

__device__ inline float lut_factor(int pattern, int k, int j, float lo, float hi)
{
    const float x = ((pattern >> j) & 1) ? hi : lo;
    return ((k >> j) & 1) ? x : 1.0f - x;
}

__global__ void lut_node_forward_kernel(
    float* w, const unsigned int* counts, float* table, float* mean, float* rstd,
    float* running_mean, float* running_var, float* bits, uint8_t* mask, LutNodeParams prm)
{
    __shared__ float sw[64];
    __shared__ float st[64];
    __shared__ float s_mean, s_rstd;
    const u64 node = blockIdx.x;
    const int p = threadIdx.x;
    const int size = 1 << prm.n;
    if (p < size) {
        float v = w[node * size + p];
        if (prm.clamp) {
            v = fminf(fmaxf(v, 0.0f), 1.0f);
            w[node * size + p] = v;
        }
        sw[p] = lut_weight(v, prm.lut_binarize);
    }
    __syncthreads();
    if (p < size) {
        float acc = 0.0f;
        for (int k = 0; k < size; ++k) {
            if (prm.n == 6) {
                const float x0 = lut_factor(p, k, 1, prm.lo, prm.hi) * lut_factor(p, k, 0, prm.lo, prm.hi);
                const float x1 = lut_factor(p, k, 3, prm.lo, prm.hi) * lut_factor(p, k, 2, prm.lo, prm.hi);
                const float x2 = lut_factor(p, k, 5, prm.lo, prm.hi) * lut_factor(p, k, 4, prm.lo, prm.hi);
                acc += (sw[k] * (x2 * x1)) * x0;
            } else {
                float term = sw[k];
                for (int j = 0; j < prm.n; ++j) term *= lut_factor(p, k, j, prm.lo, prm.hi);
                acc += term;
            }
        }
        st[p] = acc;
        table[node * 64 + p] = acc;
    }
    __syncthreads();
    if (p == 0 && prm.batch_norm) {
        float m, r;
        if (prm.train) {
            double s1 = 0.0, s2 = 0.0;
            for (int q = 0; q < size; ++q) {
                const double count = static_cast<double>(counts[node * 64 + q]);
                const double y = static_cast<double>(st[q]);
                s1 += count * y;
                s2 += count * y * y;
            }
            const float reciprocal = 1.0f / static_cast<float>(prm.frames);
            m = static_cast<float>(s1) * reciprocal;
            const float var = fmaxf(static_cast<float>(s2) * reciprocal - m * m, 1.0e-5f);
            r = 1.0f / sqrtf(var);
            mean[node] = m;
            rstd[node] = r;
            running_mean[node] = running_mean[node] * prm.momentum + m * (1.0f - prm.momentum);
            running_var[node] = running_var[node] * prm.momentum + var * (1.0f - prm.momentum);
        } else {
            m = running_mean[node];
            r = 1.0f / sqrtf(running_var[node] + 1.0e-7f);
        }
        s_mean = m;
        s_rstd = r;
    }
    __syncthreads();
    if (p < 64) {
        float bit = 0.0f;
        uint8_t keep = 1;
        if (p < size) {
            if (prm.batch_norm) {
                float y = (st[p] - s_mean) * s_rstd;
                y = y * prm.gamma + prm.beta;
                bit = y > 0.5f ? 1.0f : 0.0f;
                // Hard-tanh mask with the batch statistics (backward).
                const float t = (st[p] - s_mean) * s_rstd * prm.gamma + prm.beta;
                keep = (t > 0.0f && t < 1.0f) ? 1 : 0;
            } else {
                bit = st[p] > 0.5f ? 1.0f : 0.0f;
            }
        }
        bits[node * 64 + p] = bit;
        mask[node * 64 + p] = keep;
    }
}

__global__ void lut_node_backward_kernel(
    const float* w, const float* table, const float* mean, const float* rstd,
    const unsigned int* counts, const float* sums, float* dw, float* scale, float* offset,
    float* coefficients, LutNodeParams prm)
{
    __shared__ double g[64];
    __shared__ float work[64];
    __shared__ float s_dmean, s_dvar, s_scale;
    const u64 node = blockIdx.x;
    const int p = threadIdx.x;
    const int n = prm.n;
    const int size = 1 << n;
    const float reciprocal = 1.0f / static_cast<float>(prm.frames);
    if (p == 0) {
        if (prm.batch_norm) {
            const float m = mean[node], r = rstd[node];
            double dstd = 0.0, dmeanx = 0.0;
            for (int q = 0; q < size; ++q) {
                const double s = static_cast<double>(sums[node * 64 + q]);
                const double xc = static_cast<double>(table[node * 64 + q] - m);
                dstd -= static_cast<double>(prm.gamma) * s * xc * static_cast<double>(r * r);
                dmeanx -= static_cast<double>(prm.gamma) * s * static_cast<double>(r);
            }
            const float dvar = static_cast<float>(dstd * static_cast<double>(r));
            s_dvar = dvar;
            s_dmean = (static_cast<float>(dmeanx) - m * dvar) * reciprocal;
            s_scale = prm.gamma * r;
        } else {
            s_dvar = 0.0f;
            s_dmean = 0.0f;
            s_scale = 1.0f;
        }
        scale[node] = s_scale;
    }
    __syncthreads();
    if (p < size) {
        const u64 index = node * 64 + p;
        const float off = prm.batch_norm
            ? s_dmean + table[index] * s_dvar * reciprocal
            : 0.0f;
        offset[index] = off;
        g[p] = static_cast<double>(s_scale) * static_cast<double>(sums[index])
             + static_cast<double>(counts[index]) * static_cast<double>(off);
    } else if (p < 64) {
        offset[node * 64 + p] = 0.0f;
    }
    __syncthreads();
    // dW: transposed multilinear transform (same pair updates as the host).
    const double lo = prm.lo, hi = prm.hi;
    for (int j = 0; j < n; ++j) {
        const int half = 1 << j;
        double a = 0.0, b = 0.0;
        int t = -1;
        if (p < size / 2) {
            t = (p / half) * 2 * half + (p % half);
            a = g[t];
            b = g[t + half];
        }
        __syncthreads();
        if (t >= 0) {
            g[t] = (1.0 - lo) * a + (1.0 - hi) * b;
            g[t + half] = lo * a + hi * b;
        }
        __syncthreads();
    }
    if (p < size) dw[node * size + p] += static_cast<float>(g[p]);
    // dLUT/dx_i at every pattern: derivative transform of W.
    const float flo = prm.lo, fhi = prm.hi;
    for (int i = 0; i < n; ++i) {
        if (p < size) work[p] = lut_weight(w[node * size + p], prm.lut_binarize);
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const int half = 1 << j;
            float a = 0.0f, b = 0.0f;
            int t = -1;
            if (p < size / 2) {
                t = (p / half) * 2 * half + (p % half);
                a = work[t];
                b = work[t + half];
            }
            __syncthreads();
            if (t >= 0) {
                if (j == i) {
                    const float d = b - a;
                    work[t] = d;
                    work[t + half] = d;
                } else {
                    work[t] = (1.0f - flo) * a + flo * b;
                    work[t + half] = (1.0f - fhi) * a + fhi * b;
                }
            }
            __syncthreads();
        }
        if (p < size) coefficients[(node * 64 + p) * n + i] = work[p];
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// DifferentiableLut, real (non-binary) mode: stochastic LUT
// y = sum_k W[k] prod_j (bit_j(k) ? x_j : 1 - x_j), x clamped to [0, 1].
// Products use __fmul_rn so that no FMA contraction changes the rounding
// (the order is the host's `stochastic_lut`).
// ---------------------------------------------------------------------------

__device__ inline float stochastic_lut_value(const float* xv, const float* w, int n,
                                             int lut_binarize)
{
    const int size = 1 << n;
    float acc = 0.0f;
    for (int k = 0; k < size; ++k) {
        float value = lut_weight(w[k], lut_binarize);
        for (int j = 0; j < n; ++j) {
            value = __fmul_rn(value, ((k >> j) & 1) ? xv[j] : 1.0f - xv[j]);
        }
        acc = __fadd_rn(acc, value);
    }
    return acc;
}

template <int N>
__global__ void stochastic_lut_forward_kernel(
    const float* x, u64 x_stride, const int* input_table, const float* w, float* y,
    u64 y_stride, int lut_binarize, u64 frames)
{
    constexpr int S = 1 << N;
    __shared__ float sw[S];
    const u64 node = bb5_grid_node();
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        sw[k] = lut_weight(w[node * S + k], lut_binarize);
    }
    __syncthreads();
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    float xv[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float v = x[static_cast<u64>(input_table[node * N + j]) * x_stride + frame];
        xv[j] = fminf(fmaxf(v, 0.0f), 1.0f);
    }
    // Same operation order as the host `stochastic_lut`.
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < S; ++k) {
        float value = sw[k];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            value = __fmul_rn(value, ((k >> j) & 1) ? xv[j] : 1.0f - xv[j]);
        }
        acc = __fadd_rn(acc, value);
    }
    y[node * y_stride + frame] = acc;
}

// Block sum of a double (blockDim.x == 256).
__device__ inline double block_sum(double v, double* shared)
{
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (threadIdx.x == 0) {
        for (int i = 0; i < (blockDim.x >> 5); ++i) total += shared[i];
        shared[0] = total;
    }
    __syncthreads();
    return shared[0];
}

// One block per node: batch statistics (train) and the output
// clamp((y - mean) * rstd * gamma + beta) (or clamp(y) without batch norm).
__global__ void stochastic_lut_output_kernel(
    const float* raw, u64 raw_stride, float* y, u64 y_stride, float* mean, float* rstd,
    float* running_mean, float* running_var, int batch_norm, int train, float momentum,
    float gamma, float beta, u64 frames)
{
    __shared__ double shared[32];
    const u64 node = blockIdx.x;
    const float* r = &raw[node * raw_stride];
    float m = 0.0f, s = 1.0f;
    if (batch_norm) {
        if (train) {
            double s1 = 0.0, s2 = 0.0;
            for (u64 f = threadIdx.x; f < frames; f += blockDim.x) {
                const double v = r[f];
                s1 += v;
                s2 += v * v;
            }
            s1 = block_sum(s1, shared);
            s2 = block_sum(s2, shared);
            const float reciprocal = 1.0f / static_cast<float>(frames);
            m = static_cast<float>(s1) * reciprocal;
            const float var = fmaxf(static_cast<float>(s2) * reciprocal - m * m, 1.0e-5f);
            s = 1.0f / sqrtf(var);
            if (threadIdx.x == 0) {
                mean[node] = m;
                rstd[node] = s;
                running_mean[node] = running_mean[node] * momentum + m * (1.0f - momentum);
                running_var[node] = running_var[node] * momentum + var * (1.0f - momentum);
            }
        } else {
            m = running_mean[node];
            s = 1.0f / sqrtf(running_var[node] + 1.0e-7f);
        }
    }
    for (u64 f = threadIdx.x; f < frames; f += blockDim.x) {
        float v = r[f];
        if (batch_norm) {
            v = __fmul_rn(v - m, s);
            v = __fadd_rn(__fmul_rn(v, gamma), beta);
        }
        y[node * y_stride + f] = fminf(fmaxf(v, 0.0f), 1.0f);
    }
}

// One block per node: the batch norm backward with the hard-tanh mask,
// dyl = mask * dy * gamma * rstd + dmean + y * dvar / frames.
__global__ void stochastic_lut_bn_backward_kernel(
    const float* raw, u64 raw_stride, const float* dy, u64 dy_stride, float* dyl,
    u64 dyl_stride, const float* mean, const float* rstd, float gamma, float beta, u64 frames)
{
    __shared__ double shared[32];
    const u64 node = blockIdx.x;
    const float m = mean[node], s = rstd[node];
    const float* r = &raw[node * raw_stride];
    const float* g = &dy[node * dy_stride];
    double dstd = 0.0, dmeanx = 0.0;
    for (u64 f = threadIdx.x; f < frames; f += blockDim.x) {
        const float t = (r[f] - m) * s * gamma + beta;
        const float masked = (t <= 0.0f || t >= 1.0f) ? 0.0f : g[f];
        const float dxn = gamma * masked;
        dstd -= static_cast<double>(dxn * (r[f] - m) * s * s);
        dmeanx -= static_cast<double>(dxn * s);
    }
    dstd = block_sum(dstd, shared);
    dmeanx = block_sum(dmeanx, shared);
    const float reciprocal = 1.0f / static_cast<float>(frames);
    const float dvar = static_cast<float>(dstd) * s;
    const float dmean = (static_cast<float>(dmeanx) - m * dvar) * reciprocal;
    for (u64 f = threadIdx.x; f < frames; f += blockDim.x) {
        const float t = (r[f] - m) * s * gamma + beta;
        const float masked = (t <= 0.0f || t >= 1.0f) ? 0.0f : g[f];
        dyl[node * dyl_stride + f] = masked * gamma * s + dmean + r[f] * dvar * reciprocal;
    }
}

// Blocks over (frame chunk, node), 128 threads over the frames: dW (per-thread
// sums in shared memory, then one atomicAdd per block) and dx (atomicAdd into
// the shared inputs).
// With f_j = x_j or 1 - x_j by bit j of the table index:
//   A_L: W folded (multilinear interpolation) over the inputs below L,
//   G_L: dy times the factors of the inputs from L up,
//   dx_L = sum_u G_{L+1}[u] (A_L[2u+1] - A_L[2u]),  dW = G_0.
template <int N>
__global__ void __launch_bounds__(128) stochastic_lut_backward_kernel(
    const float* x, u64 x_stride, const int* input_table, const float* w, const float* dy,
    u64 dy_stride, float* dw, float* dx, u64 dx_stride, int lut_binarize, u64 frames)
{
    constexpr int S = 1 << N;
    constexpr int T = 128;
    __shared__ float sw[S];
    __shared__ float sdw[S][T];
    const u64 node = bb5_grid_node();
    const int tid = threadIdx.x;
    for (int k = tid; k < S; k += T) sw[k] = lut_weight(w[node * S + k], lut_binarize);
#pragma unroll
    for (int k = 0; k < S; ++k) sdw[k][tid] = 0.0f;
    __syncthreads();
    u64 inputs[N];
#pragma unroll
    for (int j = 0; j < N; ++j) inputs[j] = static_cast<u64>(input_table[node * N + j]);
    const u64 step = static_cast<u64>(gridDim.x) * T;
    for (u64 f = static_cast<u64>(blockIdx.x) * T + tid; f < frames; f += step) {
        float xv[N];
#pragma unroll
        for (int j = 0; j < N; ++j) xv[j] = fminf(fmaxf(x[inputs[j] * x_stride + f], 0.0f), 1.0f);
        const float gy = dy[node * dy_stride + f];
        // A_1 .. A_{N-1}, packed: level L (size S >> L) starts at S - (S >> (L - 1)).
        float a[S];
#pragma unroll
        for (int t = 0; t < S / 2; ++t) a[t] = (1.0f - xv[0]) * sw[2 * t] + xv[0] * sw[2 * t + 1];
#pragma unroll
        for (int l = 1; l < N - 1; ++l) {
            const int src = S - (S >> (l - 1)), dst = S - (S >> l), size = S >> (l + 1);
#pragma unroll
            for (int t = 0; t < size; ++t) {
                a[dst + t] = (1.0f - xv[l]) * a[src + 2 * t] + xv[l] * a[src + 2 * t + 1];
            }
        }
        float g[S];
        g[0] = gy;
#pragma unroll
        for (int l = N - 1; l >= 0; --l) {
            const int size = S >> (l + 1);  // size of G_{l+1}
            float d = 0.0f;
            if (l == 0) {
#pragma unroll
                for (int u = 0; u < size; ++u) d += g[u] * (sw[2 * u + 1] - sw[2 * u]);
            } else {
                const int src = S - (S >> (l - 1));
#pragma unroll
                for (int u = 0; u < size; ++u) d += g[u] * (a[src + 2 * u + 1] - a[src + 2 * u]);
            }
            atomicAdd(&dx[inputs[l] * dx_stride + f], d);
#pragma unroll
            for (int u = size - 1; u >= 0; --u) {
                g[2 * u + 1] = g[u] * xv[l];
                g[2 * u] = g[u] * (1.0f - xv[l]);
            }
        }
#pragma unroll
        for (int k = 0; k < S; ++k) sdw[k][tid] += g[k];
    }
    __syncthreads();
    for (int k = tid; k < S; k += T) {
        float total = 0.0f;
        for (int i = 0; i < T; ++i) total += sdw[k][i];
        atomicAdd(&dw[node * S + k], total);
    }
}

__global__ void clamp_unit_kernel(float* values, u64 len)
{
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) values[i] = fminf(fmaxf(values[i], 0.0f), 1.0f);
}

// ---------------------------------------------------------------------------
// StochasticMaxPooling (BinaryBrain4): OR of probabilities over the window,
// y = 1 - prod(1 - x), with BinaryBrain4's double-precision intermediates.
// Backward: dx_i = dy * prod_{j != i} (1 - x_j) in row-major window order.
// ---------------------------------------------------------------------------

struct StochasticPoolShape {
    u64 c, h, w, fh, fw, oh, ow;
};

__global__ void stochastic_max_pooling_forward_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, StochasticPoolShape s, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    float out_sig = 1.0f;
    for (u64 fy = 0; fy < s.fh; ++fy) {
        const u64 iy = oy * s.fh + fy;
        if (iy >= s.h) continue;
        for (u64 fx = 0; fx < s.fw; ++fx) {
            const u64 ix = ox * s.fw + fx;
            if (ix >= s.w) continue;
            const double in_sig = x[((c * s.h + iy) * s.w + ix) * x_stride + frame];
            out_sig = static_cast<float>(static_cast<double>(out_sig) * (1.0 - in_sig));
        }
    }
    y[out_node * y_stride + frame] = static_cast<float>(1.0 - static_cast<double>(out_sig));
}

__global__ void stochastic_max_pooling_backward_kernel(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
    StochasticPoolShape s, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    const float out_grad = dy[out_node * dy_stride + frame];
    for (u64 fy = 0; fy < s.fh; ++fy) {
        const u64 iy = oy * s.fh + fy;
        if (iy >= s.h) continue;
        for (u64 fx = 0; fx < s.fw; ++fx) {
            const u64 ix = ox * s.fw + fx;
            if (ix >= s.w) continue;
            float g = out_grad;
            for (u64 gy = 0; gy < s.fh; ++gy) {
                const u64 jy = oy * s.fh + gy;
                if (jy >= s.h) continue;
                for (u64 gx = 0; gx < s.fw; ++gx) {
                    const u64 jx = ox * s.fw + gx;
                    if (jx >= s.w || (gy == fy && gx == fx)) continue;
                    const float in_sig = static_cast<float>(
                        1.0 - static_cast<double>(x[((c * s.h + jy) * s.w + jx) * x_stride + frame]));
                    g = __fmul_rn(g, in_sig);
                }
            }
            dx[((c * s.h + iy) * s.w + ix) * dx_stride + frame] = g;
        }
    }
}

// ---------------------------------------------------------------------------
// Reduce (BinaryBrain4): y[o] = sum_i x[o + i * outputs] / mux.
// ---------------------------------------------------------------------------

__global__ void reduce_forward_kernel(const float* x, u64 x_stride, float* y, u64 y_stride,
                                      u64 outputs, u64 mux, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    float sum = 0.0f;
    for (u64 i = 0; i < mux; ++i) sum = __fadd_rn(sum, x[(outputs * i + node) * x_stride + frame]);
    y[node * y_stride + frame] = sum / static_cast<float>(mux);
}

__global__ void reduce_backward_kernel(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                                       u64 outputs, u64 mux, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const float d = dy[node * dy_stride + frame] / static_cast<float>(mux);
    for (u64 i = 0; i < mux; ++i) dx[(outputs * i + node) * dx_stride + frame] = d;
}

// ---------------------------------------------------------------------------
// AverageLut
// ---------------------------------------------------------------------------

__global__ void average_lut_forward_kernel(
    const void* x, u64 x_stride, int x_bit, const int* table, int n, int binarize,
    int binarize_input, void* y, u64 y_stride, int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    float value = 0.0f;
    if (frame < frames) {
        if (binarize) {
            int ones = 0;
            for (int i = 0; i < n; ++i) {
                ones += bin_get(x, x_stride, x_bit, static_cast<u64>(table[node * n + i]), frame)
                            ? 1 : 0;
            }
            value = 2 * ones > n ? 1.0f : 0.0f;
        } else {
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                const float v =
                    value_get(x, x_stride, x_bit, static_cast<u64>(table[node * n + i]), frame);
                sum += binarize_input ? (v > 0.5f ? 1.0f : 0.0f) : v;
            }
            value = sum / static_cast<float>(n);
        }
    }
    value_put(y, y_stride, y_bit, node, frame, frames, value);
}

// ---------------------------------------------------------------------------
// BinaryLut
// ---------------------------------------------------------------------------

__global__ void binary_lut_forward_kernel(
    const void* x, u64 x_stride, int x_bit, const int* table, int n,
    const unsigned long long* lut, void* y, u64 y_stride, int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    int pattern = 0;
    if (frame < frames) {
        for (int i = 0; i < n; ++i) {
            if (bin_get(x, x_stride, x_bit, static_cast<u64>(table[node * n + i]), frame)) {
                pattern |= 1 << i;
            }
        }
    }
    bin_put(y, y_stride, y_bit, node, frame, frames, (lut[node] >> pattern) & 1ull);
}

__global__ void average_lut_backward_kernel(
    const float* dy, u64 dy_stride, const int* table, int n,
    float* dx, u64 dx_stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const float g = dy[node * dy_stride + frame] / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        atomicAdd(&dx[static_cast<u64>(table[node * n + i]) * dx_stride + frame], g);
    }
}

// ---------------------------------------------------------------------------
// MaxPooling (non-overlapping windows, ceil output size)
// ---------------------------------------------------------------------------

struct PoolShape {
    u64 channels, h, w, fh, fw, oh, ow;
};

// BIT input and output: the window OR (the maximum of 0/1 values).
__global__ void max_pooling_forward_kernel(
    const void* x, u64 x_stride, int x_bit, void* y, u64 y_stride, int y_bit, PoolShape s,
    u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    float best = -3.402823466e+38f;
    if (frame < frames) {
        for (u64 iy = oy * s.fh; iy < min((oy + 1) * s.fh, s.h); ++iy) {
            for (u64 ix = ox * s.fw; ix < min((ox + 1) * s.fw, s.w); ++ix) {
                best = fmaxf(best, value_get(x, x_stride, x_bit, (c * s.h + iy) * s.w + ix, frame));
            }
        }
    }
    value_put(y, y_stride, y_bit, out_node, frame, frames, best);
}

__global__ void max_pooling_backward_kernel(
    const void* x, u64 x_stride, int x_bit, const float* dy, u64 dy_stride,
    float* dx, u64 dx_stride, PoolShape s, int binary, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    const float g = dy[out_node * dy_stride + frame];
    // FP32: the first maximum (raster order) takes the gradient.
    // BIT: the first 1 takes it.
    // Both drop it when every input of the window is 0.
    u64 arg_node = ~0ull;
    float best = -3.402823466e+38f;
    bool all_zero = true;
    for (u64 iy = oy * s.fh; iy < min((oy + 1) * s.fh, s.h); ++iy) {
        for (u64 ix = ox * s.fw; ix < min((ox + 1) * s.fw, s.w); ++ix) {
            const u64 node = (c * s.h + iy) * s.w + ix;
            const float v = value_get(x, x_stride, x_bit, node, frame);
            if (v != 0.0f) all_zero = false;
            if (binary ? (arg_node == ~0ull && v > 0.5f) : (v > best)) {
                best = v;
                arg_node = node;
            }
        }
    }
    if (all_zero) arg_node = ~0ull;
    // Every input pixel belongs to exactly one window, so all of dx is written.
    for (u64 iy = oy * s.fh; iy < min((oy + 1) * s.fh, s.h); ++iy) {
        for (u64 ix = ox * s.fw; ix < min((ox + 1) * s.fw, s.w); ++ix) {
            const u64 node = (c * s.h + iy) * s.w + ix;
            dx[node * dx_stride + frame] = node == arg_node ? g : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Adam (BinaryBrain4 update rule); clears the gradient
// ---------------------------------------------------------------------------

// Optimizer update: kind 0 SGD, 1 AdaGrad (s0 = h), 2 Adam (s0 = m, s1 = v).
// `clear` zeroes the gradient afterwards (BinaryBrain4 Optimizer::Update).
__global__ void optimizer_kernel(int kind, float* p, float* g, float* s0, float* s1, u64 n,
                                 float lr, float beta1, float beta2, int clear)
{
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float grad = g[i];
    if (kind == 0) {
        p[i] -= lr * grad;
    } else if (kind == 1) {
        const float h = s0[i] + grad * grad;
        s0[i] = h;
        p[i] -= lr * grad / (sqrtf(h) + 1.0e-7f);
    } else {
        const float mi = s0[i] + (1.0f - beta1) * (grad - s0[i]);
        const float vi = s1[i] + (1.0f - beta2) * (grad * grad - s1[i]);
        s0[i] = mi;
        s1[i] = vi;
        p[i] -= lr * mi / (sqrtf(vi) + 1.0e-7f);
    }
    if (clear) g[i] = 0.0f;
}

// ---------------------------------------------------------------------------
// Convolution2d: im2col / col2im
// ---------------------------------------------------------------------------

struct ConvShape {
    u64 channels, h, w, fh, fw, oh, ow, sy, sx;
    long long off_y, off_x;  // "same" padding: (fh - 1) / 2, (fw - 1) / 2
    int border;              // 0 constant, 1 reflect, 2 reflect_101, 3 replicate, 4 wrap
    float border_value;
};

// BinaryBrain4 ConvolutionIm2Col border rule: maps an outside position into
// the image, or returns false for the constant border.
__device__ __forceinline__ bool conv_border(int mode, long long& x, long long& y, long long w,
                                            long long h)
{
    switch (mode) {
    case 1:
        if (x < 0) x = -x - 1;
        if (y < 0) y = -y - 1;
        if (x >= w) x = (w - 1) - (x - w);
        if (y >= h) y = (h - 1) - (y - h);
        return true;
    case 2:
        if (x < 0) x = -x;
        if (y < 0) y = -y;
        if (x >= w) x = (w - 2) - (x - w);
        if (y >= h) y = (h - 2) - (y - h);
        return true;
    case 3:
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        if (x >= w) x = w - 1;
        if (y >= h) y = h - 1;
        return true;
    case 4:
        if (x < 0) x += w;
        if (y < 0) y += h;
        if (x >= w) x -= w;
        if (y >= h) y -= h;
        return true;
    }
    return false;
}

// Input node of column `col_node` at output pixel `pixel`; false for the
// constant border.
__device__ __forceinline__ bool im2col_source(const ConvShape& s, u64 col_node, u64 pixel,
                                              u64& node)
{
    const u64 c = col_node / (s.fh * s.fw);
    const long long fy = static_cast<long long>((col_node / s.fw) % s.fh);
    const long long fx = static_cast<long long>(col_node % s.fw);
    long long iy = static_cast<long long>((pixel / s.ow) * s.sy) - s.off_y + fy;
    long long ix = static_cast<long long>((pixel % s.ow) * s.sx) - s.off_x + fx;
    const long long h = static_cast<long long>(s.h), w = static_cast<long long>(s.w);
    if (iy < 0 || iy >= h || ix < 0 || ix >= w) {
        if (!conv_border(s.border, ix, iy, w, h)) return false;
    }
    node = (c * s.h + static_cast<u64>(iy)) * s.w + static_cast<u64>(ix);
    return true;
}

// col frame = input_frame * (oh * ow) + oy * ow + ox, col node = (c * fh + fy) * fw + fx.
// `x` and `col` have the same type (`bit`).
__global__ void im2col_forward_kernel(
    const void* x, u64 x_stride, void* col, u64 col_stride, int bit, ConvShape s, u64 col_frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 col_node = bb5_grid_node();
    const u64 pixels = s.oh * s.ow;
    float value = 0.0f;
    if (frame < col_frames) {
        u64 node;
        value = im2col_source(s, col_node, frame % pixels, node)
                    ? value_get(x, x_stride, bit, node, frame / pixels)
                    : s.border_value;
    }
    value_put(col, col_stride, bit, col_node, frame, col_frames, value);
}

// Gathers the gradient of every window position reading an input pixel
// directly (border copies get no gradient, as BinaryBrain4).
__global__ void im2col_backward_kernel(
    const float* dcol, u64 dcol_stride, float* dx, u64 dx_stride, ConvShape s, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 c = node / (s.h * s.w);
    const long long iy = static_cast<long long>((node / s.w) % s.h);
    const long long ix = static_cast<long long>(node % s.w);
    const u64 pixels = s.oh * s.ow;
    float sum = 0.0f;
    for (u64 fy = 0; fy < s.fh; ++fy) {
        const long long ty = iy + s.off_y - static_cast<long long>(fy);
        if (ty < 0 || ty % static_cast<long long>(s.sy) != 0) continue;
        const u64 oy = static_cast<u64>(ty) / s.sy;
        if (oy >= s.oh) continue;
        for (u64 fx = 0; fx < s.fw; ++fx) {
            const long long tx = ix + s.off_x - static_cast<long long>(fx);
            if (tx < 0 || tx % static_cast<long long>(s.sx) != 0) continue;
            const u64 ox = static_cast<u64>(tx) / s.sx;
            if (ox >= s.ow) continue;
            const u64 col_node = (c * s.fh + fy) * s.fw + fx;
            sum += dcol[col_node * dcol_stride + frame * pixels + oy * s.ow + ox];
        }
    }
    dx[node * dx_stride + frame] = sum;
}

// dst[(c * pixels + p)][f] = src[c][f * pixels + p]
// `src` and `dst` have the same type (`bit`).
__global__ void col2im_forward_kernel(
    const void* src, u64 src_stride, void* dst, u64 dst_stride, int bit, u64 pixels, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 dst_node = bb5_grid_node();
    const u64 c = dst_node / pixels;
    const u64 p = dst_node % pixels;
    const float value = frame < frames ? value_get(src, src_stride, bit, c, frame * pixels + p) : 0.0f;
    value_put(dst, dst_stride, bit, dst_node, frame, frames, value);
}

// src[c][f * pixels + p] = dst[(c * pixels + p)][f]
__global__ void col2im_backward_kernel(
    const float* dy, u64 dy_stride, float* dcol, u64 dcol_stride, u64 pixels, u64 col_frames)
{
    const u64 col_frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 c = bb5_grid_node();
    if (col_frame >= col_frames) return;
    const u64 frame = col_frame / pixels;
    const u64 p = col_frame % pixels;
    dcol[c * dcol_stride + col_frame] = dy[(c * pixels + p) * dy_stride + frame];
}

// ---------------------------------------------------------------------------
// UpSampling (BinaryBrain4: each input pixel fills an fh x fw block, or only
// its center with fill = 0)
// ---------------------------------------------------------------------------

__global__ void upsampling_forward_kernel(
    const void* x, u64 x_stride, void* y, u64 y_stride, int bit, u64 h, u64 w, u64 fh, u64 fw,
    int fill, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    const u64 oh = h * fh, ow = w * fw;
    const u64 c = out_node / (oh * ow);
    const u64 oy = (out_node / ow) % oh;
    const u64 ox = out_node % ow;
    float value = 0.0f;
    if (frame < frames && (fill || (oy % fh == fh / 2 && ox % fw == fw / 2))) {
        value = value_get(x, x_stride, bit, (c * h + oy / fh) * w + ox / fw, frame);
    }
    value_put(y, y_stride, bit, out_node, frame, frames, value);
}

__global__ void upsampling_backward_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 h, u64 w, u64 fh, u64 fw,
    int fill, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 c = node / (h * w);
    const u64 iy = (node / w) % h;
    const u64 ix = node % w;
    const u64 ow = w * fw;
    float sum = 0.0f;
    for (u64 fy = 0; fy < fh; ++fy) {
        for (u64 fx = 0; fx < fw; ++fx) {
            if (!fill && !(fy == fh / 2 && fx == fw / 2)) continue;
            const u64 out_node = (c * h * fh + iy * fh + fy) * ow + ix * fw + fx;
            sum += dy[out_node * dy_stride + frame];
        }
    }
    dx[node * dx_stride + frame] = sum;
}

// ---------------------------------------------------------------------------
// RealToBinary / BinaryToReal
// ---------------------------------------------------------------------------

// One thread per output frame (input frame * m + i).
// Output node (out_depth * points + p), out_depth = depth * dm + d.
__global__ void real_to_binary_forward_kernel(
    const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit, u64 out_frames, u64 m,
    float lo, float scale, u64 dm, u64 points)
{
    const u64 out_frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    bool bit = false;
    if (out_frame < out_frames) {
        const u64 out_depth = out_node / points, p = out_node % points;
        const u64 node = (out_depth / dm) * points + p;
        const u64 d = out_depth % dm;
        const u64 frame = out_frame / m;
        const u64 i = out_frame % m;
        const float step = 1.0f / static_cast<float>(m);
        const float recip = static_cast<float>(m);
        float value = (x[node * x_stride + frame] - lo) * scale;
        value = __fmul_rn(__fsub_rn(value, __fmul_rn(static_cast<float>(d), 1.0f / static_cast<float>(dm))),
                          static_cast<float>(dm));
        float v = (value - static_cast<float>(i) * step) * recip;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        bit = v > 0.5f;
    }
    bin_put(y, y_stride, y_bit, out_node, out_frame, out_frames, bit);
}

__global__ void real_to_binary_backward_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 frames, u64 m, u64 dm,
    u64 points)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 depth = node / points, p = node % points;
    float sum = 0.0f;
    for (u64 d = 0; d < dm; ++d) {
        const u64 out_node = (depth * dm + d) * points + p;
        float part = 0.0f;
        for (u64 i = 0; i < m; ++i) part += dy[out_node * dy_stride + frame * m + i];
        sum += part;
    }
    dx[node * dx_stride + frame] = sum;
}

// Output node `o` averages input nodes `o + k * out_nodes` (k < depth) over
// `m` frames (BinaryBrain4 frame and depth integration).
__global__ void binary_to_real_forward_kernel(
    const void* x, u64 x_stride, int x_bit, float* y, u64 y_stride, u64 frames, u64 m,
    u64 out_nodes, u64 depth)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    int ones = 0;
    for (u64 k = 0; k < depth; ++k) {
        const u64 in_node = node + k * out_nodes;
        for (u64 i = 0; i < m; ++i) {
            ones += (x_bit ? bin_get(x, x_stride, 1, in_node, frame * m + i)
                           : static_cast<const float*>(x)[in_node * x_stride + frame * m + i] > 0.0f)
                        ? 1 : 0;
        }
    }
    y[node * y_stride + frame] = static_cast<float>(ones) / static_cast<float>(m * depth);
}

__global__ void binary_to_real_backward_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 frames, u64 m, u64 out_nodes,
    u64 depth)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const float g = dy[(node % out_nodes) * dy_stride + frame] / static_cast<float>(m * depth);
    for (u64 i = 0; i < m; ++i) dx[node * dx_stride + frame * m + i] = g;
}

__global__ void zero_rows_kernel(float* values, u64 stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    values[bb5_grid_node() * stride + frame] = 0.0f;
}

// Reduction kernels use a bounded number of blocks per node.
inline unsigned reduction_blocks(u64 frames)
{
    const u64 blocks = (frames + kThreads - 1) / kThreads;
    return static_cast<unsigned>(blocks < 64 ? blocks : 64);
}

}  // namespace

extern "C" {

int bb5_binary_convert(const void* x, u64 x_stride, int x_bit, void* y, u64 y_stride, int y_bit,
                       u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    convert_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, y, y_stride, y_bit, frames);
    return launch_status();
}

int bb5_bit_to_levels(const void* x, u64 x_stride, float* y, u64 y_stride, u64 nodes, u64 frames,
                      float lo, float hi)
{
    if (nodes == 0 || frames == 0) return 0;
    bit_levels_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, frames, lo, hi);
    return launch_status();
}

int bb5_lut_patterns(const void* x, u64 x_stride, int x_bit, const int* table, int n,
                     uint8_t* patterns, u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    lut_patterns_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, table, n, patterns, frames);
    return launch_status();
}

int bb5_lut_pattern_counts(const uint8_t* patterns, u64 nodes, u64 frames, unsigned int* counts)
{
    if (nodes == 0) return 0;
    cudaMemsetAsync(counts, 0, nodes * 64 * sizeof(unsigned int), bb5_cuda_stream());
    if (frames == 0) return launch_status();
    lut_pattern_counts_kernel<<<bb5_node_grid(reduction_blocks(frames), nodes),
                                kThreads, 0, bb5_cuda_stream()>>>(patterns, frames, counts);
    return launch_status();
}

int bb5_lut_lookup(const uint8_t* patterns, const float* values, void* y, u64 y_stride,
                   int y_bit, u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    lut_lookup_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        patterns, values, y, y_stride, y_bit, frames);
    return launch_status();
}

int bb5_lut_grad_sums(const uint8_t* patterns, const uint8_t* mask, const float* dy,
                      u64 dy_stride, u64 nodes, u64 frames, float* sums)
{
    if (nodes == 0) return 0;
    cudaMemsetAsync(sums, 0, nodes * 64 * sizeof(float), bb5_cuda_stream());
    if (frames == 0) return launch_status();
    lut_grad_sums_kernel<<<bb5_node_grid(reduction_blocks(frames), nodes),
                           kThreads, 0, bb5_cuda_stream()>>>(
        patterns, mask, dy, dy_stride, frames, sums);
    return launch_status();
}

int bb5_lut_backward_input(const uint8_t* patterns, const float* dy, u64 dy_stride,
                           const int* reverse, int n, const float* scale, const float* offset,
                           const uint8_t* mask, const float* coefficients, float* dx,
                           u64 dx_stride, u64 input_nodes, u64 nodes, u64 frames)
{
    (void)nodes;
    if (frames == 0 || input_nodes == 0) return 0;
    const u64 chunks = std::min<u64>((frames + kThreads - 1) / kThreads, 65535);
    lut_backward_input_kernel<<<dim3(static_cast<unsigned>(input_nodes),
                                     static_cast<unsigned>(chunks)),
                                kThreads, 0, bb5_cuda_stream()>>>(
        patterns, dy, dy_stride, reverse, input_nodes, n, scale, offset, mask, coefficients, dx,
        dx_stride, frames);
    return launch_status();
}

int bb5_average_lut_forward(const void* x, u64 x_stride, int x_bit, const int* table, int n,
                            int binarize, int binarize_input, void* y, u64 y_stride, int y_bit,
                            u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    average_lut_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, table, n, binarize, binarize_input, y, y_stride, y_bit, frames);
    return launch_status();
}

int bb5_binary_lut_forward(const void* x, u64 x_stride, int x_bit, const int* table, int n,
                           const unsigned long long* lut, void* y, u64 y_stride, int y_bit,
                           u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    binary_lut_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, table, n, lut, y, y_stride, y_bit, frames);
    return launch_status();
}

int bb5_average_lut_backward(const float* dy, u64 dy_stride, const int* table, int n,
                             float* dx, u64 dx_stride, u64 input_nodes, u64 nodes, u64 frames)
{
    if (frames == 0) return 0;
    zero_rows_kernel<<<grid_2d(frames, input_nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dx, dx_stride, frames);
    if (nodes == 0) return launch_status();
    average_lut_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, table, n, dx, dx_stride, frames);
    return launch_status();
}

int bb5_lut_max_pooling_forward(const void* x, u64 x_stride, int x_bit, void* y, u64 y_stride,
                                int y_bit, u64 channels, u64 h, u64 w, u64 fh, u64 fw,
                                u64 frames)
{
    const PoolShape s{channels, h, w, fh, fw, (h + fh - 1) / fh, (w + fw - 1) / fw};
    if (frames == 0) return 0;
    max_pooling_forward_kernel<<<grid_2d(frames, channels * s.oh * s.ow), kThreads, 0,
                                 bb5_cuda_stream()>>>(x, x_stride, x_bit, y, y_stride, y_bit, s,
                                                      frames);
    return launch_status();
}

int bb5_lut_max_pooling_backward(const void* x, u64 x_stride, int x_bit, const float* dy,
                                 u64 dy_stride,
                                 float* dx, u64 dx_stride, u64 channels, u64 h, u64 w, u64 fh,
                                 u64 fw, int binary, u64 frames)
{
    const PoolShape s{channels, h, w, fh, fw, (h + fh - 1) / fh, (w + fw - 1) / fw};
    if (frames == 0) return 0;
    max_pooling_backward_kernel<<<grid_2d(frames, channels * s.oh * s.ow), kThreads, 0,
                                  bb5_cuda_stream()>>>(
        x, x_stride, x_bit, dy, dy_stride, dx, dx_stride, s, binary, frames);
    return launch_status();
}

int bb5_lut_im2col_forward(const void* x, u64 x_stride, void* col, u64 col_stride, int bit,
                           u64 channels, u64 h, u64 w, u64 fh, u64 fw, u64 oh, u64 ow, u64 sy,
                           u64 sx, long long off_y, long long off_x, int border,
                           float border_value, u64 frames)
{
    const ConvShape s{channels, h, w, fh, fw, oh, ow, sy, sx, off_y, off_x, border, border_value};
    const u64 col_frames = frames * oh * ow;
    if (col_frames == 0) return 0;
    im2col_forward_kernel<<<grid_2d(col_frames, channels * fh * fw), kThreads, 0,
                            bb5_cuda_stream()>>>(x, x_stride, col, col_stride, bit, s,
                                                 col_frames);
    return launch_status();
}

int bb5_lut_im2col_backward(const float* dcol, u64 dcol_stride, float* dx, u64 dx_stride,
                            u64 channels, u64 h, u64 w, u64 fh, u64 fw, u64 oh, u64 ow, u64 sy,
                            u64 sx, long long off_y, long long off_x, int border,
                           float border_value, u64 frames)
{
    const ConvShape s{channels, h, w, fh, fw, oh, ow, sy, sx, off_y, off_x, border, border_value};
    if (frames == 0) return 0;
    im2col_backward_kernel<<<grid_2d(frames, channels * h * w), kThreads, 0,
                             bb5_cuda_stream()>>>(dcol, dcol_stride, dx, dx_stride, s, frames);
    return launch_status();
}

int bb5_lut_col2im_forward(const void* src, u64 src_stride, void* dst, u64 dst_stride, int bit,
                           u64 channels, u64 pixels, u64 frames)
{
    if (frames == 0) return 0;
    col2im_forward_kernel<<<grid_2d(frames, channels * pixels), kThreads, 0,
                            bb5_cuda_stream()>>>(src, src_stride, dst, dst_stride, bit, pixels,
                                                 frames);
    return launch_status();
}

int bb5_lut_col2im_backward(const float* dy, u64 dy_stride, float* dcol, u64 dcol_stride,
                            u64 channels, u64 pixels, u64 frames)
{
    const u64 col_frames = frames * pixels;
    if (col_frames == 0) return 0;
    col2im_backward_kernel<<<grid_2d(col_frames, channels), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dcol, dcol_stride, pixels, col_frames);
    return launch_status();
}

int bb5_lut_real_to_binary_forward(const float* x, u64 x_stride, void* y, u64 y_stride,
                                   int y_bit, u64 nodes, u64 frames, u64 m, float lo,
                                   float scale, u64 dm, u64 points)
{
    if (nodes == 0 || frames == 0) return 0;
    real_to_binary_forward_kernel<<<grid_2d(frames * m, nodes), kThreads, 0,
                                    bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, y_bit, frames * m, m, lo, scale, dm, points);
    return launch_status();
}

int bb5_lut_real_to_binary_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                                    u64 nodes, u64 frames, u64 m, u64 dm, u64 points)
{
    if (nodes == 0 || frames == 0) return 0;
    real_to_binary_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, frames, m, dm, points);
    return launch_status();
}

int bb5_lut_binary_to_real_forward(const void* x, u64 x_stride, int x_bit, float* y,
                                   u64 y_stride, u64 out_nodes, u64 frames, u64 m, u64 depth)
{
    if (out_nodes == 0 || frames == 0) return 0;
    binary_to_real_forward_kernel<<<grid_2d(frames, out_nodes), kThreads, 0,
                                    bb5_cuda_stream()>>>(
        x, x_stride, x_bit, y, y_stride, frames, m, out_nodes, depth);
    return launch_status();
}

int bb5_lut_binary_to_real_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                                    u64 in_nodes, u64 out_nodes, u64 frames, u64 m, u64 depth)
{
    if (in_nodes == 0 || frames == 0) return 0;
    binary_to_real_backward_kernel<<<grid_2d(frames, in_nodes), kThreads, 0,
                                     bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, frames, m, out_nodes, depth);
    return launch_status();
}

int bb5_lut_node_forward(float* w, const unsigned int* counts, float* table, float* mean,
                         float* rstd, float* running_mean, float* running_var, float* bits,
                         uint8_t* mask, u64 nodes, int n, int batch_norm, int train, int clamp,
                         float lo, float hi, float momentum, float gamma, float beta, u64 frames,
                         int lut_binarize)
{
    if (nodes == 0) return 0;
    const LutNodeParams prm{n,        batch_norm, train, clamp, lo,          hi,
                            momentum, gamma,      beta,  frames, lut_binarize};
    lut_node_forward_kernel<<<static_cast<unsigned>(nodes), 64, 0, bb5_cuda_stream()>>>(
        w, counts, table, mean, rstd, running_mean, running_var, bits, mask, prm);
    return launch_status();
}

int bb5_lut_node_backward(const float* w, const float* table, const float* mean,
                          const float* rstd, const unsigned int* counts, const float* sums,
                          float* dw, float* scale, float* offset, float* coefficients, u64 nodes,
                          int n, int batch_norm, float lo, float hi, float gamma, u64 frames,
                          int lut_binarize)
{
    if (nodes == 0) return 0;
    const LutNodeParams prm{n, batch_norm, 1, 0, lo, hi, 0.0f, gamma, 0.0f, frames, lut_binarize};
    lut_node_backward_kernel<<<static_cast<unsigned>(nodes), 64, 0, bb5_cuda_stream()>>>(
        w, table, mean, rstd, counts, sums, dw, scale, offset, coefficients, prm);
    return launch_status();
}

int bb5_layers_optimizer_update(int kind, float* params, float* grads, float* s0, float* s1,
                                u64 n, float lr, float beta1, float beta2, int clear)
{
    if (n == 0) return 0;
    optimizer_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0,
                       bb5_cuda_stream()>>>(kind, params, grads, s0, s1, n, lr, beta1, beta2,
                                            clear);
    return launch_status();
}

int bb5_upsampling_forward(const void* x, u64 x_stride, void* y, u64 y_stride, int bit,
                           u64 channels, u64 h, u64 w, u64 fh, u64 fw, int fill, u64 frames)
{
    if (frames == 0) return 0;
    upsampling_forward_kernel<<<grid_2d(frames, channels * h * fh * w * fw), kThreads, 0,
                                bb5_cuda_stream()>>>(x, x_stride, y, y_stride, bit, h, w, fh, fw,
                                                     fill, frames);
    return launch_status();
}

int bb5_upsampling_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                            u64 channels, u64 h, u64 w, u64 fh, u64 fw, int fill, u64 frames)
{
    if (frames == 0) return 0;
    upsampling_backward_kernel<<<grid_2d(frames, channels * h * w), kThreads, 0,
                                 bb5_cuda_stream()>>>(dy, dy_stride, dx, dx_stride, h, w, fh, fw,
                                                      fill, frames);
    return launch_status();
}

int bb5_stochastic_lut_forward(const float* x, u64 x_stride, const int* input_table,
                               const float* w, float* raw, u64 raw_stride, float* y,
                               u64 y_stride, float* mean, float* rstd, float* running_mean,
                               float* running_var, u64 nodes, int n, int lut_binarize,
                               int batch_norm, int train, float momentum, float gamma,
                               float beta, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    const dim3 grid = grid_2d(frames, nodes);
    switch (n) {
#define BB5_SLUT_FWD(NN)                                                                      \
    case NN:                                                                                  \
        stochastic_lut_forward_kernel<NN><<<grid, kThreads, 0, bb5_cuda_stream()>>>(          \
            x, x_stride, input_table, w, raw, raw_stride, lut_binarize, frames);              \
        break;
        BB5_SLUT_FWD(1) BB5_SLUT_FWD(2) BB5_SLUT_FWD(3) BB5_SLUT_FWD(4) BB5_SLUT_FWD(5)
        BB5_SLUT_FWD(6)
#undef BB5_SLUT_FWD
    default:
        return -1;
    }
    stochastic_lut_output_kernel<<<static_cast<unsigned>(nodes), 256, 0, bb5_cuda_stream()>>>(
        raw, raw_stride, y, y_stride, mean, rstd, running_mean, running_var, batch_norm, train,
        momentum, gamma, beta, frames);
    return launch_status();
}

int bb5_stochastic_lut_backward(const float* x, u64 x_stride, const int* input_table,
                                const float* w, const float* raw, u64 raw_stride,
                                const float* dy, u64 dy_stride, float* dyl, u64 dyl_stride,
                                const float* mean, const float* rstd, float* dw, float* dx,
                                u64 dx_stride, u64 input_nodes, u64 nodes, int n,
                                int lut_binarize, int batch_norm, float gamma, float beta,
                                u64 frames)
{
    if (frames == 0) return 0;
    zero_rows_kernel<<<grid_2d(frames, input_nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dx, dx_stride, frames);
    if (nodes == 0) return launch_status();
    if (batch_norm) {
        stochastic_lut_bn_backward_kernel<<<static_cast<unsigned>(nodes), 256, 0,
                                            bb5_cuda_stream()>>>(
            raw, raw_stride, dy, dy_stride, dyl, dyl_stride, mean, rstd, gamma, beta, frames);
        dy = dyl;
        dy_stride = dyl_stride;
    }
    // Enough blocks to fill the GPU also for layers with few nodes.
    const u64 chunks = std::min<u64>((frames + 127) / 128, std::max<u64>(1, 2048 / nodes));
    const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>(nodes));
    switch (n) {
#define BB5_SLUT_BWD(NN)                                                                      \
    case NN:                                                                                  \
        stochastic_lut_backward_kernel<NN><<<grid, 128, 0, bb5_cuda_stream()>>>(              \
            x, x_stride, input_table, w, dy, dy_stride, dw, dx, dx_stride, lut_binarize,      \
            frames);                                                                          \
        break;
        BB5_SLUT_BWD(1) BB5_SLUT_BWD(2) BB5_SLUT_BWD(3) BB5_SLUT_BWD(4) BB5_SLUT_BWD(5)
        BB5_SLUT_BWD(6)
#undef BB5_SLUT_BWD
    default:
        return -1;
    }
    return launch_status();
}

int bb5_clamp_unit(float* values, u64 len)
{
    if (len == 0) return 0;
    clamp_unit_kernel<<<static_cast<unsigned>((len + kThreads - 1) / kThreads), kThreads, 0,
                        bb5_cuda_stream()>>>(values, len);
    return launch_status();
}

int bb5_stochastic_max_pooling_forward(const float* x, u64 x_stride, float* y, u64 y_stride,
                                       u64 c, u64 h, u64 w, u64 fh, u64 fw, u64 oh, u64 ow,
                                       u64 frames)
{
    if (frames == 0) return 0;
    const StochasticPoolShape s{c, h, w, fh, fw, oh, ow};
    stochastic_max_pooling_forward_kernel<<<grid_2d(frames, c * oh * ow), kThreads, 0,
                                            bb5_cuda_stream()>>>(x, x_stride, y, y_stride, s,
                                                                 frames);
    return launch_status();
}

int bb5_stochastic_max_pooling_backward(const float* x, u64 x_stride, const float* dy,
                                        u64 dy_stride, float* dx, u64 dx_stride, u64 c, u64 h,
                                        u64 w, u64 fh, u64 fw, u64 oh, u64 ow, u64 frames)
{
    if (frames == 0) return 0;
    const StochasticPoolShape s{c, h, w, fh, fw, oh, ow};
    stochastic_max_pooling_backward_kernel<<<grid_2d(frames, c * oh * ow), kThreads, 0,
                                             bb5_cuda_stream()>>>(x, x_stride, dy, dy_stride, dx,
                                                                  dx_stride, s, frames);
    return launch_status();
}

int bb5_reduce_forward(const float* x, u64 x_stride, float* y, u64 y_stride, u64 outputs,
                       u64 mux, u64 frames)
{
    if (frames == 0 || outputs == 0) return 0;
    reduce_forward_kernel<<<grid_2d(frames, outputs), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, outputs, mux, frames);
    return launch_status();
}

int bb5_reduce_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 outputs,
                        u64 mux, u64 frames)
{
    if (frames == 0 || outputs == 0) return 0;
    reduce_backward_kernel<<<grid_2d(frames, outputs), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, outputs, mux, frames);
    return launch_status();
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Dropout, BitEncode and InsertBitError
// ---------------------------------------------------------------------------

namespace {

// Dropout: destination node = source node where mask[node] != 0, else 0
// (any type: `words` 32-bit words per node).
__global__ void mask_nodes_kernel(const unsigned* x, unsigned* y, const unsigned char* mask,
                                  u64 nodes, u64 words)
{
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nodes * words) return;
    y[i] = mask[i / words] ? x[i] : 0u;
}

// BitEncode: output node (bit * nodes + node) is bit `bit` of
// (int)(clamp(x, 0, 1) * scale), scale = 2^bit_size - 1.
__global__ void bit_encode_kernel(const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit,
                                  int bit_size, float scale, u64 nodes, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    int v = 0;
    if (frame < frames) {
        v = static_cast<int>(fminf(1.0f, fmaxf(0.0f, x[node * x_stride + frame])) * scale);
    }
    for (int bit = 0; bit < bit_size; ++bit) {
        bin_put(y, y_stride, y_bit, nodes * bit + node, frame, frames, (v >> bit) & 1);
    }
}

// BinaryBrain4 InsertBitError::GenRand (16-bit LCG of seed + node * frames + frame).
__device__ __forceinline__ int bit_error_rand(int seed, u64 node, u64 frame, u64 frames)
{
    const unsigned s = static_cast<unsigned>(seed) + static_cast<unsigned>(frames * node + frame);
    return static_cast<int>((1103515245u * s + 12345u) & 0xffffu);
}

__global__ void bit_error_forward_kernel(const void* x, u64 x_stride, void* y, u64 y_stride,
                                         int bit, int seed, int error_th, int mask_mode,
                                         u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    float v = frame < frames ? value_get(x, x_stride, bit, node, frame) : 0.0f;
    if (frame < frames && bit_error_rand(seed, node, frame, frames) < error_th) {
        v = mask_mode ? 0.0f : 1.0f - v;
    }
    value_put(y, y_stride, bit, node, frame, frames, v);
}

__global__ void bit_error_backward_kernel(const float* dy, u64 dy_stride, float* dx,
                                          u64 dx_stride, int seed, int error_th, int mask_mode,
                                          u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    float g = dy[node * dy_stride + frame];
    if (bit_error_rand(seed, node, frame, frames) < error_th) {
        g = mask_mode ? 0.0f : -g;
    }
    dx[node * dx_stride + frame] = g;
}

}  // namespace

extern "C" {

int bb5_mask_nodes(const void* x, void* y, const unsigned char* mask, u64 nodes, u64 words)
{
    const u64 n = nodes * words;
    if (n == 0) return 0;
    mask_nodes_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0,
                        bb5_cuda_stream()>>>(static_cast<const unsigned*>(x),
                                             static_cast<unsigned*>(y), mask, nodes, words);
    return launch_status();
}

int bb5_bit_encode(const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit, int bit_size,
                   float scale, u64 nodes, u64 frames)
{
    if (frames == 0 || nodes == 0) return 0;
    bit_encode_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, y_bit, bit_size, scale, nodes, frames);
    return launch_status();
}

int bb5_bit_error_forward(const void* x, u64 x_stride, void* y, u64 y_stride, int bit, int seed,
                          int error_th, int mask_mode, u64 nodes, u64 frames)
{
    if (frames == 0 || nodes == 0) return 0;
    bit_error_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, bit, seed, error_th, mask_mode, frames);
    return launch_status();
}

int bb5_bit_error_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride, int seed,
                           int error_th, int mask_mode, u64 nodes, u64 frames)
{
    if (frames == 0 || nodes == 0) return 0;
    bit_error_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, seed, error_th, mask_mode, frames);
    return launch_status();
}

}  // extern "C"

// ---------------------------------------------------------------------------
// MaxLut
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ float max_lut_input(const void* x, u64 x_stride, int x_bit, u64 node,
                                               u64 frame, int binarize_input)
{
    const float v = value_get(x, x_stride, x_bit, node, frame);
    return binarize_input ? (v > 0.5f ? 1.0f : 0.0f) : v;
}

// The maximum of the n inputs (binary inputs: their OR).
__global__ void max_lut_forward_kernel(const void* x, u64 x_stride, int x_bit, const int* table,
                                       int n, int binarize_input, int binarize_output, void* y,
                                       u64 y_stride, int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    float value = 0.0f;
    if (frame < frames) {
        value = -3.402823466e+38f;
        for (int i = 0; i < n; ++i) {
            value = fmaxf(value, max_lut_input(x, x_stride, x_bit,
                                               static_cast<u64>(table[node * n + i]), frame,
                                               binarize_input));
        }
        if (binarize_output) value = value > 0.5f ? 1.0f : 0.0f;
    }
    value_put(y, y_stride, y_bit, node, frame, frames, value);
}

// The gradient goes to the first input holding the maximum.
__global__ void max_lut_backward_kernel(const void* x, u64 x_stride, int x_bit,
                                        const float* dy, u64 dy_stride, const int* table, int n,
                                        int binarize_input, float* dx, u64 dx_stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    float best = -3.402823466e+38f;
    int index = 0;
    for (int i = 0; i < n; ++i) {
        const float v = max_lut_input(x, x_stride, x_bit, static_cast<u64>(table[node * n + i]),
                                      frame, binarize_input);
        if (v > best) {
            best = v;
            index = i;
        }
    }
    atomicAdd(&dx[static_cast<u64>(table[node * n + index]) * dx_stride + frame],
              dy[node * dy_stride + frame]);
}

}  // namespace

extern "C" {

int bb5_max_lut_forward(const void* x, u64 x_stride, int x_bit, const int* table, int n,
                        int binarize_input, int binarize_output, void* y, u64 y_stride, int y_bit,
                        u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    max_lut_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, table, n, binarize_input, binarize_output, y, y_stride, y_bit,
        frames);
    return launch_status();
}

int bb5_max_lut_backward(const void* x, u64 x_stride, int x_bit, const float* dy, u64 dy_stride,
                         const int* table, int n, int binarize_input, float* dx, u64 dx_stride,
                         u64 input_nodes, u64 nodes, u64 frames)
{
    if (frames == 0) return 0;
    zero_rows_kernel<<<grid_2d(frames, input_nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dx, dx_stride, frames);
    if (nodes == 0) return launch_status();
    max_lut_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, dy, dy_stride, table, n, binarize_input, dx, dx_stride, frames);
    return launch_status();
}

}  // extern "C"
