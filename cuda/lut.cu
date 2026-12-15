// Kernels of the BinaryBrain4 compatible layers (src/layers).
//
// Frame buffers are `[node][stride]`. F32 buffers hold binary values as
// 0.0 / 1.0; BIT buffers pack 32 frames into each 32-bit word (frame f is bit
// f % 32 of word f / 32), and their stride is counted in words. Binary inputs
// and outputs take a `*_bit` flag that selects the type.
// All kernels run on bb5_cuda_stream() and return cudaGetLastError().
#include "common.cuh"

#include <cstdint>

typedef unsigned long long u64;

namespace {

constexpr int kThreads = 256;

inline dim3 grid_2d(u64 frames, u64 nodes)
{
    return dim3(static_cast<unsigned>((frames + kThreads - 1) / kThreads),
                static_cast<unsigned>(nodes));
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
    const u64 node = blockIdx.y;
    const float value = frame < frames ? value_get(x, x_stride, x_bit, node, frame) : 0.0f;
    // F32 -> BIT: `value > 0` is 1 (FrameBuffer::from_values / set).
    if (y_bit) {
        bin_put(y, y_stride, 1, node, frame, frames, value > 0.0f);
    } else {
        value_put(y, y_stride, 0, node, frame, frames, value);
    }
}

// ---------------------------------------------------------------------------
// DifferentiableLut (binary mode)
// ---------------------------------------------------------------------------

__global__ void lut_patterns_kernel(
    const void* x, u64 x_stride, int x_bit, const int* table, int n,
    uint8_t* patterns, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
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
    const u64 node = blockIdx.y;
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
    const u64 node = blockIdx.y;
    const float value = frame < frames ? values[node * 64 + patterns[node * frames + frame]] : 0.0f;
    value_put(y, y_stride, y_bit, node, frame, frames, value);
}

__global__ void lut_grad_sums_kernel(
    const uint8_t* patterns, const uint8_t* mask, const float* dy, u64 dy_stride,
    u64 frames, float* sums)
{
    __shared__ float local[64];
    const u64 node = blockIdx.y;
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

__global__ void lut_backward_input_kernel(
    const uint8_t* patterns, const float* dy, u64 dy_stride, const int* table, int n,
    const float* scale, const float* offset, const uint8_t* mask, const float* coefficients,
    float* dx, u64 dx_stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    const u64 index = node * 64 + patterns[node * frames + frame];
    float g = offset[index];
    if (mask[index]) g += scale[node] * dy[node * dy_stride + frame];
    if (g == 0.0f) return;
    for (int i = 0; i < n; ++i) {
        const u64 input = static_cast<u64>(table[node * n + i]);
        atomicAdd(&dx[input * dx_stride + frame], g * coefficients[index * n + i]);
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
};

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
        sw[p] = v;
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
            r = 1.0f / sqrtf(running_var[node]);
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
        if (p < size) work[p] = w[node * size + p];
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
// AverageLut
// ---------------------------------------------------------------------------

__global__ void average_lut_forward_kernel(
    const void* x, u64 x_stride, int x_bit, const int* table, int n, int binarize,
    void* y, u64 y_stride, int y_bit, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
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
                sum += value_get(x, x_stride, x_bit, static_cast<u64>(table[node * n + i]), frame);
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
    const u64 node = blockIdx.y;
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
    const u64 node = blockIdx.y;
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
    const u64 out_node = blockIdx.y;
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
    const u64 out_node = blockIdx.y;
    if (frame >= frames) return;
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    const float g = dy[out_node * dy_stride + frame];
    // FP32: the first maximum (raster order) takes the gradient.
    // BIT: the first 1 takes it; an all-zero window drops it.
    u64 arg_node = ~0ull;
    float best = -3.402823466e+38f;
    for (u64 iy = oy * s.fh; iy < min((oy + 1) * s.fh, s.h); ++iy) {
        for (u64 ix = ox * s.fw; ix < min((ox + 1) * s.fw, s.w); ++ix) {
            const u64 node = (c * s.h + iy) * s.w + ix;
            const float v = value_get(x, x_stride, x_bit, node, frame);
            if (binary ? (arg_node == ~0ull && v > 0.5f) : (v > best)) {
                best = v;
                arg_node = node;
            }
        }
    }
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

__global__ void adam_kernel(float* p, float* g, float* m, float* v, u64 n, float lr_t,
                            float beta1, float beta2)
{
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float grad = g[i];
    const float mi = m[i] + (1.0f - beta1) * (grad - m[i]);
    const float vi = v[i] + (1.0f - beta2) * (grad * grad - v[i]);
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr_t * mi / (sqrtf(vi) + 1.0e-7f);
    g[i] = 0.0f;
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
    const u64 col_node = blockIdx.y;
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
    const u64 node = blockIdx.y;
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
    const u64 dst_node = blockIdx.y;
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
    const u64 c = blockIdx.y;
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
    const u64 out_node = blockIdx.y;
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
    const u64 node = blockIdx.y;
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
__global__ void real_to_binary_forward_kernel(
    const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit, u64 out_frames, u64 m,
    float lo, float scale)
{
    const u64 out_frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    bool bit = false;
    if (out_frame < out_frames) {
        const u64 frame = out_frame / m;
        const u64 i = out_frame % m;
        const float step = 1.0f / static_cast<float>(m);
        const float recip = static_cast<float>(m);
        const float value = (x[node * x_stride + frame] - lo) * scale;
        float v = (value - static_cast<float>(i) * step) * recip;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        bit = v > 0.5f;
    }
    bin_put(y, y_stride, y_bit, node, out_frame, out_frames, bit);
}

__global__ void real_to_binary_backward_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 frames, u64 m)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    float sum = 0.0f;
    for (u64 i = 0; i < m; ++i) sum += dy[node * dy_stride + frame * m + i];
    dx[node * dx_stride + frame] = sum;
}

__global__ void binary_to_real_forward_kernel(
    const void* x, u64 x_stride, int x_bit, float* y, u64 y_stride, u64 frames, u64 m)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    int ones = 0;
    for (u64 i = 0; i < m; ++i) {
        ones += (x_bit ? bin_get(x, x_stride, 1, node, frame * m + i)
                       : static_cast<const float*>(x)[node * x_stride + frame * m + i] > 0.0f)
                    ? 1 : 0;
    }
    y[node * y_stride + frame] = static_cast<float>(ones) * (1.0f / static_cast<float>(m));
}

__global__ void binary_to_real_backward_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, u64 frames, u64 m)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    const float g = dy[node * dy_stride + frame] * (1.0f / static_cast<float>(m));
    for (u64 i = 0; i < m; ++i) dx[node * dx_stride + frame * m + i] = g;
}

__global__ void zero_rows_kernel(float* values, u64 stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    values[static_cast<u64>(blockIdx.y) * stride + frame] = 0.0f;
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
    lut_pattern_counts_kernel<<<dim3(reduction_blocks(frames), static_cast<unsigned>(nodes)),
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
    lut_grad_sums_kernel<<<dim3(reduction_blocks(frames), static_cast<unsigned>(nodes)),
                           kThreads, 0, bb5_cuda_stream()>>>(
        patterns, mask, dy, dy_stride, frames, sums);
    return launch_status();
}

int bb5_lut_backward_input(const uint8_t* patterns, const float* dy, u64 dy_stride,
                           const int* table, int n, const float* scale, const float* offset,
                           const uint8_t* mask, const float* coefficients, float* dx,
                           u64 dx_stride, u64 input_nodes, u64 nodes, u64 frames)
{
    if (frames == 0) return 0;
    zero_rows_kernel<<<grid_2d(frames, input_nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dx, dx_stride, frames);
    if (nodes == 0) return launch_status();
    lut_backward_input_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        patterns, dy, dy_stride, table, n, scale, offset, mask, coefficients, dx, dx_stride,
        frames);
    return launch_status();
}

int bb5_average_lut_forward(const void* x, u64 x_stride, int x_bit, const int* table, int n,
                            int binarize, void* y, u64 y_stride, int y_bit, u64 nodes,
                            u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    average_lut_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, table, n, binarize, y, y_stride, y_bit, frames);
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
                                   float scale)
{
    if (nodes == 0 || frames == 0) return 0;
    real_to_binary_forward_kernel<<<grid_2d(frames * m, nodes), kThreads, 0,
                                    bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, y_bit, frames * m, m, lo, scale);
    return launch_status();
}

int bb5_lut_real_to_binary_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                                    u64 nodes, u64 frames, u64 m)
{
    if (nodes == 0 || frames == 0) return 0;
    real_to_binary_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, frames, m);
    return launch_status();
}

int bb5_lut_binary_to_real_forward(const void* x, u64 x_stride, int x_bit, float* y,
                                   u64 y_stride, u64 nodes, u64 frames, u64 m)
{
    if (nodes == 0 || frames == 0) return 0;
    binary_to_real_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, x_bit, y, y_stride, frames, m);
    return launch_status();
}

int bb5_lut_binary_to_real_backward(const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
                                    u64 nodes, u64 frames, u64 m)
{
    if (nodes == 0 || frames == 0) return 0;
    binary_to_real_backward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, frames, m);
    return launch_status();
}

int bb5_lut_node_forward(float* w, const unsigned int* counts, float* table, float* mean,
                         float* rstd, float* running_mean, float* running_var, float* bits,
                         uint8_t* mask, u64 nodes, int n, int batch_norm, int train, int clamp,
                         float lo, float hi, float momentum, float gamma, float beta, u64 frames)
{
    if (nodes == 0) return 0;
    const LutNodeParams prm{n, batch_norm, train, clamp, lo, hi, momentum, gamma, beta, frames};
    lut_node_forward_kernel<<<static_cast<unsigned>(nodes), 64, 0, bb5_cuda_stream()>>>(
        w, counts, table, mean, rstd, running_mean, running_var, bits, mask, prm);
    return launch_status();
}

int bb5_lut_node_backward(const float* w, const float* table, const float* mean,
                          const float* rstd, const unsigned int* counts, const float* sums,
                          float* dw, float* scale, float* offset, float* coefficients, u64 nodes,
                          int n, int batch_norm, float lo, float hi, float gamma, u64 frames)
{
    if (nodes == 0) return 0;
    const LutNodeParams prm{n, batch_norm, 1, 0, lo, hi, 0.0f, gamma, 0.0f, frames};
    lut_node_backward_kernel<<<static_cast<unsigned>(nodes), 64, 0, bb5_cuda_stream()>>>(
        w, table, mean, rstd, counts, sums, dw, scale, offset, coefficients, prm);
    return launch_status();
}

int bb5_layers_adam_update(float* params, float* grads, float* m, float* v, u64 n, float lr_t,
                           float beta1, float beta2)
{
    if (n == 0) return 0;
    adam_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0,
                  bb5_cuda_stream()>>>(params, grads, m, v, n, lr_t, beta1, beta2);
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

}  // extern "C"
