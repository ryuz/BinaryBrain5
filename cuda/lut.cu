// Kernels of the BinaryBrain4 compatible layers (src/layers).
//
// Frame buffers are F32 `[node][stride]` (binary values are 0.0 / 1.0).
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
// DifferentiableLut (binary mode)
// ---------------------------------------------------------------------------

__global__ void lut_patterns_kernel(
    const float* x, u64 x_stride, const int* table, int n,
    uint8_t* patterns, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    int pattern = 0;
    for (int j = 0; j < n; ++j) {
        const float value = x[static_cast<u64>(table[node * n + j]) * x_stride + frame];
        pattern |= (value > 0.5f ? 1 : 0) << j;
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
    const uint8_t* patterns, const float* values, float* y, u64 y_stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    y[node * y_stride + frame] = values[node * 64 + patterns[node * frames + frame]];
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
// AverageLut
// ---------------------------------------------------------------------------

__global__ void average_lut_forward_kernel(
    const float* x, u64 x_stride, const int* table, int n, int binarize,
    float* y, u64 y_stride, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    float value;
    if (binarize) {
        int ones = 0;
        for (int i = 0; i < n; ++i) {
            ones += x[static_cast<u64>(table[node * n + i]) * x_stride + frame] > 0.5f ? 1 : 0;
        }
        value = 2 * ones > n ? 1.0f : 0.0f;
    } else {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += x[static_cast<u64>(table[node * n + i]) * x_stride + frame];
        }
        value = sum / static_cast<float>(n);
    }
    y[node * y_stride + frame] = value;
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

__global__ void max_pooling_forward_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, PoolShape s, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = blockIdx.y;
    if (frame >= frames) return;
    const u64 c = out_node / (s.oh * s.ow);
    const u64 oy = (out_node / s.ow) % s.oh;
    const u64 ox = out_node % s.ow;
    float best = -3.402823466e+38f;
    for (u64 iy = oy * s.fh; iy < min((oy + 1) * s.fh, s.h); ++iy) {
        for (u64 ix = ox * s.fw; ix < min((ox + 1) * s.fw, s.w); ++ix) {
            best = fmaxf(best, x[((c * s.h + iy) * s.w + ix) * x_stride + frame]);
        }
    }
    y[out_node * y_stride + frame] = best;
}

__global__ void max_pooling_backward_kernel(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride,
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
            const float v = x[node * x_stride + frame];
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
};

// col frame = input_frame * (oh * ow) + oy * ow + ox, col node = (c * fh + fy) * fw + fx
__global__ void im2col_forward_kernel(
    const float* x, u64 x_stride, float* col, u64 col_stride, ConvShape s, u64 col_frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 col_node = blockIdx.y;
    if (frame >= col_frames) return;
    const u64 pixels = s.oh * s.ow;
    const u64 input_frame = frame / pixels;
    const u64 pixel = frame % pixels;
    const u64 c = col_node / (s.fh * s.fw);
    const u64 fy = (col_node / s.fw) % s.fh;
    const u64 fx = col_node % s.fw;
    const u64 iy = (pixel / s.ow) * s.sy + fy;
    const u64 ix = (pixel % s.ow) * s.sx + fx;
    col[col_node * col_stride + frame] = x[((c * s.h + iy) * s.w + ix) * x_stride + input_frame];
}

// Gathers the gradient of every window position covering an input pixel.
__global__ void im2col_backward_kernel(
    const float* dcol, u64 dcol_stride, float* dx, u64 dx_stride, ConvShape s, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    const u64 c = node / (s.h * s.w);
    const u64 iy = (node / s.w) % s.h;
    const u64 ix = node % s.w;
    const u64 pixels = s.oh * s.ow;
    float sum = 0.0f;
    for (u64 fy = 0; fy < s.fh; ++fy) {
        if (iy < fy || (iy - fy) % s.sy != 0) continue;
        const u64 oy = (iy - fy) / s.sy;
        if (oy >= s.oh) continue;
        for (u64 fx = 0; fx < s.fw; ++fx) {
            if (ix < fx || (ix - fx) % s.sx != 0) continue;
            const u64 ox = (ix - fx) / s.sx;
            if (ox >= s.ow) continue;
            const u64 col_node = (c * s.fh + fy) * s.fw + fx;
            sum += dcol[col_node * dcol_stride + frame * pixels + oy * s.ow + ox];
        }
    }
    dx[node * dx_stride + frame] = sum;
}

// dst[(c * pixels + p)][f] = src[c][f * pixels + p]
__global__ void col2im_forward_kernel(
    const float* src, u64 src_stride, float* dst, u64 dst_stride, u64 pixels, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 dst_node = blockIdx.y;
    if (frame >= frames) return;
    const u64 c = dst_node / pixels;
    const u64 p = dst_node % pixels;
    dst[dst_node * dst_stride + frame] = src[c * src_stride + frame * pixels + p];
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
// RealToBinary / BinaryToReal
// ---------------------------------------------------------------------------

__global__ void real_to_binary_forward_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 frames, u64 m,
    float lo, float scale)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    const float step = 1.0f / static_cast<float>(m);
    const float recip = static_cast<float>(m);
    const float value = (x[node * x_stride + frame] - lo) * scale;
    for (u64 i = 0; i < m; ++i) {
        float v = (value - static_cast<float>(i) * step) * recip;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        y[node * y_stride + frame * m + i] = v > 0.5f ? 1.0f : 0.0f;
    }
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
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 frames, u64 m)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = blockIdx.y;
    if (frame >= frames) return;
    int ones = 0;
    for (u64 i = 0; i < m; ++i) ones += x[node * x_stride + frame * m + i] > 0.0f ? 1 : 0;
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

int bb5_lut_patterns(const float* x, u64 x_stride, const int* table, int n,
                     uint8_t* patterns, u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    lut_patterns_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, table, n, patterns, frames);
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

int bb5_lut_lookup(const uint8_t* patterns, const float* values, float* y, u64 y_stride,
                   u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    lut_lookup_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        patterns, values, y, y_stride, frames);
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

int bb5_average_lut_forward(const float* x, u64 x_stride, const int* table, int n,
                            int binarize, float* y, u64 y_stride, u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    average_lut_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, table, n, binarize, y, y_stride, frames);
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

int bb5_lut_max_pooling_forward(const float* x, u64 x_stride, float* y, u64 y_stride,
                                u64 channels, u64 h, u64 w, u64 fh, u64 fw, u64 frames)
{
    const PoolShape s{channels, h, w, fh, fw, (h + fh - 1) / fh, (w + fw - 1) / fw};
    if (frames == 0) return 0;
    max_pooling_forward_kernel<<<grid_2d(frames, channels * s.oh * s.ow), kThreads, 0,
                                 bb5_cuda_stream()>>>(x, x_stride, y, y_stride, s, frames);
    return launch_status();
}

int bb5_lut_max_pooling_backward(const float* x, u64 x_stride, const float* dy, u64 dy_stride,
                                 float* dx, u64 dx_stride, u64 channels, u64 h, u64 w, u64 fh,
                                 u64 fw, int binary, u64 frames)
{
    const PoolShape s{channels, h, w, fh, fw, (h + fh - 1) / fh, (w + fw - 1) / fw};
    if (frames == 0) return 0;
    max_pooling_backward_kernel<<<grid_2d(frames, channels * s.oh * s.ow), kThreads, 0,
                                  bb5_cuda_stream()>>>(
        x, x_stride, dy, dy_stride, dx, dx_stride, s, binary, frames);
    return launch_status();
}

int bb5_lut_im2col_forward(const float* x, u64 x_stride, float* col, u64 col_stride,
                           u64 channels, u64 h, u64 w, u64 fh, u64 fw, u64 oh, u64 ow, u64 sy,
                           u64 sx, u64 frames)
{
    const ConvShape s{channels, h, w, fh, fw, oh, ow, sy, sx};
    const u64 col_frames = frames * oh * ow;
    if (col_frames == 0) return 0;
    im2col_forward_kernel<<<grid_2d(col_frames, channels * fh * fw), kThreads, 0,
                            bb5_cuda_stream()>>>(x, x_stride, col, col_stride, s, col_frames);
    return launch_status();
}

int bb5_lut_im2col_backward(const float* dcol, u64 dcol_stride, float* dx, u64 dx_stride,
                            u64 channels, u64 h, u64 w, u64 fh, u64 fw, u64 oh, u64 ow, u64 sy,
                            u64 sx, u64 frames)
{
    const ConvShape s{channels, h, w, fh, fw, oh, ow, sy, sx};
    if (frames == 0) return 0;
    im2col_backward_kernel<<<grid_2d(frames, channels * h * w), kThreads, 0,
                             bb5_cuda_stream()>>>(dcol, dcol_stride, dx, dx_stride, s, frames);
    return launch_status();
}

int bb5_lut_col2im_forward(const float* src, u64 src_stride, float* dst, u64 dst_stride,
                           u64 channels, u64 pixels, u64 frames)
{
    if (frames == 0) return 0;
    col2im_forward_kernel<<<grid_2d(frames, channels * pixels), kThreads, 0,
                            bb5_cuda_stream()>>>(src, src_stride, dst, dst_stride, pixels, frames);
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

int bb5_lut_real_to_binary_forward(const float* x, u64 x_stride, float* y, u64 y_stride,
                                   u64 nodes, u64 frames, u64 m, float lo, float scale)
{
    if (nodes == 0 || frames == 0) return 0;
    real_to_binary_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, frames, m, lo, scale);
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

int bb5_lut_binary_to_real_forward(const float* x, u64 x_stride, float* y, u64 y_stride,
                                   u64 nodes, u64 frames, u64 m)
{
    if (nodes == 0 || frames == 0) return 0;
    binary_to_real_forward_kernel<<<grid_2d(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, frames, m);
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

int bb5_layers_adam_update(float* params, float* grads, float* m, float* v, u64 n, float lr_t,
                           float beta1, float beta2)
{
    if (n == 0) return 0;
    adam_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0,
                  bb5_cuda_stream()>>>(params, grads, m, v, n, lr_t, beta1, beta2);
    return launch_status();
}

}  // extern "C"
