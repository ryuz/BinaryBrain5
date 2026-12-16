// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Kernels of the FP32 helper layers in crate::layers: Binarize, HardTanh and
// BatchNormalization (used by src/cuda/kernels/layers.rs).
//
// Frame buffers are node-major: element (frame, node) is at
// node * stride + frame. The operation order follows BinaryBrain4
// (include/bb/Binarize.h, HardTanh.h, BatchNormalization.h and the
// matching .cu files).

#include "common.cuh"

namespace {

using u64 = unsigned long long;

constexpr unsigned kThreads = 256;
constexpr unsigned kReduceThreads = 256;

dim3 frame_grid(u64 frames, u64 nodes)
{
    return bb5_node_grid((frames + kThreads - 1) / kThreads, nodes);
}

int launch_status()
{
    return static_cast<int>(cudaGetLastError());
}

// With `y_bit` the output is BIT (`hi` = 1, `lo` = 0): 32 frames per word,
// packed with a warp ballot (blockDim is a multiple of 32).
__global__ void binarize_forward_kernel(
    const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit, u64 frames,
    float th, float lo, float hi)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    const bool v = frame < frames && x[node * x_stride + frame] > th;
    if (y_bit) {
        const unsigned word = __ballot_sync(0xffffffffu, v);
        if ((threadIdx.x & 31) == 0 && frame < frames) {
            static_cast<unsigned*>(y)[node * y_stride + (frame >> 5)] = word;
        }
    } else if (frame < frames) {
        static_cast<float*>(y)[node * y_stride + frame] = v ? hi : lo;
    }
}

__global__ void hardtanh_forward_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 frames,
    float min_value, float max_value)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    float v = x[node * x_stride + frame];
    if (v <= min_value) v = min_value;
    if (v >= max_value) v = max_value;
    y[node * y_stride + frame] = v;
}

__global__ void hardtanh_backward_kernel(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
    u64 frames, float min_value, float max_value)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const float v = x[node * x_stride + frame];
    float g = dy[node * dy_stride + frame];
    if (v <= min_value || v >= max_value) g = 0.0f;
    dx[node * dx_stride + frame] = g;
}

// Tree sum over the block (blockDim.x is a power of two).
__device__ float block_sum(float v, float* buf)
{
    buf[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) buf[threadIdx.x] += buf[threadIdx.x + s];
        __syncthreads();
    }
    const float sum = buf[0];
    __syncthreads();
    return sum;
}

// One block per node (BinaryBrain4 kernal_fp32_BatchNormalization_ForwardTraining).
__global__ void bn_forward_training_kernel(
    const float* x_buf, u64 x_stride, float* y_buf, u64 y_stride,
    const float* gamma_buf, const float* beta_buf, float* mean_buf, float* rstd_buf,
    float* running_mean_buf, float* running_var_buf, float momentum, u64 frames,
    int update_running)
{
    __shared__ float buf[kReduceThreads];
    const u64 node = blockIdx.x;
    const float* x = &x_buf[node * x_stride];

    // Kahan summation of x and x^2 per thread.
    float s1 = 0, c1 = 0, s2 = 0, c2 = 0;
    for (u64 frame = threadIdx.x; frame < frames; frame += blockDim.x) {
        const float v = x[frame];
        const float y1 = v - c1;
        const float t1 = s1 + y1;
        c1 = (t1 - s1) - y1;
        s1 = t1;
        const float y2 = (v * v) - c2;
        const float t2 = s2 + y2;
        c2 = (t2 - s2) - y2;
        s2 = t2;
    }
    s1 = block_sum(s1, buf);
    s2 = block_sum(s2, buf);

    const float reciprocal = 1.0f / static_cast<float>(frames);
    const float reciprocal1 = frames > 1 ? 1.0f / static_cast<float>(frames - 1) : reciprocal;
    const float mean = s1 * reciprocal;
    const float tmpv = fmaxf(0.0f, s2 - (mean * mean) * static_cast<float>(frames));
    const float var = tmpv * reciprocal;
    const float var1 = tmpv * reciprocal1;
    const float rstd = 1.0f / sqrtf(var + 1.0e-7f);

    if (threadIdx.x == 0) {
        if (update_running) {
            running_mean_buf[node] = running_mean_buf[node] * momentum + mean * (1.0f - momentum);
            running_var_buf[node] = running_var_buf[node] * momentum + var1 * (1.0f - momentum);
        }
        mean_buf[node] = mean;
        rstd_buf[node] = rstd;
    }

    const float gamma = gamma_buf[node];
    const float beta = beta_buf[node];
    float* y = &y_buf[node * y_stride];
    for (u64 frame = threadIdx.x; frame < frames; frame += blockDim.x) {
        float v = x[frame];
        v = (v - mean) * rstd;
        v = v * gamma + beta;
        y[frame] = v;
    }
}

__global__ void bn_forward_inference_kernel(
    const float* x_buf, u64 x_stride, float* y_buf, u64 y_stride,
    const float* gamma_buf, const float* beta_buf, const float* running_mean_buf,
    const float* running_var_buf, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame >= frames) return;
    const float gamma = gamma_buf[node];
    const float beta = beta_buf[node];
    const float mean = running_mean_buf[node];
    const float rstd = 1.0f / sqrtf(running_var_buf[node] + 1.0e-7f);
    const float v = x_buf[node * x_stride + frame];
    y_buf[node * y_stride + frame] = ((v - mean) * rstd) * gamma + beta;
}

// One block per node (BinaryBrain4 kernal_fp32_BatchNormalization_Backward).
__global__ void bn_backward_kernel(
    const float* x_buf, u64 x_stride, const float* dy_buf, u64 dy_stride,
    float* dx_buf, u64 dx_stride, const float* gamma_buf, float* dgamma_buf,
    float* dbeta_buf, const float* mean_buf, const float* rstd_buf, u64 frames)
{
    __shared__ float buf[kReduceThreads];
    const u64 node = blockIdx.x;
    const float mean = mean_buf[node];
    const float rstd = rstd_buf[node];
    const float gamma = gamma_buf[node];
    const float rstd2 = rstd * rstd;
    const float* x = &x_buf[node * x_stride];
    const float* dy = &dy_buf[node * dy_stride];

    float dgamma = 0, dbeta = 0, dmeanx = 0, dstd = 0;
    for (u64 frame = threadIdx.x; frame < frames; frame += blockDim.x) {
        const float v = x[frame];
        const float g = dy[frame];
        const float xc = v - mean;
        const float xn = xc * rstd;
        dbeta += g;
        dgamma += xn * g;
        const float dxn = gamma * g;
        dstd += -(dxn * xc * rstd2);
        dmeanx += -(dxn * rstd);
    }
    dbeta = block_sum(dbeta, buf);
    dgamma = block_sum(dgamma, buf);
    dstd = block_sum(dstd, buf);
    dmeanx = block_sum(dmeanx, buf);
    if (threadIdx.x == 0) {
        dgamma_buf[node] += dgamma;
        dbeta_buf[node] += dbeta;
    }

    const float reciprocal = 1.0f / static_cast<float>(frames);
    const float dvar = dstd * rstd;
    const float dmean = (dmeanx - (mean * dvar)) * reciprocal;
    float* dx = &dx_buf[node * dx_stride];
    for (u64 frame = threadIdx.x; frame < frames; frame += blockDim.x) {
        const float dxn = dy[frame] * gamma;
        const float dxc = dxn * rstd;
        dx[frame] = dxc + dmean + (x[frame] * dvar * reciprocal);
    }
}


// ---- DepthwiseDenseAffineQuantize ----------------------------------------
// Signed quantization with BinaryBrain4's host arithmetic (bb/Utility.h):
// clamp, floor(v / scale + 0.5) * scale. bits == 0: no quantization.
__device__ __forceinline__ float quantize_signed(float v, int bits, float scale)
{
    if (bits <= 0) return v;
    const float lo = static_cast<float>(-(1 << (bits - 1))) * scale;
    const float hi = static_cast<float>((1 << (bits - 1)) - 1) * scale;
    v = fminf(fmaxf(v, lo), hi);
    const int i = static_cast<int>(floorf(__fadd_rn(__fdiv_rn(v, scale), 0.5f)));
    return __fmul_rn(static_cast<float>(i), scale);
}

__global__ void quantize_signed_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 frames, int bits, float scale)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 node = bb5_grid_node();
    if (frame < frames) y[node * y_stride + frame] = quantize_signed(x[node * x_stride + frame], bits, scale);
}

// y[d*op+o] = bQ + sum_i x[d*ip+i] * WQ[d][o][i] (host order: bias first).
__global__ void depthwise_dense_forward_kernel(
    const float* x, u64 x_stride, float* y, u64 y_stride, const float* w, const float* b,
    u64 op, u64 ip, int bits, float scale, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 out_node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 d = out_node / op;
    float acc = quantize_signed(b[out_node], bits, scale);
    for (u64 i = 0; i < ip; ++i) {
        const float wq = quantize_signed(w[out_node * ip + i], bits, scale);
        acc = __fadd_rn(acc, __fmul_rn(x[(d * ip + i) * x_stride + frame], wq));
    }
    y[out_node * y_stride + frame] = acc;
}

// dx[d*ip+i] = sum_o dy[d*op+o] * WQ[d][o][i].
__global__ void depthwise_dense_backward_dx_kernel(
    const float* dy, u64 dy_stride, float* dx, u64 dx_stride, const float* w, u64 op, u64 ip,
    int bits, float scale, u64 frames)
{
    const u64 frame = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 in_node = bb5_grid_node();
    if (frame >= frames) return;
    const u64 d = in_node / ip, i = in_node % ip;
    float acc = 0.0f;
    for (u64 o = 0; o < op; ++o) {
        const u64 out_node = d * op + o;
        const float wq = quantize_signed(w[out_node * ip + i], bits, scale);
        acc = __fadd_rn(acc, __fmul_rn(dy[out_node * dy_stride + frame], wq));
    }
    dx[in_node * dx_stride + frame] = acc;
}

// Block k < op*depth*ip: dW[k] += sum_f dy[out] * x[in]; the next op*depth
// blocks: db[out] += sum_f dy[out].
__global__ void depthwise_dense_backward_dw_kernel(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dw, float* db,
    u64 op, u64 ip, u64 weights, u64 frames)
{
    __shared__ float buf[kReduceThreads];
    const u64 k = blockIdx.x;
    const bool is_bias = k >= weights;
    const u64 out_node = is_bias ? k - weights : k / ip;
    const u64 in_node = is_bias ? 0 : (out_node / op) * ip + k % ip;
    float acc = 0.0f;
    for (u64 f = threadIdx.x; f < frames; f += blockDim.x) {
        const float g = dy[out_node * dy_stride + f];
        acc += is_bias ? g : g * x[in_node * x_stride + f];
    }
    buf[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) buf[threadIdx.x] += buf[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (is_bias) db[out_node] += buf[0];
        else dw[k] += buf[0];
    }
}

}  // namespace

extern "C" int bb5_binarize_forward(
    const float* x, u64 x_stride, void* y, u64 y_stride, int y_bit, u64 nodes, u64 frames,
    float th, float lo, float hi)
{
    if (nodes == 0 || frames == 0) return 0;
    binarize_forward_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, y_bit, frames, th, lo, hi);
    return launch_status();
}

extern "C" int bb5_hardtanh_forward(
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 nodes, u64 frames,
    float min_value, float max_value)
{
    if (nodes == 0 || frames == 0) return 0;
    hardtanh_forward_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, frames, min_value, max_value);
    return launch_status();
}

extern "C" int bb5_hardtanh_backward(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
    u64 nodes, u64 frames, float min_value, float max_value)
{
    if (nodes == 0 || frames == 0) return 0;
    hardtanh_backward_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, dy, dy_stride, dx, dx_stride, frames, min_value, max_value);
    return launch_status();
}

extern "C" int bb5_bn_forward_training(
    const float* x, u64 x_stride, float* y, u64 y_stride, const float* gamma,
    const float* beta, float* mean, float* rstd, float* running_mean, float* running_var,
    float momentum, u64 nodes, u64 frames, int update_running)
{
    if (nodes == 0 || frames == 0) return 0;
    bn_forward_training_kernel<<<static_cast<unsigned>(nodes), kReduceThreads, 0,
                                 bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, gamma, beta, mean, rstd, running_mean, running_var, momentum,
        frames, update_running);
    return launch_status();
}

extern "C" int bb5_bn_forward_inference(
    const float* x, u64 x_stride, float* y, u64 y_stride, const float* gamma,
    const float* beta, const float* running_mean, const float* running_var, u64 nodes,
    u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    bn_forward_inference_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, gamma, beta, running_mean, running_var, frames);
    return launch_status();
}

extern "C" int bb5_bn_backward(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
    const float* gamma, float* dgamma, float* dbeta, const float* mean, const float* rstd,
    u64 nodes, u64 frames)
{
    if (nodes == 0 || frames == 0) return 0;
    bn_backward_kernel<<<static_cast<unsigned>(nodes), kReduceThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, dy, dy_stride, dx, dx_stride, gamma, dgamma, dbeta, mean, rstd, frames);
    return launch_status();
}

extern "C" int bb5_quantize_signed(
    const float* x, u64 x_stride, float* y, u64 y_stride, u64 nodes, u64 frames, int bits,
    float scale)
{
    if (nodes == 0 || frames == 0) return 0;
    quantize_signed_kernel<<<frame_grid(frames, nodes), kThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, frames, bits, scale);
    return launch_status();
}

extern "C" int bb5_depthwise_dense_forward(
    const float* x, u64 x_stride, float* y, u64 y_stride, const float* w, const float* b,
    u64 depth, u64 op, u64 ip, int bits, float scale, u64 frames)
{
    if (depth * op == 0 || frames == 0) return 0;
    depthwise_dense_forward_kernel<<<frame_grid(frames, depth * op), kThreads, 0,
                                     bb5_cuda_stream()>>>(
        x, x_stride, y, y_stride, w, b, op, ip, bits, scale, frames);
    return launch_status();
}

extern "C" int bb5_depthwise_dense_backward(
    const float* x, u64 x_stride, const float* dy, u64 dy_stride, float* dx, u64 dx_stride,
    const float* w, float* dw, float* db, u64 depth, u64 op, u64 ip, int bits, float scale,
    u64 frames)
{
    if (depth * ip == 0 || frames == 0) return 0;
    depthwise_dense_backward_dx_kernel<<<frame_grid(frames, depth * ip), kThreads, 0,
                                         bb5_cuda_stream()>>>(
        dy, dy_stride, dx, dx_stride, w, op, ip, bits, scale, frames);
    const u64 weights = depth * op * ip;
    depthwise_dense_backward_dw_kernel<<<static_cast<unsigned>(weights + depth * op),
                                         kReduceThreads, 0, bb5_cuda_stream()>>>(
        x, x_stride, dy, dy_stride, dw, db, op, ip, weights, frames);
    return launch_status();
}
