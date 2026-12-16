// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Loss function kernels (used by src/cuda/kernels/losses.rs).

#include "common.cuh"

// BinaryBrain4 LossSoftmaxCrossEntropy. The node shape is [channels, ...]:
// the softmax runs over the channels of each pixel (one pixel when the shape
// has one axis). Per (pixel, frame): t_max = sum_ch t,
// loss = -sum_{t > 0} log(softmax + 1e-7) * t_max, dy = (t_max * softmax - t)
// * gradient_scale. `gradient` null: only the statistics ([loss; t_max] rows
// `pixel` and `pixels + pixel`).
extern "C" __global__ void bb5_softmax_cross_entropy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long channels, unsigned long long pixels,
    double gradient_scale)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long pixel = bb5_grid_node();
    if (frame >= frames) return;

    double maximum = -1.0e300;
    double target_sum = 0.0;
    for (unsigned long long ch = 0; ch < channels; ++ch) {
        const unsigned long long node = ch * pixels + pixel;
        maximum = fmax(maximum, static_cast<double>(logits[node * logits_stride + frame]));
        target_sum += static_cast<double>(target[node * target_stride + frame]);
    }
    double sum = 0.0;
    for (unsigned long long ch = 0; ch < channels; ++ch) {
        const unsigned long long node = ch * pixels + pixel;
        sum += exp(static_cast<double>(logits[node * logits_stride + frame]) - maximum);
    }
    sum = fmax(sum, 1.0e-20);

    double loss = 0.0;
    for (unsigned long long ch = 0; ch < channels; ++ch) {
        const unsigned long long node = ch * pixels + pixel;
        const double probability =
            exp(static_cast<double>(logits[node * logits_stride + frame]) - maximum) / sum;
        const double label = static_cast<double>(target[node * target_stride + frame]);
        if (label > 0.0) loss -= log(probability + 1.0e-7) * target_sum;
        if (gradient) {
            gradient[node * gradient_stride + frame] = static_cast<float>(
                (target_sum * probability - label) * gradient_scale);
        }
    }
    if (statistics) {
        statistics[pixel * statistics_stride + frame] = static_cast<float>(loss);
        statistics[(pixels + pixel) * statistics_stride + frame] = static_cast<float>(target_sum);
    }
}

extern "C" int bb5_softmax_cross_entropy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* gradient, unsigned long long gradient_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long channels, unsigned long long pixels,
    double gradient_scale)
{
    if (frames == 0 || pixels == 0) return 0;
    const unsigned int block_size = 128;
    const dim3 grid = bb5_node_grid((frames + block_size - 1) / block_size, pixels);
    bb5_softmax_cross_entropy_kernel<<<grid, block_size, 0, bb5_cuda_stream()>>>(
        logits, logits_stride, target, target_stride, gradient, gradient_stride,
        statistics, statistics_stride, frames, channels, pixels, gradient_scale);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}

// BinaryBrain4 LossMeanSquaredError: dy = (y - t) * grad_scale (grad_scale =
// 2 / (nodes * mini_batch) or 2 with reduction "sum"); the loss of each frame
// is sum((y - t)^2 [float]) * loss_scale accumulated in double. NaN errors
// are skipped as in the host version.
__global__ void bb5_mse_kernel(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float grad_scale, double loss_scale)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    double loss = 0.0;
    for (unsigned long long node = 0; node < nodes; ++node) {
        const float d = y[node * y_stride + frame] - t[node * t_stride + frame];
        dy[node * dy_stride + frame] = d * grad_scale;
        const float error = d * d;
        if (!isnan(error)) loss += static_cast<double>(error) * loss_scale;
    }
    frame_loss[frame] = loss;
}

extern "C" int bb5_mean_squared_error_f32(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float grad_scale, double loss_scale)
{
    if (frames == 0) return 0;
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_mse_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        y, y_stride, t, t_stride, dy, dy_stride, frame_loss, frames, nodes, grad_scale,
        loss_scale);
    return static_cast<int>(cudaGetLastError());
}

// BinaryBrain4 LossSigmoidCrossEntropy: s = sigmoid(y); t > 0 adds
// -log(max(1e-7, s)) and dy = (s - 1) / batch, otherwise -log(max(1e-7, 1 - s))
// and dy = s / batch.
__global__ void bb5_sigmoid_ce_kernel(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float batch)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    double loss = 0.0;
    for (unsigned long long node = 0; node < nodes; ++node) {
        const float s = 1.0f / (1.0f + expf(-y[node * y_stride + frame]));
        float d;
        if (t[node * t_stride + frame] > 0.0f) {
            loss -= static_cast<double>(logf(fmaxf(1.0e-7f, s)));
            d = s - 1.0f;
        } else {
            loss -= static_cast<double>(logf(fmaxf(1.0e-7f, 1.0f - s)));
            d = s;
        }
        dy[node * dy_stride + frame] = d / batch;
    }
    frame_loss[frame] = loss;
}

extern "C" int bb5_sigmoid_cross_entropy_f32(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float batch)
{
    if (frames == 0) return 0;
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_sigmoid_ce_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        y, y_stride, t, t_stride, dy, dy_stride, frame_loss, frames, nodes, batch);
    return static_cast<int>(cudaGetLastError());
}

// BinaryBrain4 LossCrossEntropy (binary = 0): t > 0 adds -t log(y) and
// dy = (-1 / y) t / batch, otherwise dy = 0. BinaryBrain4 adds -log(y)
// without the factor t (a mismatch with its gradient for soft targets).
// LossBinaryCrossEntropy (binary = 1): t > 0 adds -log(y) and
// dy = (-1 / y) / batch, otherwise -log(1 - y) and dy = (1 / (1 - y)) / batch.
__global__ void bb5_cross_entropy_kernel(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float batch, int binary)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;
    double loss = 0.0;
    for (unsigned long long node = 0; node < nodes; ++node) {
        float yv = y[node * y_stride + frame];
        const float tv = t[node * t_stride + frame];
        float d = 0.0f;
        if (tv > 0.0f) {
            if (binary) {
                loss -= static_cast<double>(logf(yv));
                d = -1.0f / yv;
            } else {
                loss -= static_cast<double>(tv) * static_cast<double>(logf(yv));
                d = -1.0f / yv;
                d *= tv;
            }
        } else if (binary) {
            yv = 1.0f - yv;
            loss -= static_cast<double>(logf(yv));
            d = 1.0f / yv;
        }
        dy[node * dy_stride + frame] = d / batch;
    }
    frame_loss[frame] = loss;
}

extern "C" int bb5_cross_entropy_f32(
    const float* y, unsigned long long y_stride, const float* t, unsigned long long t_stride,
    float* dy, unsigned long long dy_stride, double* frame_loss,
    unsigned long long frames, unsigned long long nodes, float batch, int binary)
{
    if (frames == 0) return 0;
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_cross_entropy_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        y, y_stride, t, t_stride, dy, dy_stride, frame_loss, frames, nodes, batch, binary);
    return static_cast<int>(cudaGetLastError());
}
