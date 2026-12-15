// Loss function kernels (used by src/cuda/kernels/losses.rs).

#include "common.cuh"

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
