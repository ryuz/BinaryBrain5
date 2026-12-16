// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

// Metrics kernels (used by src/cuda/kernels/metrics.rs).

#include "common.cuh"

// BinaryBrain4 MetricsCategoricalAccuracy: per (pixel, frame) over the
// channels; valid when some t > 0, correct when t > 0 at the first maximum
// of y. Statistics rows `pixel` (correct) and `pixels + pixel` (valid).
extern "C" __global__ void bb5_categorical_accuracy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long channels, unsigned long long pixels)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long pixel = bb5_grid_node();
    if (frame >= frames) return;

    float predicted_value = -3.402823466e38f;
    float predicted_label = -3.402823466e38f;
    bool valid = false;
    for (unsigned long long ch = 0; ch < channels; ++ch) {
        const unsigned long long node = ch * pixels + pixel;
        const float prediction = logits[node * logits_stride + frame];
        const float label = target[node * target_stride + frame];
        if (label > 0.0f) valid = true;
        if (prediction > predicted_value) {
            predicted_value = prediction;
            predicted_label = label;
        }
    }
    statistics[pixel * statistics_stride + frame] = valid && predicted_label > 0.0f ? 1.0f : 0.0f;
    statistics[(pixels + pixel) * statistics_stride + frame] = valid ? 1.0f : 0.0f;
}

extern "C" int bb5_categorical_accuracy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long channels, unsigned long long pixels)
{
    if (frames == 0 || pixels == 0) return 0;
    const unsigned int block_size = 128;
    const dim3 grid = bb5_node_grid((frames + block_size - 1) / block_size, pixels);
    bb5_categorical_accuracy_kernel<<<grid, block_size, 0, bb5_cuda_stream()>>>(
        logits, logits_stride, target, target_stride, statistics, statistics_stride,
        frames, channels, pixels);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}
