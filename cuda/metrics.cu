// Metrics kernels (used by src/cuda/kernels/metrics.rs).

#include "common.cuh"

extern "C" __global__ void bb5_categorical_accuracy_kernel(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned long long frame =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frame >= frames) return;

    unsigned long long predicted = 0;
    unsigned long long expected = 0;
    float predicted_value = -1.0e30f;
    float expected_value = -1.0e30f;
    bool valid = false;
    for (unsigned long long node = 0; node < nodes; ++node) {
        const float prediction = logits[node * logits_stride + frame];
        const float label = target[node * target_stride + frame];
        if (prediction > predicted_value) {
            predicted_value = prediction;
            predicted = node;
        }
        if (label > expected_value) {
            expected_value = label;
            expected = node;
        }
        valid = valid || label > 0.0f;
    }
    statistics[frame] = valid && predicted == expected ? 1.0f : 0.0f;
    statistics[statistics_stride + frame] = valid ? 1.0f : 0.0f;
}

extern "C" int bb5_categorical_accuracy_f32(
    const float* logits, unsigned long long logits_stride,
    const float* target, unsigned long long target_stride,
    float* statistics, unsigned long long statistics_stride,
    unsigned long long frames, unsigned long long nodes)
{
    const unsigned int block_size = 128;
    const unsigned int grid_size =
        static_cast<unsigned int>((frames + block_size - 1) / block_size);
    bb5_categorical_accuracy_kernel<<<grid_size, block_size, 0, bb5_cuda_stream()>>>(
        logits, logits_stride, target, target_stride, statistics, statistics_stride,
        frames, nodes);
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : static_cast<int>(error);
}
