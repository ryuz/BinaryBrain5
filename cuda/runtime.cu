// Shared CUDA streams and host<->device copy helpers (used by src/cuda/runtime.rs).

#include "common.cuh"

cudaStream_t bb5_cuda_stream()
{
    static cudaStream_t stream = [] {
        cudaStream_t value = nullptr;
        if (cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) != cudaSuccess)
            return static_cast<cudaStream_t>(nullptr);
        return value;
    }();
    return stream;
}

cudaStream_t bb5_cuda_copy_stream()
{
    static cudaStream_t stream = [] {
        cudaStream_t value = nullptr;
        if (cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) != cudaSuccess)
            return static_cast<cudaStream_t>(nullptr);
        return value;
    }();
    return stream;
}

static cudaEvent_t bb5_cuda_compute_event()
{
    static cudaEvent_t event = [] {
        cudaEvent_t value = nullptr;
        if (cudaEventCreateWithFlags(&value, cudaEventDisableTiming) != cudaSuccess)
            return static_cast<cudaEvent_t>(nullptr);
        return value;
    }();
    return event;
}

// The copy stream must not overwrite a (possibly pooled and reused) device
// allocation while kernels queued on the compute stream may still access it.
extern "C" int bb5_cuda_prefetch_h2d(
    void* destination, const void* source, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_copy_stream();
    const cudaStream_t compute = bb5_cuda_stream();
    const cudaEvent_t event = bb5_cuda_compute_event();
    if (stream == nullptr || compute == nullptr || event == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    cudaError_t code = cudaEventRecord(event, compute);
    if (code != cudaSuccess)
        return static_cast<int>(code);
    code = cudaStreamWaitEvent(stream, event, 0);
    if (code != cudaSuccess)
        return static_cast<int>(code);
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, size, cudaMemcpyHostToDevice, stream));
}

// Host-to-device copy ordered on the compute stream. The kernels run on a
// cudaStreamNonBlocking stream, which does not synchronize with the legacy
// default stream used by plain cudaMemcpy.
extern "C" int bb5_cuda_memcpy_h2d(
    void* destination, const void* source, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_stream();
    if (stream == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, size, cudaMemcpyHostToDevice, stream));
}

// Memset ordered on the compute stream (see bb5_cuda_memcpy_h2d).
extern "C" int bb5_cuda_memset(void* destination, int value, unsigned long long size)
{
    const cudaStream_t stream = bb5_cuda_stream();
    if (stream == nullptr)
        return static_cast<int>(cudaErrorInitializationError);
    return static_cast<int>(cudaMemsetAsync(destination, value, size, stream));
}

extern "C" int bb5_cuda_synchronize_copy()
{
    const cudaStream_t stream = bb5_cuda_copy_stream();
    return stream == nullptr
        ? static_cast<int>(cudaErrorInitializationError)
        : static_cast<int>(cudaStreamSynchronize(stream));
}

extern "C" int bb5_cuda_synchronize()
{
    const cudaStream_t stream = bb5_cuda_stream();
    return stream == nullptr
        ? static_cast<int>(cudaSuccess)
        : static_cast<int>(cudaStreamSynchronize(stream));
}

// Device queries for BinaryBrain4 `get_device_name` / `set_device`.
extern "C" int bb5_cuda_device_name(int device, char* name, int size)
{
    if (size <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaDeviceProp prop;
    const cudaError_t error = cudaGetDeviceProperties(&prop, device);
    if (error != cudaSuccess) return static_cast<int>(error);
    int i = 0;
    for (; i < size - 1 && prop.name[i] != '\0'; ++i) name[i] = prop.name[i];
    name[i] = '\0';
    return 0;
}

extern "C" int bb5_cuda_set_device(int device)
{
    return static_cast<int>(cudaSetDevice(device));
}
