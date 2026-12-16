# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""NumPy <-> BinaryBrain5 Tensor/FrameBuffer CPU and GPU example."""

import numpy as np

from binarybrain5 import FrameBuffer, Tensor


def run_cpu() -> None:
    lhs = np.arange(6, dtype=np.float32).reshape(2, 3)
    rhs = np.full((2, 3), 10.0, dtype=np.float32)
    result = Tensor.from_numpy(lhs, host_only=True) + Tensor.from_numpy(
        rhs, host_only=True
    )
    print("CPU Tensor:")
    print(result.to_numpy())

    lhs_frames = np.arange(6, dtype=np.float32).reshape(3, 2)
    rhs_frames = np.full((3, 2), 1.0, dtype=np.float32)
    result_frames = FrameBuffer.from_numpy(
        lhs_frames, host_only=True
    ) + FrameBuffer.from_numpy(rhs_frames, host_only=True)
    print("CPU FrameBuffer (frames, nodes):")
    print(result_frames.to_numpy())
    print("CPU FrameBuffer frame_stride:", result_frames.frame_stride)


def run_gpu() -> None:
    lhs = Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    rhs = Tensor.from_numpy(np.full((2, 3), 10.0, dtype=np.float32))
    if not lhs.device_available or not rhs.device_available:
        print("GPU: skipped (CUDA device is unavailable)")
        return

    result = lhs + rhs
    result.synchronize()
    print("GPU Tensor:")
    print(result.to_numpy())

    lhs_frames = FrameBuffer.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2))
    rhs_frames = FrameBuffer.from_numpy(
        np.full((3, 2), 1.0, dtype=np.float32)
    )
    result_frames = lhs_frames + rhs_frames
    result_frames.synchronize()
    print("GPU FrameBuffer (frames, nodes):")
    print(result_frames.to_numpy())


if __name__ == "__main__":
    run_cpu()
    run_gpu()
