"""A tiny manually-trained DifferentiableLut pipeline.

The LUT forward/backward kernels use CUDA when the input and gradients are
device resident; ``--device cpu`` keeps the same API on CPU.
"""

import argparse
import numpy as np

from binarybrain5 import BinaryToReal, DifferentiableLut, FrameBuffer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device != "cpu"
    pixels = np.array(
        [[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float32
    )
    signal = FrameBuffer.from_numpy(pixels, host_only=not use_cuda)
    if args.device == "cuda" and not signal.device_available:
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    print("device:", "cuda" if signal.device_available else "cpu")

    lut = DifferentiableLut(output_node_size=1, lut_input_size=2)
    target = FrameBuffer.from_numpy(
        np.array([[1.0], [0.0]], dtype=np.float32), host_only=not signal.device_available
    )
    for _ in range(8):
        prediction = lut(signal)
        gradient = FrameBuffer.from_numpy(
            prediction.to_numpy() - target.to_numpy(),
            host_only=not signal.device_available,
        )
        lut.zero_grad()
        lut.backward(signal, gradient)
        lut.step(0.5)

    result = BinaryToReal(negative=-1.0, positive=1.0)(lut(signal))
    print("prediction:")
    print(result.to_numpy())
    print("parameter gradients:", lut.gradients())


if __name__ == "__main__":
    main()
