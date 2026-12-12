"""A tiny manually-trained DifferentiableLut pipeline.

The LUT forward/backward kernels use CUDA when the input and gradients are
device resident; ``--device cpu`` keeps the same API on CPU.
"""

import argparse
import numpy as np

from binarybrain5 import (
    BinaryToReal,
    DifferentiableLut,
    FrameBuffer,
    LossSoftmaxCrossEntropy,
    MetricsCategoricalAccuracy,
    OptimizerAdam,
    RealToBinary,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device != "cpu"
    pixels = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    signal = FrameBuffer.from_numpy(pixels, host_only=not use_cuda)
    if args.device == "cuda" and not signal.device_available:
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    print("device:", "cuda" if signal.device_available else "cpu")

    real_to_binary = RealToBinary(threshold=0.5)
    lut = DifferentiableLut(output_node_size=2, lut_input_size=2)
    binary_to_real = BinaryToReal(negative=-1.0, positive=1.0)
    target = FrameBuffer.from_numpy(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        host_only=not signal.device_available,
    )
    loss = LossSoftmaxCrossEntropy()
    metrics = MetricsCategoricalAccuracy()
    optimizer = OptimizerAdam(learning_rate=0.1)
    for _ in range(8):
        binary = real_to_binary(signal)
        prediction = lut(binary)
        output = binary_to_real(prediction)
        loss.clear()
        gradient = loss.calculate(output, target)
        lut_gradient = binary_to_real.backward(prediction, gradient)
        lut.zero_grad()
        lut.backward(binary, lut_gradient)
        optimizer.update(lut)
        metrics.clear()
        metrics.calculate(output, target)

    print("loss:", loss.get(), "accuracy:", metrics.get())
    print("prediction:\n", output.to_numpy())


if __name__ == "__main__":
    main()
