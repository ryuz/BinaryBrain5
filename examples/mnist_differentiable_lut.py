"""FrameBuffer-to-FrameBuffer operator pipeline on NumPy input.

This is a small forward-only analogue of the BinaryBrain4
MnistDifferentiableLutSimple model. It does not train parameters.
"""

import numpy as np

from binarybrain5 import BinaryToReal, DifferentiableLut, FrameBuffer, RealToBinary


def main() -> None:
    pixels = np.array(
        [
            [0.0, 0.2, 0.9, 0.1],
            [0.8, 0.0, 0.4, 1.0],
        ],
        dtype=np.float32,
    )
    signal = FrameBuffer.from_numpy(pixels, host_only=True)

    to_binary = RealToBinary(threshold=0.5)
    lut = DifferentiableLut(output_node_size=2, lut_input_size=2)
    to_real = BinaryToReal(negative=-1.0, positive=1.0)

    binary = to_binary(signal)
    lut_output = lut(binary)
    reconstructed = to_real(binary)

    print("input:")
    print(signal.to_numpy())
    print("binary:")
    print(binary.to_numpy())
    print("lut output:")
    print(lut_output.to_numpy())
    print("binary to real:")
    print(reconstructed.to_numpy())


if __name__ == "__main__":
    main()
