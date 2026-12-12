import numpy as np

from binarybrain5 import DifferentiableLut, FrameBuffer


def test_lut_backward_and_sgd_update():
    x = FrameBuffer.from_numpy(np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32), host_only=True)
    lut = DifferentiableLut(1, 2)
    before = lut.table()
    grad = FrameBuffer.from_numpy(np.array([[2.0], [3.0]], dtype=np.float32), host_only=True)
    lut.zero_grad()
    lut.backward(x, grad)
    assert lut.gradients()[2] == 2.0
    assert lut.gradients()[3] == 3.0
    lut.step(0.1)
    assert np.isclose(lut.table()[2], before[2] - 0.2)
