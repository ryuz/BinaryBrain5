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


def test_loss_metrics_and_adam_flow():
    logits = FrameBuffer.from_numpy(
        np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32), host_only=True
    )
    target = FrameBuffer.from_numpy(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), host_only=True
    )
    loss = LossSoftmaxCrossEntropy()
    gradient = loss.calculate(logits, target)
    metrics = MetricsCategoricalAccuracy()
    metrics.calculate(logits, target)
    assert loss.get() > 0
    assert metrics.get() == 1
    assert gradient.to_numpy().shape == (2, 2)

    lut = DifferentiableLut(1, 2)
    lut.backward(
        FrameBuffer.from_numpy(
            np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32), host_only=True
        ),
        FrameBuffer.from_numpy(
            np.array([[1.0], [1.0]], dtype=np.float32), host_only=True
        ),
    )
    before = lut.table()
    OptimizerAdam(learning_rate=0.1).update(lut)
    assert before != lut.table()


def test_frame_modulation_and_integration_match_binarybrain4():
    inputs = FrameBuffer.from_numpy(
        np.array([[0.2, 0.6]], dtype=np.float32), host_only=True
    )
    modulated = RealToBinary(frame_modulation_size=3)(inputs)
    assert modulated.to_numpy().tolist() == [[[0.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]

    integrated = BinaryToReal(
        negative=-1.0, positive=1.0, frame_integration_size=3
    )(modulated)
    assert np.allclose(integrated.to_numpy(), [[-1.0, 1.0 / 3.0]])
