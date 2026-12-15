"""Python API tests (BinaryBrain4 compatible layers)."""

import numpy as np

import binarybrain5 as bb


def fb(values, shape=None):
    array = np.asarray(values, dtype=np.float32)
    if shape is not None:
        array = array.reshape(shape)
    return bb.FrameBuffer.from_numpy(array, host_only=True)


def test_loss_and_metrics():
    logits = fb([[2.0, 0.0], [0.0, 2.0]])
    target = fb([[1.0, 0.0], [0.0, 1.0]])
    loss = bb.LossSoftmaxCrossEntropy()
    gradient = loss.calculate(logits, target)
    metrics = bb.MetricsCategoricalAccuracy()
    metrics.calculate(logits, target)
    assert loss.get() > 0
    assert metrics.get() == 1
    assert gradient.to_numpy().shape == (2, 2)


def test_frame_modulation_and_integration_match_binarybrain4():
    # BinaryBrain4: modulated frame f of x is 1 when x > (f + 0.5) / M.
    modulation = bb.RealToBinary(frame_modulation_size=3)
    modulated = modulation(fb([[0.2, 0.6]]))
    # Thresholds 1/6, 1/2, 5/6; output frame = input_frame * M + f.
    assert modulated.to_numpy().tolist() == [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]

    integration = bb.BinaryToReal(frame_integration_size=3)
    integrated = integration(modulated)
    assert np.allclose(integrated.to_numpy(), [[1.0 / 3.0, 2.0 / 3.0]])

    dx = integration.backward(fb([[3.0, 6.0]]))
    assert np.allclose(dx.to_numpy(), [[1.0, 2.0]] * 3)


def test_ver4_style_lut_network_trains():
    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=3, bin_dtype=bb.DType.BIT),
        bb.DifferentiableLut([36], bin_dtype=bb.DType.BIT),
        bb.DifferentiableLut([6], connection="serial"),
        bb.AverageLut([2], connection="serial"),
        bb.BinaryToReal(frame_integration_size=3),
    ])
    assert net.set_input_shape([8]) == [2]
    rng = np.random.default_rng(0)
    x = fb(rng.random((32, 8)))
    t = fb(np.eye(2)[rng.integers(0, 2, 32)])
    loss = bb.LossSoftmaxCrossEntropy()
    optimizer = bb.OptimizerAdam()
    optimizer.set_variables(net.get_parameters(), net.get_gradients())
    lut = bb.DifferentiableLut([4])
    lut.set_input_shape([8])
    assert lut.W().shape == (4, 64)
    before = None
    for _ in range(3):
        y = net.forward(x, train=True)
        net.backward(loss.calculate(y, t))
        optimizer.update()
        before = y.to_numpy() if before is None else before
    assert net.forward(x, train=False).to_numpy().shape == (32, 2)


def test_ver4_style_dense_network_learns():
    net = bb.Sequential([bb.DenseAffine([16]), bb.ReLU(), bb.DenseAffine([3])])
    net.set_input_shape([4])
    rng = np.random.default_rng(1)
    x_values = rng.normal(size=(64, 4)).astype(np.float32)
    labels = (x_values[:, 0] > 0).astype(int) + (x_values[:, 1] > 0).astype(int)
    x, t = fb(x_values), fb(np.eye(3)[labels])
    loss = bb.LossSoftmaxCrossEntropy()
    optimizer = bb.OptimizerAdam(learning_rate=0.01)
    optimizer.set_model(net)
    losses = []
    for _ in range(50):
        loss.clear()
        net.backward(loss.calculate(net.forward(x, train=True), t))
        optimizer.update()
        losses.append(loss.get())
    assert losses[-1] < losses[0] * 0.5


def test_dense_affine_parameters_and_shapes():
    dense = bb.DenseAffine([2, 3], input_shape=[4])
    assert dense.W().shape == (6, 4)
    dense.set_parameters(np.ones((6, 4), np.float32), np.zeros(6, np.float32))
    y = dense.forward(fb(np.ones((2, 4))))
    assert y.to_numpy().shape == (2, 2, 3)
    assert np.allclose(y.to_numpy(), 4.0)
    dense.backward(fb(np.ones((2, 2, 3))))
    assert np.allclose(dense.dW(), 2.0)
    assert np.allclose(dense.db(), 2.0)


def test_max_pooling_fp32_and_bit_backward():
    x = fb([[0.0, 0.0, 1.0, 1.0]], (1, 1, 2, 2))
    dy = fb([[5.0]], (1, 1, 1, 1))
    zero = fb([[0.0, 0.0, 0.0, 0.0]], (1, 1, 2, 2))
    for dtype, expected in [(bb.DType.FP32, [5.0, 0, 0, 0]), (bb.DType.BIT, [0.0, 0, 0, 0])]:
        pool = bb.MaxPooling(filter_size=(2, 2), fw_dtype=dtype)
        assert pool.forward(x).to_numpy().ravel().tolist() == [1.0]
        assert pool.backward(dy).to_numpy().ravel().tolist() == [0.0, 0.0, 5.0, 0.0]
        pool.forward(zero)
        assert pool.backward(dy).to_numpy().ravel().tolist() == expected


def test_convolution_with_dense_affine():
    dense = bb.DenseAffine([1], input_shape=[1, 2, 2])
    dense.set_parameters(np.array([[0.1, 0.2, 0.3, 0.4]], np.float32), np.array([0.5], np.float32))
    conv = bb.Convolution2d(dense, filter_size=(2, 2))
    assert conv.set_input_shape([1, 3, 3]) == [1, 2, 2]
    y = conv.forward(fb(np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)))
    expected = [0.5 + 0.2 + 0.3 * 3 + 0.4 * 4, 0.5 + 0.1 + 0.4 + 0.3 * 4 + 0.4 * 5]
    assert np.allclose(y.to_numpy().ravel()[:2], expected)


def test_batch_normalization_matches_binarybrain4_formula():
    x = np.array([[1.0, -2.0], [3.0, 0.0], [5.0, 2.0], [7.0, 4.0]], dtype=np.float32)
    layer = bb.BatchNormalization(momentum=0.5, gamma=2.0, beta=0.25)
    y = layer.forward(fb(x), train=True).to_numpy()
    mean, var = x.mean(axis=0), x.var(axis=0)
    expected = (x - mean) / np.sqrt(var + 1.0e-7) * 2.0 + 0.25
    assert np.allclose(y, expected, atol=1.0e-5)
    assert np.allclose(layer.running_mean(), 0.5 * mean)
    assert np.allclose(layer.running_var(), 0.5 + 0.5 * x.var(axis=0, ddof=1))
    dx = layer.backward(fb(np.ones_like(x))).to_numpy()
    assert np.allclose(dx, 0.0, atol=1.0e-5)
    assert np.allclose(layer.dbeta(), [4.0, 4.0])


def test_binarize_and_hardtanh():
    x = fb(np.array([[-2.0], [0.0], [0.5], [1.0]], dtype=np.float32))
    dy = fb(np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32))
    binarize = bb.Binarize()
    assert binarize.forward(x).to_numpy().ravel().tolist() == [-1.0, -1.0, 1.0, 1.0]
    assert binarize.backward(dy).to_numpy().ravel().tolist() == [0.0, 2.0, 3.0, 0.0]
    bit = bb.Binarize(bin_dtype=bb.DType.BIT)
    assert bit.forward(x, train=False).to_numpy().ravel().tolist() == [0.0, 0.0, 1.0, 1.0]
    hardtanh = bb.HardTanh()
    assert hardtanh.forward(x, train=False).to_numpy().ravel().tolist() == [-1.0, 0.0, 0.5, 1.0]
