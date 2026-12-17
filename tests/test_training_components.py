# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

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
    # an all-zero window drops the gradient in both types
    for dtype, expected in [(bb.DType.FP32, [0.0, 0, 0, 0]), (bb.DType.BIT, [0.0, 0, 0, 0])]:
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


def _small_lut_net(seed=1):
    net = bb.Sequential([
        bb.DifferentiableLut([12], seed=seed),
        bb.DifferentiableLut([6], N=4, seed=seed),
        bb.DifferentiableLut([2], seed=seed),
    ])
    net.set_input_shape([16])
    return net


def _binary_inputs(frames=32, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((frames, 16)) > 0.5).astype(np.float32)


def test_dumps_and_loads_restore_the_network():
    x = fb(_binary_inputs())
    source = _small_lut_net(seed=1)
    source.forward(x, train=True)
    data = source.dumps()
    target = _small_lut_net(seed=2)
    assert target.loads(data + b"rest") == b"rest"
    assert target.dumps() == data
    assert np.array_equal(source.forward(x, train=False).to_numpy(),
                          target.forward(x, train=False).to_numpy())


def test_sequential_indexing():
    net = _small_lut_net()
    assert len(net) == 3
    assert isinstance(net[0], bb.DifferentiableLut)
    assert net[-1].output_shape == [2]
    assert len(list(net)) == 3


def test_binary_lut_reproduces_differentiable_lut():
    net = _small_lut_net()
    x = fb(_binary_inputs(64))
    expected = net.forward(x, train=False).to_numpy()
    luts = bb.Sequential([bb.BinaryLut.from_sparse_model(layer) for layer in net])
    assert np.array_equal(luts.forward(x, train=False).to_numpy(), expected)
    imported = bb.BinaryLut([12], input_shape=[16])
    imported.import_layer(net[0])
    assert imported.get_node_connection_index(3, 1) == net[0].get_node_connection_index(3, 1)


def test_save_and_load_networks(tmp_path=None):
    import tempfile
    path = tmp_path or tempfile.mkdtemp()
    net = _small_lut_net(seed=1)
    name = bb.save_networks(str(path), net, backups=2)
    assert bb.get_latest_path(str(path)).endswith(name)
    other = _small_lut_net(seed=2)
    assert bb.load_networks(str(path), other)
    assert other.dumps() == net.dumps()
    assert not bb.load_networks(str(path), other, name="missing", verbose=False)


def test_verilog_export():
    net = _small_lut_net()
    text = bb.make_verilog_lut_layers("LutNet", net)
    assert "module LutNet\n" in text
    assert text.count("module LutNet_sub") == 6  # stream wrapper + base per layer
    rtl = bb.make_verilog_lut_layers("LutNet", net, device="RTL")
    assert "bb_lut" in rtl
    import io
    f = io.StringIO()
    bb.dump_verilog_readmemb_image_classification(
        f, [(np.array([[0.0, 0.9], [1.0, 0.2]], dtype=np.float32), np.array([3, 1]))],
        class_digits=4)
    assert f.getvalue() == "0011_10\n0001_01\n"


def test_bit_dtype_lut_network_matches_fp32():
    rng = np.random.default_rng(3)
    x = rng.random((21, 16)).astype(np.float32)

    def make(dtype):
        net = bb.Sequential([
            bb.RealToBinary(frame_modulation_size=3, bin_dtype=dtype),
            bb.DifferentiableLut([12], bin_dtype=dtype),
            bb.AverageLut([4], bin_dtype=dtype),
            bb.BinaryToReal(frame_integration_size=3, bin_dtype=dtype),
        ])
        net.set_input_shape([16])
        return net

    outputs = []
    for dtype in (bb.DType.FP32, bb.DType.BIT):
        net = make(dtype)
        hidden = net[0].forward(fb(x), train=False)
        assert hidden.dtype == ("bit" if dtype == bb.DType.BIT else "f32")
        outputs.append(net.forward(fb(x), train=False).to_numpy())
    assert np.array_equal(outputs[0], outputs[1])


def test_parameter_lock_keeps_parameters():
    net = bb.Sequential([bb.DifferentiableLut([16]), bb.DenseAffine([8]), bb.BatchNormalization()])
    net.set_input_shape([24])
    x = bb.FrameBuffer.from_numpy((np.random.default_rng(0).random((32, 24)) > 0.5).astype(np.float32))
    net.send_command("parameter_lock true")
    net[2].send_command("parameter_lock false")
    before = [net[0].W().copy(), net[1].W().copy(), net[2].gamma().copy()]
    optimizer = bb.OptimizerAdam()
    optimizer.set_variables(net.get_parameters(), net.get_gradients())
    y = net.forward(x, train=True)
    net.backward(bb.FrameBuffer.from_numpy(np.ones((32, 8), np.float32)))
    optimizer.update()
    assert np.array_equal(net[0].W(), before[0])
    assert np.array_equal(net[1].W(), before[1])
    assert not np.array_equal(net[2].gamma(), before[2])


def test_switcher_switches_models_and_round_trips():
    lut = bb.DifferentiableLut([10], name="lut0")
    dense = bb.Sequential([bb.DenseAffine([10]), bb.BatchNormalization(), bb.Binarize()])
    switcher = bb.Switcher({"lut": lut, "dense": dense}, init_model_name="dense")
    net = bb.Sequential([switcher])
    assert net.set_input_shape([30]) == [10]
    assert switcher.get_current_model_name() == "dense"
    net.send_command("switch_model lut")
    assert switcher.get_current_model() is lut and switcher["dense"] is dense
    x = bb.FrameBuffer.from_numpy((np.random.default_rng(1).random((16, 30)) > 0.5).astype(np.float32))
    np.testing.assert_array_equal(net.forward(x, train=False).to_numpy(), lut.forward(x, train=False).to_numpy())
    data = switcher.dumps()
    other = bb.Switcher({"lut": bb.DifferentiableLut([10]),
                         "dense": bb.Sequential([bb.DenseAffine([10]), bb.BatchNormalization(), bb.Binarize()])})
    other.set_input_shape([30])
    other.loads(data)
    assert other.get_current_model_name() == "lut" and other.dumps() == data
    assert lut.get_name() == "lut0" and dense.get_name() == "Sequential"


def test_sequential_can_be_subclassed():
    class Net(bb.Sequential):
        def __init__(self):
            self.lut = bb.DifferentiableLut([10])
            super().__init__([self.lut], name="net")

        def forward(self, x, train=True):
            return self.lut.forward(x, train)

    net = Net()
    assert len(net) == 1 and net.get_name() == "net" and net[0] is net.lut
    net.set_input_shape([30])
    x = bb.FrameBuffer.from_numpy(np.zeros((8, 30), np.float32))
    assert net.forward(x).to_numpy().shape == (8, 10)


def test_stochastic_lut_network_trains_and_round_trips():
    net = bb.Sequential([
        bb.Convolution2d(bb.Sequential([bb.DifferentiableLut([12], batch_norm=False, binarize=False)]),
                         filter_size=(3, 3)),
        bb.StochasticMaxPooling(filter_size=(2, 2)),
        bb.Reduce([3]),
    ])
    net.set_input_shape([1, 6, 6])
    net.send_command("lut_binarize true")
    x = bb.FrameBuffer.from_numpy(np.random.default_rng(2).random((8, 1, 6, 6)).astype(np.float32))
    y = net.forward(x, train=True)
    assert y.to_numpy().shape == (8, 3)
    dx = net.backward(bb.FrameBuffer.from_numpy(np.ones((8, 3), np.float32)))
    assert dx.to_numpy().shape == (8, 1, 6, 6)
    other = bb.Sequential([
        bb.Convolution2d(bb.Sequential([bb.DifferentiableLut([12], batch_norm=False, binarize=False)]),
                         filter_size=(3, 3)),
        bb.StochasticMaxPooling(filter_size=(2, 2)),
        bb.Reduce([3]),
    ])
    other.set_input_shape([1, 6, 6])
    other.loads(net.dumps())
    assert other.dumps() == net.dumps()
    np.testing.assert_array_equal(other.forward(x, train=False).to_numpy(), net.forward(x, train=False).to_numpy())


def test_hls_network_trains_and_writes_hls():
    import io
    net = bb.Sequential([
        bb.Binarize(binary_th=0.5, binary_low=0.0, binary_high=1.0),
        bb.DifferentiableLut([24]),
        bb.DifferentiableLut([3, 4]),
        bb.DepthwiseDenseAffineQuantize([3]),
    ])
    net.set_input_shape([1, 6, 6])
    net.send_command("binary true")
    rng = np.random.default_rng(3)
    x = bb.FrameBuffer.from_numpy(rng.random((16, 1, 6, 6)).astype(np.float32))
    loss = bb.LossSoftmaxCrossEntropy()
    opt = bb.OptimizerAdam(learning_rate=0.01)
    opt.set_variables(net.get_parameters(), net.get_gradients())
    t = bb.FrameBuffer.from_numpy(np.identity(3, dtype=np.float32)[rng.integers(0, 3, 16)])
    w0 = net[3].W().copy()
    net.backward(loss.calculate(net.forward(x, train=True), t))
    opt.update()
    assert not np.array_equal(w0, net[3].W())
    wq = net[3].WQ()
    assert wq.shape == (3, 1, 4) and net[3].bQ().shape == (3, 1)
    np.testing.assert_array_equal(wq * 256, np.round(wq * 256))
    lut = net[2]
    assert lut.get_node_connection_size(0) == 6 and lut.get_lut_table_size(0) == 64
    assert lut.get_input_node_size() == 24 and lut.get_output_node_size() == 12
    f = io.StringIO()
    bb.dump_hls_lut_layer(f, "L2", lut)
    text = f.getvalue()
    assert text == bb.make_hls_lut_layer("L2", lut)
    assert "inline ap_uint<12> L2(ap_uint<24> in_data)" in text
    table = "".join(str(int(lut.get_lut_table(5, i))) + "," for i in range(64))
    assert "table[64] = {" + table + "};" in text
    other = bb.DepthwiseDenseAffineQuantize([3])
    other.set_input_shape([3, 4])
    other.loads(net[3].dumps())
    np.testing.assert_array_equal(other.W(), net[3].W())


def test_cifar10_style_binary_dense_cnn_trains_and_round_trips():
    # BinaryBrain4 Cifar10DenseCnn: RealToBinary with depth modulation, BIT
    # convolutions of DenseAffine + BN + ReLU(bin_dtype=BIT), "binary true".
    bit = bb.DType.BIT

    def conv(ch, fs):
        return bb.Convolution2d(
            bb.Sequential([bb.DenseAffine([ch]), bb.BatchNormalization(), bb.ReLU(bin_dtype=bit)]),
            filter_size=fs, fw_dtype=bit)

    def make():
        net = bb.Sequential([
            bb.RealToBinary(frame_modulation_size=3, depth_modulation_size=5, bin_dtype=bit),
            bb.Sequential([conv(8, (3, 3)), bb.MaxPooling(filter_size=(2, 2), fw_dtype=bit),
                           conv(4, (3, 3))]),
            bb.BinaryToReal(frame_integration_size=3, bin_dtype=bit),
        ])
        assert net.set_input_shape([3, 8, 8]) == [4, 1, 1]
        net.send_command("binary true")
        return net

    net = make()
    rng = np.random.default_rng(5)
    x = bb.FrameBuffer.from_numpy(rng.random((8, 3, 8, 8)).astype(np.float32))
    t = bb.FrameBuffer.from_numpy(np.identity(4, dtype=np.float32)[rng.integers(0, 4, 8)])
    loss = bb.LossSoftmaxCrossEntropy()
    opt = bb.OptimizerAdam()
    opt.set_variables(net.get_parameters(), net.get_gradients())
    for _ in range(3):
        y = net.forward(x, train=True)
        net.backward(loss.calculate(y, t))
        opt.update()
    y = net.forward(x, train=False).to_numpy()
    # Each output is the mean of 3 binary frames.
    np.testing.assert_array_equal(y * 3, np.round(y * 3))
    other = make()
    other.loads(net.dumps())
    np.testing.assert_array_equal(other.forward(x, train=False).to_numpy(), y)
    assert other.dumps() == net.dumps()


def test_lut_connection_and_table_lists():
    # BinaryBrain4 SparseModel get/set_connection_list, get_lut_table_list.
    lut = bb.DifferentiableLut([8], connection="random", N=4)
    lut.set_input_shape([20])
    conn = np.array(lut.get_connection_list())
    assert conn.shape == (8, 4)
    assert conn[3, 2] == lut.get_node_connection_index(3, 2)
    tables = np.array(lut.get_lut_table_list())
    assert tables.shape == (8, 16)
    assert tables[5, 7] == lut.get_lut_table(5, 7)
    conn[0] = [1, 2, 3, 4]
    lut.set_connection_list(conn.tolist())
    assert lut.get_connection_list()[0] == [1, 2, 3, 4]
    try:
        lut.set_connection_list([[0, 0, 0, 20]] * 8)
        raise AssertionError("out of range input accepted")
    except ValueError:
        pass
    ave = bb.AverageLut([2], connection="serial", N=4)
    ave.set_input_shape([8])
    assert ave.get_connection_list() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_convolution_keeps_filter_output_shape_in_dumps():
    # BinaryBrain4 saves the filter output shape ([4, 1, 1]) in col2im.
    def make():
        net = bb.Convolution2d(bb.Sequential([bb.DifferentiableLut([4, 1, 1], connection="depthwise")]),
                               filter_size=(3, 3))
        net.set_input_shape([4, 5, 5])
        return net
    net = make()
    data = net.dumps()
    shape = np.array([3, 4, 1, 1], dtype=np.int64).tobytes()
    assert shape in data
    other = make()
    other.loads(data)
    assert other.dumps() == data


def test_instance_names_are_saved_and_loaded():
    # BinaryBrain4 writes the instance name in the Model base of each object
    # and takes it on load only when the layer is not named yet.
    def make(name):
        net = bb.Sequential([bb.DenseAffine([3], name=name), bb.BatchNormalization()], name="seq")
        net.set_input_shape([4, 1, 1])
        return net
    net = make("affine")
    data = net.dumps()
    assert b"affine" in data and b"seq" in data
    named = make("other")
    named.loads(data)
    assert named[0].get_name() == "other"
    unnamed = bb.Sequential([bb.DenseAffine([3]), bb.BatchNormalization()])
    unnamed.set_input_shape([4, 1, 1])
    unnamed.loads(data)
    assert unnamed[0].get_name() == "affine"
    assert unnamed.dumps() == data
    # BatchNormalization parameters are 1-D tensors of the node count.
    bn = bb.BatchNormalization()
    bn.set_input_shape([2, 3, 3])
    assert np.array([1, 18], dtype=np.int64).tobytes() in bn.dumps()


def test_shapes_info_and_image_helpers(tmp_path):
    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=3, bin_dtype=bb.DType.BIT),
        bb.Switcher({
            "dense": bb.Convolution2d(bb.Sequential([bb.DenseAffine([4, 1, 1]), bb.BatchNormalization(),
                                                     bb.Binarize(bin_dtype=bb.DType.BIT)]),
                                      filter_size=(3, 3), fw_dtype=bb.DType.BIT),
            "lut": bb.Convolution2d(bb.DifferentiableLut([4, 1, 1], bin_dtype=bb.DType.BIT),
                                    filter_size=(3, 3), fw_dtype=bb.DType.BIT),
        }, init_model_name="lut"),
        bb.BinaryToReal(frame_integration_size=3, bin_dtype=bb.DType.BIT),
    ])
    assert net.set_input_shape([1, 8, 8]) == [4, 6, 6]
    assert net.get_input_shape() == [1, 8, 8]
    assert net[1].get_output_shape() == [4, 6, 6]
    info = net.get_info()
    assert "[DifferentiableLut]" in info and "{4, 6, 6}" in info
    assert "[DifferentiableLut]" not in net.get_info(2)
    assert isinstance(bb.get_version_string(), str)
    assert bb.get_device_count() >= 0
    bb.set_device(0)

    img = bb.make_image_tile(2, 3, iter([np.full((1, 2, 2), i, np.float32) for i in range(6)]))
    assert img.shape == (1, 4, 6)
    assert img[0, 3, 5] == 5
    path = tmp_path / "tile.ppm"
    bb.write_ppm(str(path), (img * 10).astype(np.uint8))
    lines = path.read_text().split("\n")
    assert lines[:3] == ["P3", "6 4", "255"]
    assert lines[3 + 3 * 6 + 5] == "50 50 50"


def test_softmax_cross_entropy_runs_per_pixel():
    # [C, H, W] targets: softmax over the channels of each pixel (BinaryBrain4).
    y = np.zeros((2, 3, 2, 2), np.float32)
    y[:, 1] = 2.0
    t = np.zeros_like(y)
    t[:, 1] = 1.0
    t[1, :, 1, 1] = 0.0  # one pixel without a label
    loss = bb.LossSoftmaxCrossEntropy()
    metrics = bb.MetricsCategoricalAccuracy()
    dy = loss.calculate(bb.FrameBuffer.from_numpy(y), bb.FrameBuffer.from_numpy(t)).to_numpy()
    metrics.calculate(bb.FrameBuffer.from_numpy(y), bb.FrameBuffer.from_numpy(t))
    p = np.exp(2.0) / (np.exp(2.0) + 2.0)
    assert abs(loss.get() + np.log(p + 1e-7)) < 1e-5
    assert metrics.get() == 1.0
    assert abs(dy[0, 1, 0, 0] - (p - 1.0) / 7.0) < 1e-6
    assert dy[1, 0, 1, 1] == 0.0


def test_frame_buffer_operators():
    # BinaryBrain4 FrameBuffer + - * / with a FrameBuffer or a number.
    a = np.arange(12, dtype=np.float32).reshape(4, 3) - 5
    b = np.arange(12, dtype=np.float32).reshape(4, 3) % 4 + 1
    for host_only in (True, False):
        x = bb.FrameBuffer.from_numpy(a, host_only=host_only)
        y = bb.FrameBuffer.from_numpy(b, host_only=host_only)
        np.testing.assert_array_equal((x * 0.5 + y * 0.5).to_numpy(), a * 0.5 + b * 0.5)
        np.testing.assert_array_equal((x - y).to_numpy(), a - b)
        np.testing.assert_array_equal((x / y).to_numpy(), a / b)
        np.testing.assert_array_equal((1.0 - y).to_numpy(), 1.0 - b)
        np.testing.assert_array_equal((2 * x).to_numpy(), 2 * a)
        np.testing.assert_array_equal((6.0 / y).to_numpy(), np.float32(6.0) / b)


def test_system_functions():
    # BinaryBrain4 introduction/binarybrain_system calls.
    assert isinstance(bb.get_version_string(), str)
    bb.omp_set_num_threads(2)
    bb.omp_set_num_threads(0)
    count = bb.get_device_count()
    assert isinstance(bb.get_cuda_driver_version_string(), str)
    text = bb.get_device_properties_string(0)
    assert text.startswith("name") if count else text == "no CUDA\n"
    available = bb.is_device_available()
    assert available == (count > 0 and available)
    try:
        bb.set_host_only(True)
        assert not bb.is_device_available()
        x = bb.FrameBuffer.from_numpy(np.zeros((2, 3), dtype=np.float32))
        assert not x.device_available
        layer = bb.ReLU()
        layer.set_input_shape([3])
        np.testing.assert_array_equal(layer.forward(x).to_numpy(), np.zeros((2, 3)))
    finally:
        bb.set_host_only(False)
    assert bb.is_device_available() == available


def test_networks_are_saved_under_the_instance_name(tmp_path):
    # BinaryBrain4 names the .bb_net file after get_name() (the set_name name).
    net = bb.Sequential([bb.DenseAffine([3])])
    net.set_input_shape([2])
    net.set_name("MyNet")
    bb.save_networks(str(tmp_path), net, name="a")
    assert (tmp_path / "a" / "MyNet.bb_net").exists()
    assert bb.load_networks(str(tmp_path), net, name="a")
    # files of earlier BinaryBrain5 versions (layer name) are still read
    (tmp_path / "a" / "MyNet.bb_net").rename(tmp_path / "a" / "Sequential.bb_net")
    assert bb.load_networks(str(tmp_path), net, name="a")
    unnamed = bb.Sequential([bb.DenseAffine([3])])
    unnamed.set_input_shape([2])
    bb.save_models(str(tmp_path / "b"), unnamed)
    assert (tmp_path / "b" / "Sequential.bb_net").exists()


def test_dense_affine_runs_without_cublas():
    # Without cuBLAS (BB5_CUBLAS_PATH pointing nowhere) DenseAffine falls back
    # to the host and trains exactly as with cuBLAS.
    import os
    import subprocess
    import sys
    if not bb.is_device_available():
        return
    code = (
        "import numpy as np, binarybrain5 as bb\n"
        "rng = np.random.default_rng(0)\n"
        "x = rng.random((64, 12)).astype(np.float32)\n"
        "t = np.eye(3)[rng.integers(0, 3, 64)].astype(np.float32)\n"
        "net = bb.Sequential([bb.DenseAffine([8]), bb.ReLU(), bb.DenseAffine([3])])\n"
        "net.set_input_shape([12])\n"
        "opt = bb.OptimizerAdam(); opt.set_variables(net.get_parameters(), net.get_gradients())\n"
        "loss = bb.LossSoftmaxCrossEntropy()\n"
        "for _ in range(10):\n"
        "    y = net.forward(bb.FrameBuffer.from_numpy(x), train=True)\n"
        "    net.backward(loss.calculate(y, bb.FrameBuffer.from_numpy(t))); opt.update()\n"
        "print(bb.is_cublas_available(), repr(loss.get()))\n"
    )
    results = []
    for path in ("/nonexistent/libcublas.so.13", ""):
        env = dict(os.environ, BB5_CUBLAS_PATH=path)
        out = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                             capture_output=True, text=True).stdout.split()
        results.append(out)
    assert results[0][0] == "False"
    if results[1][0] == "True":
        np.testing.assert_allclose(float(results[0][1]), float(results[1][1]), rtol=1e-5)


def test_sgd_and_adagrad_optimizers():
    for cls, lr in [(bb.OptimizerSgd, 0.1), (bb.OptimizerAdaGrad, 0.01), (bb.OptimizerAdam, 0.001)]:
        layer = bb.DenseAffine([2], input_shape=[3])
        w0 = np.asarray(layer.W()).copy()
        optimizer = cls(learning_rate=lr)
        assert isinstance(optimizer, bb.Optimizer)
        optimizer.set_variables(layer.get_parameters(), layer.get_gradients())
        x = fb([[1.0, 2.0, 3.0]])
        layer.forward(x)
        layer.backward(fb([[1.0, -1.0]]))
        dw = np.asarray(layer.dW()).copy()
        optimizer.step()
        assert np.allclose(np.asarray(layer.dW()), dw), "step keeps the gradients"
        optimizer.zero_grad()
        assert np.all(np.asarray(layer.dW()) == 0)
        if cls is bb.OptimizerSgd:
            assert np.allclose(np.asarray(layer.W()), w0 - lr * dw, atol=1e-7)
        elif cls is bb.OptimizerAdaGrad:
            expected = w0 - lr * dw / (np.sqrt(dw * dw) + 1e-7)
            assert np.allclose(np.asarray(layer.W()), expected, atol=1e-6)
        optimizer.set_learning_rate(lr * 2)
        assert np.isclose(optimizer.learning_rate, lr * 2)


def test_cross_entropy_losses():
    y = fb([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    t = fb([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    loss = bb.LossCrossEntropy()
    assert isinstance(loss, bb.LossFunction)
    dy = loss.calculate(y, t).to_numpy()
    assert np.isclose(loss.get(), -(np.log(0.7) + np.log(0.8)) / 2, atol=1e-6)
    assert np.allclose(dy, [[-1 / 0.7 / 2, 0, 0], [0, -1 / 0.8 / 2, 0]], atol=1e-6)
    loss = bb.LossBinaryCrossEntropy()
    dy = loss.calculate(y, t).to_numpy()
    expected = -(np.log(0.7) + np.log(0.8) * 2 + np.log(0.9) * 3) / 2
    assert np.isclose(loss.get(), expected, atol=1e-6)
    assert np.isclose(dy[0, 1], 1 / 0.8 / 2, atol=1e-6)
    assert isinstance(bb.MetricsCategoricalAccuracy(), bb.Metrics)


def test_utility_layers():
    x = np.arange(24, dtype=np.float32).reshape(2, 12)
    shuffle = bb.Shuffle(3, input_shape=[12])
    y = shuffle(fb(x)).to_numpy()
    assert y[0].tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    assert np.array_equal(shuffle.backward(fb(y)).to_numpy(), x)

    encode = bb.BitEncode(2, input_shape=[1, 2])
    y = encode(fb([[[0.0, 1.0]], [[0.4, 0.7]]])).to_numpy()
    # (int)(x * 3): 0, 3 / 1, 2 -> bit0 then bit1 along the depth
    assert y.shape == (2, 2, 2)
    assert y[:, 0].tolist() == [[0, 1], [1, 0]] and y[:, 1].tolist() == [[0, 1], [0, 1]]

    dropout = bb.Dropout(rate=0.5, seed=2)
    x = np.ones((4, 32), dtype=np.float32)
    y = dropout(fb(x)).to_numpy()
    assert set(np.unique(y)) <= {0.0, 1.0} and np.all(y == y[0])
    assert np.allclose(dropout(fb(x), train=False).to_numpy(), 0.5)

    error = bb.InsertBitError(1.0)
    xb = np.array([[1.0, 0.0, 1.0]], dtype=np.float32)
    assert error(fb(xb)).to_numpy().tolist() == [[0.0, 1.0, 0.0]]
    assert error.backward(fb([[1.0, 2.0, 3.0]])).to_numpy().tolist() == [[-1.0, -2.0, -3.0]]
    assert error(fb(xb), train=False).to_numpy().tolist() == xb.tolist()

    concat = bb.Concatenate()
    a = np.ones((2, 1, 2), dtype=np.float32)
    b = np.zeros((2, 2, 2), dtype=np.float32)
    y = concat([fb(a), fb(b)])
    assert y.to_numpy().shape == (2, 3, 2)
    da, db = concat.backward(y)
    assert np.array_equal(da.to_numpy(), a) and np.array_equal(db.to_numpy(), b)
    assert concat.set_input_shape_multi([[1, 2], [2, 2]]) == [3, 2]

    for layer, fresh in [
        (shuffle, bb.Shuffle(1)),
        (encode, bb.BitEncode(1)),
        (dropout, bb.Dropout()),
        (error, bb.InsertBitError(0.0)),
        (concat, bb.Concatenate()),
    ]:
        fresh.loads(layer.dumps())
        assert fresh.dumps() == layer.dumps()


def test_max_lut_im2col_col2im_and_lut_block(tmp_path):
    rng = np.random.default_rng(3)
    x = (rng.random((20, 36)) > 0.7).astype(np.float32)
    layer = bb.MaxLut([6], connection='random', input_shape=[36])
    y = layer.forward(bb.FrameBuffer.from_numpy(x)).to_numpy()
    conn = np.array(layer.get_connection_list())
    np.testing.assert_array_equal(y, x[:, conn].max(axis=2))
    assert all(row[0] is False and all(row[1:]) for row in layer.get_lut_table_list())
    dx = layer.backward(bb.FrameBuffer.from_numpy(np.ones_like(y))).to_numpy()
    assert dx.sum() == y.size
    other = bb.MaxLut([6])
    other.loads(layer.dumps())
    np.testing.assert_array_equal(other.forward(bb.FrameBuffer.from_numpy(x)).to_numpy(), y)

    img = rng.random((2, 3, 5, 6)).astype(np.float32)
    im2col = bb.ConvolutionIm2Col((3, 3), padding='same', border_mode='constant')
    col = im2col.forward(bb.FrameBuffer.from_numpy(img))
    assert im2col.get_border_mode() == 'constant' and im2col.get_padding() == 'same'
    assert col.to_numpy().shape == (2 * 5 * 6, 3, 3, 3)
    col2im = bb.ConvolutionCol2Im((5, 6))
    centre = bb.FrameBuffer.from_numpy(col.to_numpy()[:, :, 1, 1].copy())
    np.testing.assert_array_equal(col2im.forward(centre).to_numpy(), img)

    dense = bb.DepthwiseDenseAffine([6], depth_size=3, input_shape=[12])
    w, b = np.asarray(dense.W()), np.asarray(dense.b())
    assert w.shape == (3, 2, 4) and b.shape == (3, 2)
    xr = rng.random((4, 12)).astype(np.float32)
    expected = np.einsum('doi,fdi->fdo', w, xr.reshape(4, 3, 4)) + b
    np.testing.assert_allclose(dense.forward(bb.FrameBuffer.from_numpy(xr)).to_numpy(),
                               expected.reshape(4, 6), rtol=1e-5, atol=1e-6)

    block = bb.DifferentiableLutBlock([10], 3, name='blk')
    block.set_input_shape([360])
    assert [layer.get_name() for layer in block.layers] == ['blk_2', 'blk_1', 'blk_0']
    assert isinstance(block, bb.Sequential) and block.get_output_shape() == [10]
    other = bb.DifferentiableLutBlock([10], 3)
    other.loads(block.dumps())
    assert other.dumps() == block.dumps()


def test_dense_affine_quantize_and_binary_dense_affine():
    rng = np.random.default_rng(5)
    x = (rng.random((6, 10)) * 4 - 2).astype(np.float32)
    layer = bb.DenseAffineQuantize([4], weight_bits=3, weight_scale=0, input_bits=4,
                                   input_scale=0.25, output_bits=0, input_shape=[10])
    xb = bb.FrameBuffer.from_numpy(x)
    y = layer.forward(xb).to_numpy()
    np.testing.assert_array_equal(xb.to_numpy(), x)  # the input is not modified
    wq, bq = np.asarray(layer.WQ()), np.asarray(layer.bQ())
    assert np.all(np.abs(wq / 0.25 - np.round(wq / 0.25)) < 1e-6)
    xq = np.clip(np.floor(x / 0.25 + 0.5), -8, 7) * 0.25
    np.testing.assert_allclose(y, xq @ wq.T + bq, rtol=1e-5, atol=1e-5)
    other = bb.DenseAffineQuantize([4])
    other.loads(layer.dumps())
    assert other.dumps() == layer.dumps()

    dense = bb.BinaryDenseAffine([5], name='bda')
    y = dense.forward(bb.FrameBuffer.from_numpy(x)).to_numpy()
    assert set(np.unique(y)) <= {-1.0, 1.0}
    assert np.asarray(dense.W()).shape == (5, 10) and np.asarray(dense.gamma()).shape == (5,)
    dense.backward(bb.FrameBuffer.from_numpy(np.ones_like(y)))
    assert np.abs(np.asarray(dense.dW())).sum() > 0
    bit = bb.BinaryDenseAffine([5], bin_dtype=bb.DType.BIT)
    assert set(np.unique(bit.forward(bb.FrameBuffer.from_numpy(x)).to_numpy())) <= {0.0, 1.0}
    # Layers saved before their input shape is known load back.
    for fresh in [bb.DenseAffine([3]), bb.BatchNormalization(), bb.BinaryDenseAffine([3])]:
        data = fresh.dumps()
        fresh.loads(data)
        assert fresh.dumps() == data


def test_binarybrain4_helper_functions(tmp_path):
    import io
    assert bb.int_from_bytes(bb.int_to_bytes(7) + b'r') == (b'r', 7)
    assert bb.bool_from_bytes(bb.bool_to_bytes(True)) == (b'', True)
    assert bb.string_from_bytes(bb.string_to_bytes('abc')) == (b'', 'abc')
    data = bb.DenseAffine([3]).dumps()
    rest, name = bb.load_object_header(data)
    assert name == 'DenseAffine_fp32' and data.endswith(rest)
    assert data.startswith(bb.dump_object_header('DenseAffine_fp32'))
    assert bb.dtype_to_name(bb.DType.BIT) == 'bit' and bb.dtype_from_name('fp32') == int(bb.DType.FP32)
    assert bb.dtype_bb_to_numpy(bb.dtype_numpy_to_bb(np.int16)) == np.int16
    assert int(bb.Border.WRAP) == 4

    lut = bb.AverageLut([2], input_shape=[12])
    assert isinstance(lut, bb.SparseModel) and isinstance(lut, bb.Model) and isinstance(lut, bb.Object)
    assert not isinstance(bb.ReLU(), bb.SparseModel)
    assert isinstance(bb.OptimizerSgd(), bb.Object)
    f = io.StringIO()
    bb.dump_hls_lut_node(f, 'net', lut, 0)
    assert 'inline ap_uint<1> net_lut_0(' in f.getvalue()

    net = bb.Sequential([bb.DenseAffine([4]), bb.Sequential([bb.ReLU(), lut])])
    assert [type(m).__name__ for m in bb.get_model_list(net, flatten=True)] == \
        ['DenseAffine', 'ReLU', 'AverageLut']
    assert bb.get_model_list(net) == [net]

    for d in ['20260101_000000', '20260102_000000', '20260103_000000', 'keep']:
        (tmp_path / d).mkdir()
    (tmp_path / '20260103_000000' / 'a.bb_net').write_bytes(b'1')
    assert bb.get_load_networks_path(str(tmp_path)).endswith('20260103_000000')
    bb.remove_backups(str(tmp_path), keeps=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['20260102_000000', '20260103_000000', 'keep']
    assert bb.copy_network_files(str(tmp_path), 'copy', '20260103_000000', verbose=0)
    assert (tmp_path / 'copy' / 'a.bb_net').read_bytes() == b'1'
    assert bb.get_device_allocated_memory_size() >= 0
    bb.garbage_collect_device_memory()


def test_binarybrain4_constructor_arguments():
    x = (np.random.default_rng(7).random((8, 12)) > 0.5).astype(np.float32)
    b2r = bb.BinaryToReal(frame_integration_size=2, depth_integration_size=3, input_shape=[12])
    assert b2r.get_output_shape() == [4]
    y = b2r.forward(bb.FrameBuffer.from_numpy(x)).to_numpy()
    expected = x.reshape(4, 2, 3, 4).mean(axis=(1, 2))
    np.testing.assert_allclose(y, expected, atol=1e-6)
    assert bb.BinaryToReal(output_shape=[4]).set_input_shape([12]) == [4]

    lut = bb.AverageLut([2], binarize=False, binarize_input=True, input_shape=[12])
    conn = np.array(lut.get_connection_list())
    np.testing.assert_allclose(lut.forward(bb.FrameBuffer.from_numpy(x * 0.8)).to_numpy(),
                               (x[:, conn] * 0.8 > 0.5).mean(axis=2), atol=1e-6)
    for layer in [bb.Binarize(input_shape=[3]), bb.HardTanh(input_shape=[3]),
                  bb.Sigmoid(input_shape=[3]), bb.Softmax(input_shape=[3]),
                  bb.MaxPooling(input_shape=[1, 4, 4]), bb.RealToBinary(input_shape=[3])]:
        assert layer.get_input_shape() in ([3], [1, 4, 4])
    conv = bb.Convolution2d(sub_layer=bb.DenseAffine([2]), filter_size=(3, 3))
    assert conv.set_input_shape([1, 5, 5]) == [2, 3, 3]
    fb = bb.FrameBuffer(4, [3], bb.DType.BIT)
    assert fb.node_shape == [3]


def test_binarybrain4_layer_methods(tmp_path):
    rng = np.random.default_rng(3)
    layer = bb.DenseAffine([3], input_shape=[2])
    layer.dump(str(tmp_path / "dense.bin"))
    other = bb.DenseAffine([3])
    other.load(str(tmp_path / "dense.bin"))
    assert other.dumps() == layer.dumps()
    assert layer.get_object_name() == "DenseAffine_fp32"
    assert not layer.is_named() and bb.ReLU(name="r").is_named()
    assert (layer.get_input_node_size(), layer.get_output_node_size()) == (2, 3)

    x = bb.FrameBuffer.from_numpy(rng.standard_normal((4, 2)).astype(np.float32))
    (y,) = layer.forward_multi([x])
    assert np.array_equal(y.numpy(), layer.forward(x).numpy())
    assert len(layer.backward_multi([y])) == 1
    assert layer.set_input_shape_multi([[2]]) == [[3]]

    # clear drops the forward data
    net = bb.Sequential([bb.DenseAffine([3]), bb.BatchNormalization(), bb.ReLU()])
    y = net.forward(x)
    net.clear()
    try:
        net.backward(y)
        raise AssertionError("backward after clear")
    except Exception as e:
        assert "forward" in str(e)

    a, b, c = bb.ReLU(), bb.Sigmoid(), bb.Binarize()
    seq = bb.Sequential([a, b])
    seq.append(c)
    seq.remove(b)
    assert [type(m) for m in seq] == [bb.ReLU, bb.Binarize]
    seq[0] = bb.HardTanh()
    assert type(seq[0]) is bb.HardTanh
    seq.set_model_list([a])
    assert len(seq) == 1

    sub = bb.Sequential([bb.DenseAffine([4])])
    conv = bb.Convolution2d(sub, (3, 3))
    assert conv.get_sub_layer() is sub and conv.get_model_list() == [sub]

    lut = bb.AverageLut([4], input_shape=[8])
    lut.set_connection_list([[0, 1, 2, 3, 4, 5]] * 4)
    lut.set_node_connection_index(1, 0, 7)
    assert lut.get_node_connection_index(1, 0) == 7
    assert lut.get_node_connection_index(2, 5) == 5

    bn = bb.BatchNormalization()
    data = rng.standard_normal((16, 3)).astype(np.float32)
    bn.forward(bb.FrameBuffer.from_numpy(data))
    assert np.allclose(bn.mean(), data.mean(axis=0), atol=1e-6)
    assert np.allclose(bn.rstd(), 1 / np.sqrt(data.var(axis=0) + 1e-7), rtol=1e-4)
    dl = bb.DifferentiableLut([4], input_shape=[8])
    assert abs(dl.get_gamma() - 0.3) < 1e-7 and dl.get_beta() == 0.5
    assert dl.get_mean().shape == (4,) and dl.get_var().shape == (4,)

    variables = bb.Variables()
    variables.append(bb.DenseAffine([3], input_shape=[2]).get_parameters())
    variables.append(bb.DenseAffine([2], input_shape=[3]).get_parameters())
    assert len(variables) == 4 and variables[0].numpy().shape == (6,)


def test_binarybrain4_tensor_and_frame_buffer_methods(tmp_path):
    rng = np.random.default_rng(4)
    data = rng.standard_normal((9, 5)).astype(np.float32)
    t = bb.Tensor.from_numpy(data)
    assert t.get_shape() == [9, 5] and t.get_type() == bb.DType.FP32
    assert not t.isnan() and t.min() == data.min() and t.max() == data.max()
    assert abs(t.var() - data.astype(np.float64).var()) < 1e-6
    assert np.allclose((2 * t - 1).numpy(), 2 * data - 1)
    assert np.allclose((1 / t).numpy(), 1 / data)
    t += 1
    assert np.allclose(t.numpy(), data + 1)
    t.clamp_inplace(0.0, 1.0)
    assert t.max() <= 1.0 and t.min() >= 0.0
    t.set_numpy(data)
    assert np.array_equal(t.numpy(), data)

    def quantize(v, bits, scale, offset):
        s = np.float32(scale if scale > 0 else 1 / (1 << (bits - 1)))
        lo = np.float32(-(1 << (bits - 1)) - offset) * s
        hi = np.float32((1 << (bits - 1)) - 1 - offset) * s
        c = np.minimum(np.maximum(v, lo), hi)
        return np.floor(c / s + np.float32(0.5)).astype(np.float32) * s

    for args in [(8, 0.0, 0), (4, 0.25, 2)]:
        assert np.array_equal(t.quantize(*args).numpy(), quantize(data, *args))
        fb = bb.FrameBuffer.from_numpy(data)
        assert np.array_equal(fb.quantize(*args).numpy(), quantize(data, *args))

    other = bb.Tensor([1])
    assert other.loads(t.dumps()) == b""
    assert np.array_equal(other.numpy(), data)
    t.dump(str(tmp_path / "t.bin"))
    other.load(str(tmp_path / "t.bin"))
    assert other.get_object_name() == "Tensor"

    fb = bb.FrameBuffer.from_numpy(data)
    assert (fb.get_frame_size(), fb.get_node_size(), fb.get_node_shape()) == (9, 5, [5])
    assert fb.get_frame_stride() == 64 and fb.get_type() == bb.DType.FP32
    loaded = bb.FrameBuffer(1, [1])
    loaded.loads(fb.dumps())
    assert np.array_equal(loaded.numpy(), data)
    assert loaded.get_object_name() == "FrameBuffer"

    bits = rng.random((300, 4)) > 0.5
    fb = bb.FrameBuffer.from_numpy(bits.astype(np.float32)).astype(bb.DType.BIT)
    packed = fb.numpy()
    assert packed.shape == (64, 4) and packed.dtype == np.uint8
    assert np.array_equal(np.unpackbits(packed, axis=0, bitorder="little")[:300], bits)
    loaded.loads(fb.dumps())
    assert loaded.get_type() == bb.DType.BIT and np.array_equal(loaded.to_numpy(), bits)

    zeros = bb.FrameBuffer.zeros(3, [2], bb.DType.FP64)
    assert zeros.numpy().dtype == np.float64 and not zeros.numpy().any()
    assert bb.FrameBuffer.zeros_like(fb, dtype=bb.DType.FP32).get_node_shape() == [4]


def test_binarybrain4_object_dumps_of_losses_and_optimizers():
    header = lambda name: b"BB_OBJ" + (1).to_bytes(8, "little") + len(name).to_bytes(8, "little") + name.encode()
    loss = bb.LossSoftmaxCrossEntropy()
    assert loss.dumps() == header("LossSoftmaxCrossEntropy_fp32") + bytes(8)
    assert loss.loads(loss.dumps() + b"x") == b"x"
    metrics = bb.MetricsCategoricalAccuracy()
    assert metrics.get_object_name() == "MetricsCategoricalAccuracy_fp32"

    net = bb.Sequential([bb.DenseAffine([3])])
    net.set_input_shape([2])
    adam = bb.OptimizerAdam(learning_rate=0.01)
    adam.set_variables(net.get_parameters(), net.get_gradients())
    for _ in range(3):
        adam.update()
    restored = bb.OptimizerAdam()
    restored.loads(adam.dumps())
    assert restored.dumps() == adam.dumps() and abs(restored.learning_rate - 0.01) < 1e-9
    sgd = bb.OptimizerSgd(learning_rate=0.5)
    assert sgd.dumps() == header("OptimizerSgd_fp32") + (1).to_bytes(8, "little") + bytes(8) + np.float32(0.5).tobytes()


def test_layer_reused_in_one_step_backpropagates_each_forward():
    # A layer used twice in one step (an unrolled recurrent network): each
    # backward uses the data of its own forward (BinaryBrain4 forward stack).
    rng = np.random.default_rng(3)
    x1 = rng.standard_normal((4, 3)).astype(np.float32)
    x2 = rng.standard_normal((4, 3)).astype(np.float32)
    dy = np.ones((4, 3), np.float32)
    layer = bb.Sigmoid()
    layer.forward(bb.FrameBuffer.from_numpy(x1))
    layer.forward(bb.FrameBuffer.from_numpy(x2))
    dx2 = layer.backward(bb.FrameBuffer.from_numpy(dy)).numpy()
    dx1 = layer.backward(bb.FrameBuffer.from_numpy(dy)).numpy()
    sigmoid_grad = lambda x: (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x)))
    assert np.allclose(dx1, sigmoid_grad(x1), atol=1e-6)
    assert np.allclose(dx2, sigmoid_grad(x2), atol=1e-6)
    try:
        layer.backward(bb.FrameBuffer.from_numpy(dy))
        raise AssertionError("backward without forward")
    except ValueError:
        pass

    # Parameter gradients of the shared layer add up.
    def lut():
        return bb.DifferentiableLut([8], seed=1)

    xs = [(rng.random((32, 24)) > 0.5).astype(np.float32) for _ in range(2)]
    dys = [rng.standard_normal((32, 8)).astype(np.float32) for _ in range(2)]
    shared = lut()
    for x in xs:
        shared.forward(bb.FrameBuffer.from_numpy(x))
    dxs = [shared.backward(bb.FrameBuffer.from_numpy(d)).numpy() for d in reversed(dys)][::-1]
    expected_dw = 0
    for i, (x, d) in enumerate(zip(xs, dys)):
        single = lut()
        for x_before in xs[:i]:
            single.forward(bb.FrameBuffer.from_numpy(x_before))
        single.clear()
        single.forward(bb.FrameBuffer.from_numpy(x))
        assert np.allclose(single.backward(bb.FrameBuffer.from_numpy(d)).numpy(), dxs[i], atol=1e-5)
        expected_dw = expected_dw + single.dW()
    assert np.allclose(shared.dW(), expected_dw, atol=1e-4)


def test_same_buffer_as_both_operands():
    # Both operands may be one buffer (`a + a`, `loss(y, y)`): they used to
    # wait on their own lock forever on the GPU.
    x = np.random.default_rng(5).random((4, 3)).astype(np.float32)
    devices = [True] + ([False] if bb.is_device_available() else [])
    for host_only in devices:
        a = bb.FrameBuffer.from_numpy(x, host_only=host_only)
        assert np.allclose((a + a).to_numpy(), 2 * x)
        assert np.allclose((a - a).to_numpy(), 0)
        assert np.allclose((a * a).to_numpy(), x * x)
        assert np.allclose(a.add(a).to_numpy(), 2 * x)
        assert np.allclose(bb.LossMeanSquaredError().calculate(a, a).to_numpy(), 0)
        for loss in [bb.LossSoftmaxCrossEntropy(), bb.LossSigmoidCrossEntropy(),
                     bb.LossBinaryCrossEntropy(), bb.LossCrossEntropy()]:
            loss.calculate(a, a)
        for metrics in [bb.MetricsCategoricalAccuracy(), bb.MetricsMeanSquaredError(),
                        bb.MetricsBinaryCategoricalAccuracy()]:
            metrics.calculate(a, a)
