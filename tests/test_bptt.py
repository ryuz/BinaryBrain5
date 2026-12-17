# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""Backpropagation through time (BPTT) with layers reused in one step.

A small Elman RNN is unrolled over several steps and reuses the same layers
at every step; its backward runs in reverse order (each layer pops the data
of its own forward). The gradients are compared with PyTorch autograd, and a
delayed-echo task checks that the gradient through the hidden state makes the
network learn something that needs memory. Needs PyTorch; skipped without it.
"""

import numpy as np

import binarybrain5 as bb

try:
    import torch
except ImportError:
    torch = None


def _skip_without_torch():
    if torch is not None:
        return False
    try:
        import pytest
    except ImportError:
        print("skipped: PyTorch is not installed")
        return True
    pytest.skip("PyTorch is not installed")


def _devices():
    devices = [True]
    if bb.is_device_available():
        devices.append(False)
    return devices


def fb(values):
    return bb.FrameBuffer.from_numpy(np.asarray(values, dtype=np.float32))


class Rnn:
    """h_t = act(BN(W [x_t, h_{t-1}] + b)), y_t = Wo h_t + bo."""

    def __init__(self, n_in, n_hidden, n_out, act="sigmoid", bn=False, seed=1):
        self.n_hidden = n_hidden
        self.cat = bb.Concatenate()
        self.rnn = bb.DenseAffine(
            [n_hidden], input_shape=[n_in + n_hidden], initialize_std=0.5, seed=seed
        )
        self.bn = bb.BatchNormalization(input_shape=[n_hidden]) if bn else None
        self.act = bb.Sigmoid() if act == "sigmoid" else bb.Binarize()
        self.out = bb.DenseAffine(
            [n_out], input_shape=[n_hidden], initialize_std=0.5, seed=seed + 1
        )
        layers = [self.rnn] + ([self.bn] if bn else []) + [self.out]
        self.net = bb.Sequential(layers)

    def forward(self, xs, train=True):
        h = fb(np.zeros((xs[0].shape[0], self.n_hidden)))
        ys = []
        for x in xs:
            a = self.rnn.forward(self.cat([fb(x), h]), train)
            if self.bn is not None:
                a = self.bn.forward(a, train)
            h = self.act.forward(a, train)
            ys.append(self.out.forward(h, train).numpy())
        return ys

    def backward(self, dys, bptt=True):
        """Backward in reverse step order; with `bptt=False` the gradient
        through the hidden state is cut (each step learns on its own)."""
        dh = np.zeros((dys[0].shape[0], self.n_hidden), np.float32)
        dxs = []
        for dy in reversed(dys):
            g = self.out.backward(fb(dy)).numpy()
            if bptt:
                g = g + dh
            g = self.act.backward(fb(g))
            if self.bn is not None:
                g = self.bn.backward(g)
            dx, dh_buf = self.cat.backward(self.rnn.backward(g))
            dh = dh_buf.numpy()
            dxs.append(dx.numpy())
        return dxs[::-1]


def _torch_gradients(model, xs, dys):
    """The same network in float64 PyTorch; loss = sum_t <y_t, dy_t>."""

    class Binarize(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

        @staticmethod
        def backward(ctx, dy):
            (x,) = ctx.saved_tensors
            return dy * (x.abs() < 1).to(dy.dtype)

    def param(a):
        return torch.tensor(np.asarray(a), dtype=torch.float64, requires_grad=True)

    W, b = param(model.rnn.W()), param(model.rnn.b())
    Wo, bo = param(model.out.W()), param(model.out.b())
    if model.bn is not None:
        gamma, beta = param(np.ones(model.n_hidden)), param(np.zeros(model.n_hidden))
    xts = [param(x) for x in xs]
    h = torch.zeros(xs[0].shape[0], model.n_hidden, dtype=torch.float64)
    total = 0
    for x, dy in zip(xts, dys):
        a = torch.cat([x, h], 1) @ W.T + b
        if model.bn is not None:
            var = a.var(0, unbiased=False)
            a = (a - a.mean(0)) / torch.sqrt(var + 1e-7) * gamma + beta
        h = torch.sigmoid(a) if isinstance(model.act, bb.Sigmoid) else Binarize.apply(a)
        y = h @ Wo.T + bo
        total = total + (y * torch.tensor(dy, dtype=torch.float64)).sum()
    total.backward()
    grads = {
        "rnn.dW": W.grad,
        "rnn.db": b.grad,
        "out.dW": Wo.grad,
        "out.db": bo.grad,
        "dx": torch.stack([x.grad for x in xts]),
    }
    if model.bn is not None:
        grads["bn.dgamma"], grads["bn.dbeta"] = gamma.grad, beta.grad
    return {k: v.numpy() for k, v in grads.items()}


def test_bptt_gradients_match_pytorch():
    if _skip_without_torch():
        return
    try:
        for host_only in _devices():
            bb.set_host_only(host_only)
            for act in ["sigmoid", "binarize"]:
                for bn in [False, True]:
                    rng = np.random.default_rng(0)
                    steps, frames = 6, 16
                    model = Rnn(3, 8, 2, act=act, bn=bn)
                    xs = [rng.standard_normal((frames, 3)).astype(np.float32) for _ in range(steps)]
                    dys = [rng.standard_normal((frames, 2)).astype(np.float32) for _ in range(steps)]
                    model.forward(xs)
                    dxs = model.backward(dys)
                    got = {
                        "rnn.dW": model.rnn.dW(),
                        "rnn.db": model.rnn.db(),
                        "out.dW": model.out.dW(),
                        "out.db": model.out.db(),
                        "dx": np.stack(dxs),
                    }
                    if bn:
                        got["bn.dgamma"], got["bn.dbeta"] = model.bn.dgamma(), model.bn.dbeta()
                    case = f"host_only={host_only} act={act} bn={bn}"
                    for key, expected in _torch_gradients(model, xs, dys).items():
                        actual = np.asarray(got[key]).reshape(expected.shape)
                        # The bias before BN has a zero gradient: floor the scale.
                        scale = max(np.max(np.abs(expected)), 1e-2)
                        err = np.max(np.abs(actual - expected)) / scale
                        assert err < 5e-4, f"{case} {key}: relative error {err}"
                    # Every forward was popped: one more backward fails.
                    try:
                        model.rnn.backward(fb(np.zeros((frames, 8))))
                        raise AssertionError(f"{case}: forward stack not empty")
                    except ValueError:
                        pass
    finally:
        bb.set_host_only(False)


def _mipmap_network():
    """The example's IIR mipmap network, importable from ``examples/``."""
    import os
    import sys

    examples = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    import mnist_iir_segmentation

    return mnist_iir_segmentation.MipmapNetwork


def _torch_mipmap_gradients(net, affines, act, x, dys):
    """The mipmap network in float64 PyTorch (the convolutions are 3x3
    DenseAffine with zero padding, followed by Sigmoid when `act` is
    "sigmoid"); loss = sum_i <y_i, dy_i>."""
    import torch.nn.functional as F

    def param(a):
        return torch.tensor(np.asarray(a), dtype=torch.float64, requires_grad=True)

    weights = {}
    for name, affine in affines.items():
        W = affine.W()
        out_ch, in_size = W.shape
        weights[name] = (param(W.reshape(out_ch, in_size // 9, 3, 3)), param(affine.b()))

    def conv_block(prefix, x):
        for blk in ("_blk0", "_blk1"):
            W, b = weights[prefix + blk]
            x = F.conv2d(x, W, b, padding=1)
            if act == "sigmoid":
                x = torch.sigmoid(x)
        return x

    def scaled(prefix, top, x0, x1, u):
        x = torch.cat([x0, F.interpolate(x1, scale_factor=2, mode="nearest")], 1)
        x = conv_block(prefix + "_cnv0", x)
        v = F.max_pool2d(x, 2)
        if not top:
            x = torch.cat([u, x], 1)
        return conv_block(prefix + "_cnv1", x), v

    xt = param(x)
    frames = x.shape[0]
    mipmap = [torch.zeros([frames] + net.level_shape(i), dtype=torch.float64)
              for i in range(net.depth + 1)]
    total = 0
    for i in range(net.loops):
        y, v = scaled("m", True, xt, mipmap[0], None)
        if i < net.loops - 1:
            for j in range(net.depth):
                mipmap[j], v = scaled("s", False, mipmap[j], mipmap[j + 1], v)
        total = total + (y * torch.tensor(dys[i], dtype=torch.float64)).sum()
    total.backward()
    grads = {}
    for name, (W, b) in weights.items():
        grads[name + ".dW"] = W.grad.reshape(W.shape[0], -1).numpy()
        grads[name + ".db"] = b.grad.numpy()
    grads["dx"] = xt.grad.numpy()
    return grads


def test_iir_mipmap_network_gradients_match_pytorch():
    # The IIR segmentation example: m_net / s_net are reused in every loop
    # and s_net on two image sizes. Its backward matches autograd; the
    # BinaryBrain4 notebook's backward (level 0 gradient overwritten) does
    # not. The dropped gradient goes through many Sigmoid layers, so it is
    # checked with linear convolutions, where it is not attenuated.
    if _skip_without_torch():
        return
    MipmapNetwork = _mipmap_network()
    try:
        for host_only, act in [(h, a) for h in _devices() for a in ["sigmoid", "linear"]]:
            bb.set_host_only(host_only)
            errors = {}
            for ver4_backward in [False, True]:
                affines = {}

                def make_conv(out_ch, name):
                    affine = bb.DenseAffine([out_ch, 1, 1], initialize_std=0.5,
                                            seed=len(affines) + 1)
                    affines[name] = affine
                    layers = [affine, bb.Sigmoid()] if act == "sigmoid" else [affine]
                    return bb.Convolution2d(bb.Sequential(layers), (3, 3),
                                            padding="same", border_mode="constant")

                net = MipmapNetwork(loops=3, depth=2, ch=3, make_conv=make_conv,
                                    frame_modulation_size=None, bin_dtype=bb.DType.FP32,
                                    ver4_backward=ver4_backward)
                net.set_input_shape([1, 16, 16])
                rng = np.random.default_rng(0)
                x = rng.random((4, 1, 16, 16)).astype(np.float32)
                ys = net.forward(fb(x), train=True)
                dys = [rng.standard_normal(y.numpy().shape).astype(np.float32) for y in ys]
                dx = net.backward([fb(d) for d in dys]).numpy()
                expected = _torch_mipmap_gradients(net, affines, act, x, dys)
                worst = 0.0
                for key, ref in expected.items():
                    if key == "dx":
                        actual = dx
                    else:
                        name, grad = key.rsplit(".", 1)
                        actual = getattr(affines[name], grad)()
                    actual = np.asarray(actual).reshape(ref.shape)
                    scale = max(np.max(np.abs(ref)), 1e-2)
                    worst = max(worst, np.max(np.abs(actual - ref)) / scale)
                errors[ver4_backward] = worst
            case = f"host_only={host_only} act={act}"
            assert errors[False] < 1e-4, f"{case}: relative error {errors[False]}"
            if act == "linear":
                assert errors[True] > 1e-2, f"{case}: the notebook backward should differ"
    finally:
        bb.set_host_only(False)


def _train_echo(act, bptt, delay=2, steps=10, frames=64, iters=600, seed=0):
    """Learn y_t = x_{t-delay} for random +-1 inputs; returns test accuracy."""
    rng = np.random.default_rng(seed)
    model = Rnn(1, 16, 1, act=act, seed=seed + 1)
    optimizer = bb.OptimizerAdam(learning_rate=0.01)
    optimizer.set_variables(model.net.get_parameters(), model.net.get_gradients())

    def batch():
        return [np.where(rng.random((frames, 1)) > 0.5, 1.0, -1.0).astype(np.float32) for _ in range(steps)]

    for _ in range(iters):
        xs = batch()
        ys = model.forward(xs)
        dys = []
        for t, y in enumerate(ys):
            if t < delay:
                dys.append(np.zeros_like(y))
            else:
                # Sigmoid cross entropy on the logit y_t.
                p = 1 / (1 + np.exp(-y))
                dys.append(((p - (xs[t - delay] > 0)) / frames).astype(np.float32))
        model.backward(dys, bptt=bptt)
        optimizer.update()

    xs = batch()
    ys = model.forward(xs, train=False)
    return np.mean([np.mean((ys[t] > 0) == (xs[t - delay] > 0)) for t in range(delay, steps)])


def test_bptt_learns_a_delayed_echo():
    # Needs no PyTorch. Recalling the input of two steps before needs memory:
    # learned with the gradient through time, near chance without it.
    try:
        for host_only in _devices():
            bb.set_host_only(host_only)
            for act in ["sigmoid", "binarize"]:
                full = _train_echo(act, bptt=True)
                cut = _train_echo(act, bptt=False)
                case = f"host_only={host_only} act={act}"
                assert full > 0.95, f"{case}: BPTT accuracy {full}"
                assert cut < 0.75, f"{case}: accuracy without BPTT {cut}"
    finally:
        bb.set_host_only(False)


if __name__ == "__main__":
    test_bptt_gradients_match_pytorch()
    test_iir_mipmap_network_gradients_match_pytorch()
    test_bptt_learns_a_delayed_echo()
    print("ok")
