# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

# Generates BinaryBrain4 reference data for the BinaryBrain5 Rust tests.
import binarybrain as bb4, numpy as np, os
out = '/home/ryuji/git-work/BinaryBrainAi2/BinaryBrain5/tests/data'
rng = np.random.default_rng(1)
BIT = bb4.DType.BIT
net = bb4.Sequential([
    bb4.DifferentiableLut([12]),
    bb4.DifferentiableLut([6], N=4),
    bb4.DifferentiableLut([2]),
])
net.set_input_shape([16])
loss = bb4.LossSoftmaxCrossEntropy(); opt = bb4.OptimizerAdam()
opt.set_variables(net.get_parameters(), net.get_gradients())
for _ in range(20):
    x = (rng.random((64, 16)) > 0.5).astype(np.float32)
    t = np.identity(2, dtype=np.float32)[rng.integers(0, 2, 64)]
    y = net.forward(bb4.FrameBuffer.from_numpy(x), train=True)
    net.backward(loss.calculate(y, bb4.FrameBuffer.from_numpy(t)))
    opt.update()
x = (rng.random((16, 16)) > 0.5).astype(np.float32)
y = net.forward(bb4.FrameBuffer.from_numpy(x), train=False).numpy()   # clears the clamp flag
open(f'{out}/v4_lut_net.bb_net', 'wb').write(net.dumps())
open(f'{out}/v4_lut_net.v', 'w').write(bb4.make_verilog_lut_layers('LutNet', net))
open(f'{out}/v4_lut_net_rtl.v', 'w').write(bb4.make_verilog_lut_layers('LutNet', net, device='RTL'))
with open(f'{out}/v4_lut_net_io.txt', 'w') as f:
    for xi, yi in zip(x, y):
        f.write(''.join(str(int(v)) for v in xi) + ' ' + ''.join(str(int(v)) for v in yi) + '\n')
blut = bb4.BinaryLut.from_sparse_model(net[0])
open(f'{out}/v4_binary_lut.bb_net', 'wb').write(blut.dumps())
print(os.listdir(out), y[:3])
