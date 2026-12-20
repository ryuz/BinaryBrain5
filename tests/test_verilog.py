# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""RTL simulation of exported Verilog against BinaryBrain5's inference.

A small LUT network with the MNIST sample's interface (784 inputs, 10
outputs) is exported with the sample's functions and run on the sample's
testbench (examples/verilog/mnist_lut_simple) on every simulator found on
PATH (Verilator, Icarus Verilog, Vivado xsim); each image's output bits must
equal the BinaryLut inference. Simulators that are not installed are skipped.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

import binarybrain5 as bb

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(EXAMPLES / "verilog"))

from mnist_differentiable_lut_simple import write_rtl_expect  # noqa: E402
from rtl_sim import available_simulators, compare_lines, simulate  # noqa: E402

IMAGES = 32


def _export(work: Path, device: str) -> None:
    rng = np.random.default_rng(1)
    net = bb.Sequential([
        bb.RealToBinary(frame_modulation_size=1),
        bb.DifferentiableLut([6 * 10], seed=1),
        bb.DifferentiableLut([10], seed=2),
        bb.BinaryToReal(frame_integration_size=1),
    ])
    net.set_input_shape([1, 28, 28])
    # random tables (the initial W are all near 0.5 and give constant
    # outputs), then BN statistics of the inputs
    for layer in (net[1], net[2]):
        layer.set_W(rng.random(np.asarray(layer.W()).shape).astype(np.float32))
    for _ in range(40):
        x = bb.FrameBuffer.from_numpy(rng.random((64, 1, 28, 28), dtype=np.float32),
                                      host_only=True)
        net.forward(x, train=True)
        net.clear()
    images = rng.random((IMAGES, 1, 28, 28), dtype=np.float32)
    labels = rng.integers(0, 10, IMAGES)
    loader = [(images, labels)]
    with open(work / "MnistLutSimple.v", "w") as f:
        f.write("`timescale 1ns / 1ps\n\n")
        bb.dump_verilog_lut_layers(f, module_name="MnistLutSimple", net=net, device=device)
    with open(work / "mnist_test.txt", "w") as f:
        bb.dump_verilog_readmemb_image_classification(f, loader)
    write_rtl_expect(str(work / "mnist_test_expect.txt"), net, loader, host_only=True)


def test_exported_verilog_matches_binary_lut():
    simulators = available_simulators()
    if not simulators:
        print("skip: no Verilog simulator on PATH")
        return
    testbench = EXAMPLES / "verilog" / "mnist_lut_simple" / "tb_mnist_lut_simple.v"
    for device in ["", "RTL"]:  # LUT tables as wires / bb_lut instances
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _export(work, device)
            with open(work / "mnist_test_expect.txt") as f:
                assert len(set(f.read().split())) > 1, "degenerate network"
            for simulator in simulators:
                output = simulate(simulator, "tb_mnist_lut_simple",
                                  [testbench, work / "MnistLutSimple.v"], work,
                                  defines={"DATA_SIZE": IMAGES, "MEM_SIZE": IMAGES})
                assert "accuracy" in output, f"{simulator}: did not finish\n{output}"
                equal, compared = compare_lines(work / "mnist_test_expect.txt",
                                                work / "rtl_output.txt", IMAGES)
                assert equal == compared == IMAGES, (simulator, device, equal, compared)


if __name__ == "__main__":
    test_exported_verilog_matches_binary_lut()
    print("ok")
