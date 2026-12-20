# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""RTL simulation of the MNIST LUT-Network MLP, checked against BinaryBrain5.

First write the Verilog, the test data and BinaryBrain5's expected outputs
into this directory::

    python examples/mnist_differentiable_lut_simple.py --data-path ../data \\
        --verilog examples/verilog/mnist_lut_simple/MnistLutSimple.v \\
        --readmemb examples/verilog/mnist_lut_simple/mnist_test.txt \\
        --rtl-expect examples/verilog/mnist_lut_simple/mnist_test_expect.txt

then simulate (Verilator, Icarus Verilog or Vivado xsim)::

    python examples/verilog/mnist_lut_simple/run_sim.py --simulator verilator

The testbench prints the accuracy; this script also compares every image's
output bits with ``mnist_test_expect.txt`` and fails unless all are equal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rtl_sim import SIMULATORS, available_simulators, compare_lines, simulate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulator", choices=SIMULATORS, default=None,
                        help="default: the first found of " + ", ".join(SIMULATORS))
    parser.add_argument("--work-dir", default=str(HERE),
                        help="directory with MnistLutSimple.v, mnist_test.txt and "
                             "mnist_test_expect.txt (default: this directory)")
    parser.add_argument("--data-size", type=int, default=10000, help="images to simulate")
    parser.add_argument("--use-reg", type=int, choices=[0, 1], default=1,
                        help="1: pipeline registers (0 is very slow on iverilog)")
    args = parser.parse_args()

    simulator = args.simulator or (available_simulators() or [None])[0]
    if simulator is None:
        print("no simulator found (verilator, iverilog or xvlog on PATH)")
        return 1
    work = Path(args.work_dir).resolve()
    for name in ("MnistLutSimple.v", "mnist_test.txt"):
        if not (work / name).exists():
            print(f"{work / name} not found: run mnist_differentiable_lut_simple.py first")
            return 1

    print(f"simulator : {simulator}")
    output = simulate(simulator, "tb_mnist_lut_simple",
                      [HERE / "tb_mnist_lut_simple.v", work / "MnistLutSimple.v"], work,
                      defines={"DATA_SIZE": args.data_size, "USE_REG": args.use_reg})
    lines = [line for line in output.splitlines() if "accuracy" in line or "timeout" in line]
    print("\n".join(lines))
    if not any("accuracy" in line for line in lines):
        print("the simulation did not finish")
        return 1

    expect = work / "mnist_test_expect.txt"
    if not expect.exists():
        print(f"{expect} not found: outputs not compared")
        return 0
    equal, compared = compare_lines(expect, work / "rtl_output.txt", args.data_size)
    print(f"match with BinaryBrain5 : {equal}/{compared}")
    return 0 if equal == compared == args.data_size else 1


if __name__ == "__main__":
    sys.exit(main())
