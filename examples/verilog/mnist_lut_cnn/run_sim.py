# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""RTL simulation of the MNIST LUT-Network CNN, checked against BinaryBrain5.

The convolution blocks use the jelly library (the ``jelly`` git submodule:
``git submodule update --init``). First write the Verilog, a test image and
BinaryBrain5's expected outputs into this directory::

    python examples/mnist_lut_cnn.py --data-path ../data \\
        --verilog examples/verilog/mnist_lut_cnn/MnistLutCnn.v \\
        --rtl-input examples/verilog/mnist_lut_cnn/cnn_input.txt \\
        --rtl-expect examples/verilog/mnist_lut_cnn/cnn_expect.txt

then simulate (Verilator, Icarus Verilog or Vivado xsim)::

    python examples/verilog/mnist_lut_cnn/run_sim.py --simulator verilator

The test image is 4x4 MNIST test digits (112x112). The output frame (28x28,
10 class bits per pixel) is compared with ``cnn_expect.txt`` at every pixel
whose 28x28 window lies inside the image; the script fails unless all are
equal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rtl_sim import COMMON_DIR, SIMULATORS, available_simulators, simulate  # noqa: E402

JELLY = HERE.parent.parent.parent / "jelly" / "rtl" / "v1"
JELLY_DIRS = [JELLY / d for d in ("library", "image", "video", "math", "bus", "model")]


def compare(expect_file: Path, output_file: Path) -> tuple[int, int, int]:
    """(equal, compared, pixels): pixels with an ``x`` expectation are skipped."""
    with open(expect_file) as f:
        expect = [line.strip() for line in f]
    with open(output_file) as f:
        output = [line.strip() for line in f]
    pairs = [(e, o) for e, o in zip(expect, output) if "x" not in e]
    return sum(e == o for e, o in pairs), len(pairs), len(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulator", choices=SIMULATORS, default=None,
                        help="default: the first found of " + ", ".join(SIMULATORS))
    parser.add_argument("--work-dir", default=str(HERE),
                        help="directory with MnistLutCnn.v, cnn_input.txt and cnn_expect.txt "
                             "(default: this directory)")
    parser.add_argument("--image-size", type=int, default=112)
    args = parser.parse_args()

    simulator = args.simulator or (available_simulators() or [None])[0]
    if simulator is None:
        print("no simulator found (verilator, iverilog or xvlog on PATH)")
        return 1
    if not (JELLY / "image" / "jelly_img_blk_buffer.v").exists():
        print(f"{JELLY} not found: run 'git submodule update --init'")
        return 1
    work = Path(args.work_dir).resolve()
    for name in ("MnistLutCnn.v", "cnn_input.txt"):
        if not (work / name).exists():
            print(f"{work / name} not found: run mnist_lut_cnn.py first")
            return 1

    print(f"simulator : {simulator}")
    output = simulate(simulator, "tb_mnist_lut_cnn",
                      [HERE / "tb_mnist_lut_cnn.v", work / "MnistLutCnn.v"], work,
                      library_dirs=[COMMON_DIR, *JELLY_DIRS],
                      defines={"IMG_X_NUM": args.image_size, "IMG_Y_NUM": args.image_size})
    lines = [line for line in output.splitlines() if "output =" in line or "timeout" in line]
    print("\n".join(lines))
    if not any("output =" in line for line in lines):
        print("the simulation did not finish")
        return 1

    expect = work / "cnn_expect.txt"
    if not expect.exists():
        print(f"{expect} not found: outputs not compared")
        return 0
    equal, compared, pixels = compare(expect, work / "rtl_output.txt")
    print(f"match with BinaryBrain5 : {equal}/{compared} (of {pixels} output pixels)")
    return 0 if equal == compared > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
