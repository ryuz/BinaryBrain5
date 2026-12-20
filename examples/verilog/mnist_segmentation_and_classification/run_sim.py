# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""RTL simulation of the MNIST segmentation and classification, checked against BinaryBrain5.

The LUT layers use the jelly library (the ``jelly`` git submodule:
``git submodule update --init``). First train with every layer converted to
LUT (the default ``--lut-layers``) and write the Verilog, a test image and
BinaryBrain5's expected outputs into this directory::

    python examples/mnist_segmentation_and_classification.py --data-path ../data \\
        --verilog examples/verilog/mnist_segmentation_and_classification/MnistSegCls.v \\
        --rtl-input examples/verilog/mnist_segmentation_and_classification/segcls_input.txt \\
        --rtl-expect examples/verilog/mnist_segmentation_and_classification/segcls_expect.txt

then simulate::

    python examples/verilog/mnist_segmentation_and_classification/run_sim.py

The test image is the first test source (84x84). The output frame (84x84,
the segmentation bit and 10 class bits per pixel) is compared with
``segcls_expect.txt`` at every pixel whose window lies inside the image; the
script fails unless all are equal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rtl_sim import (COMMON_DIR, JELLY_DIR, JELLY_DIRS, SIMULATORS,  # noqa: E402
                     available_simulators, compare_pixels, jelly_found, simulate)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulator", choices=SIMULATORS, default=None,
                        help="default: the first found of " + ", ".join(SIMULATORS))
    parser.add_argument("--work-dir", default=str(HERE),
                        help="directory with MnistSegCls.v, segcls_input.txt and "
                             "segcls_expect.txt "
                             "(default: this directory)")
    parser.add_argument("--image-size", type=int, default=84)
    args = parser.parse_args()

    simulator = args.simulator or (available_simulators() or [None])[0]
    if simulator is None:
        print("no simulator found (verilator, iverilog or xvlog on PATH)")
        return 1
    if not jelly_found():
        print(f"{JELLY_DIR} not found: run 'git submodule update --init'")
        return 1
    work = Path(args.work_dir).resolve()
    for name in ("MnistSegCls.v", "segcls_input.txt"):
        if not (work / name).exists():
            print(f"{work / name} not found: run the segmentation sample first")
            return 1

    print(f"simulator : {simulator}")
    output = simulate(simulator, "tb_mnist_segmentation_and_classification",
                      [HERE / "tb_mnist_segmentation_and_classification.v", work / "MnistSegCls.v"], work,
                      library_dirs=[COMMON_DIR, *JELLY_DIRS],
                      defines={"IMG_X_NUM": args.image_size, "IMG_Y_NUM": args.image_size})
    lines = [line for line in output.splitlines() if "output =" in line or "timeout" in line]
    print("\n".join(lines))
    if not any("output =" in line for line in lines):
        print("the simulation did not finish")
        return 1

    expect = work / "segcls_expect.txt"
    if not expect.exists():
        print(f"{expect} not found: outputs not compared")
        return 0
    equal, compared, pixels = compare_pixels(expect, work / "rtl_output.txt")
    print(f"match with BinaryBrain5 : {equal}/{compared} (of {pixels} output pixels)")
    return 0 if equal == compared > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
