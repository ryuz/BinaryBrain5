# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""Runs a Verilog testbench on Icarus Verilog, Verilator or Vivado xsim.

The testbenches of these samples are plain Verilog with their own clock, so
the three simulators run them the same way: compile the sources (modules not
given are searched in ``library_dirs``), then run with ``work_dir`` as the
working directory (the testbenches read and write files there).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Mapping

SIMULATORS = ("verilator", "iverilog", "xsim")

COMMON_DIR = Path(__file__).resolve().parent / "common"

# the jelly library (git submodule ``jelly``) used by the convolution modules
JELLY_DIR = Path(__file__).resolve().parent.parent.parent / "jelly" / "rtl" / "v1"
JELLY_DIRS = [JELLY_DIR / d for d in ("library", "image", "video", "math", "bus", "model")]


def jelly_found() -> bool:
    return (JELLY_DIR / "image" / "jelly_img_blk_buffer.v").exists()


def available_simulators() -> list[str]:
    """The simulators found on PATH, fastest first."""
    tools = {"verilator": "verilator", "iverilog": "iverilog", "xsim": "xvlog"}
    return [name for name in SIMULATORS if shutil.which(tools[name])]


def _run(cmd: list[str], cwd: Path, log: Path) -> str:
    result = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n" + result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed (exit {result.returncode}), see {log}:\n"
                           + result.stdout[-2000:])
    return result.stdout


def simulate(simulator: str, top: str, sources: Iterable[str | Path], work_dir: str | Path,
             library_dirs: Iterable[str | Path] = (COMMON_DIR,),
             defines: Mapping[str, object] | None = None) -> str:
    """Compiles and runs ``top``; returns the simulation output.

    Build files go to ``work_dir/build_<simulator>`` and the commands and
    their output to ``work_dir/<simulator>.log``.
    """
    work_dir = Path(work_dir).resolve()
    sources = [str(Path(s).resolve()) for s in sources]
    library_dirs = [str(Path(d).resolve()) for d in library_dirs]
    defines = dict(defines or {})
    build = work_dir / f"build_{simulator}"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    log = work_dir / f"{simulator}.log"
    log.unlink(missing_ok=True)

    if simulator == "iverilog":
        vvp = build / f"{top}.vvp"
        cmd = ["iverilog", "-g2012", "-o", str(vvp), "-s", top, "-Y", ".v"]
        cmd += [f"-D{k}={v}" for k, v in defines.items()]
        cmd += [arg for d in library_dirs for arg in ("-y", d)]
        _run(cmd + sources, work_dir, log)
        return _run(["vvp", "-n", str(vvp)], work_dir, log)

    if simulator == "verilator":
        cmd = ["verilator", "--binary", "--timing", "-j", str(os.cpu_count() or 1),
               "-Wno-fatal", "-Wno-lint", "-Wno-style", "-Wno-MULTIDRIVEN",
               "--top-module", top, "--Mdir", str(build), "-o", top]
        cmd += [f"+define+{k}={v}" for k, v in defines.items()]
        cmd += [arg for d in library_dirs for arg in ("-y", d)]
        _run(cmd + sources, work_dir, log)
        return _run([str(build / top)], work_dir, log)

    if simulator == "xsim":
        cmd = ["xvlog", "--sourcelibext", ".v"]
        cmd += [arg for k, v in defines.items() for arg in ("-d", f"{k}={v}")]
        cmd += [arg for d in library_dirs for arg in ("--sourcelibdir", d)]
        _run(cmd + sources, build, log)
        _run(["xelab", top, "-s", f"{top}_sim", "-timescale", "1ns/1ps"], build, log)
        # xsim runs in the build directory: point it at work_dir's files
        for name in os.listdir(work_dir):
            path = work_dir / name
            if path.is_file() and not (build / name).exists():
                os.symlink(path, build / name)
        output = _run(["xsim", f"{top}_sim", "-R"], build, log)
        for name in os.listdir(build):  # bring written files back
            path = build / name
            if path.is_file() and not path.is_symlink() and name.endswith(".txt"):
                shutil.copy(path, work_dir / name)
        return output

    raise ValueError(f"unknown simulator {simulator!r} (choose from {', '.join(SIMULATORS)})")


def compare_lines(expect_file: str | Path, output_file: str | Path, count: int) -> tuple[int, int]:
    """Number of equal lines in the first ``count`` lines of the two files,
    and the number of lines compared (``count``, or fewer if a file is short)."""
    with open(expect_file) as f:
        expect = [line.strip() for line in f][:count]
    with open(output_file) as f:
        output = [line.strip() for line in f][:count]
    compared = min(len(expect), len(output))
    return sum(a == b for a, b in zip(expect, output)), compared


def compare_pixels(expect_file: str | Path, output_file: str | Path) -> tuple[int, int, int]:
    """``(equal, compared, pixels)`` of an output frame: lines whose
    expectation contains ``x`` are not compared."""
    with open(expect_file) as f:
        expect = [line.strip() for line in f]
    with open(output_file) as f:
        output = [line.strip() for line in f]
    pairs = [(e, o) for e, o in zip(expect, output) if "x" not in e]
    return sum(e == o for e, o in pairs), len(pairs), len(output)
