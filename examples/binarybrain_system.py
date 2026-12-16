# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""System information and device selection (BinaryBrain4 introduction/binarybrain_system).

Same calls as BinaryBrain4's ``samples/python/introduction/binarybrain_system.ipynb``:
version, host thread count, GPU availability, CUDA driver version, GPU
properties, device selection and host-only (CPU) mode.

Usage::

    python examples/binarybrain_system.py
"""

import binarybrain5 as bb


def main():
    print("BinaryBrain ver : %s" % bb.get_version_string())

    # Limit the host worker threads (OpenMP threads in BinaryBrain4).
    bb.omp_set_num_threads(4)

    # Is the GPU available?
    print(bb.is_device_available())

    # CUDA driver version
    print(bb.get_cuda_driver_version_string())

    # Number of GPUs
    device_count = bb.get_device_count()
    print("利用可能なGPUは %d 個" % device_count)

    # GPU properties
    for i in range(device_count):
        print("------------------------------------------")
        print("GPU[%d]\n" % i)
        print(bb.get_device_properties_string(i))

    # Select the GPU to use
    bb.set_device(0)

    # Without the GPU
    bb.set_host_only(True)
    print(bb.is_device_available())

    # With the GPU
    bb.set_host_only(False)
    print(bb.is_device_available())

    bb.omp_set_num_threads(0)  # back to every CPU


if __name__ == "__main__":
    main()
