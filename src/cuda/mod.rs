// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! CUDA boundary of BinaryBrain5.
//!
//! All foreign CUDA calls live under this module:
//!
//! - [`runtime`]: CUDA Runtime API (allocation, copies) and the shared
//!   compute / copy streams used by [`crate::memory::Memory`].
//! - [`kernels`]: thin wrappers around the kernels compiled from
//!   `cuda/kernels/*.cu`, grouped by the Rust module that uses them.
//!
//! Other modules must not declare `extern "C"` CUDA functions themselves.
//! Keeping the boundary here allows each kernel wrapper to be replaced by a
//! Rust implementation (e.g. NVIDIA cuda-oxide) one at a time, verified by
//! the CPU/GPU parity tests.
//!
//! All kernels are launched on the single compute stream. Host-to-device
//! copies and memsets must also be issued on that stream (see
//! `bb5_cuda_memcpy_h2d` / `bb5_cuda_memset`), because it is created with
//! `cudaStreamNonBlocking` and does not synchronize with the legacy default
//! stream.

pub(crate) mod kernels;
pub(crate) mod runtime;
