// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! CUDA Runtime API and BinaryBrain5 stream / copy helpers used by `Memory`.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

use std::ffi::c_void;

pub const SUCCESS: i32 = 0;
pub const DEVICE_TO_HOST: i32 = 2;

// The CUDA runtime (cudart_static) is linked by build.rs.
unsafe extern "C" {
    pub fn cudaGetDeviceCount(count: *mut i32) -> i32;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub fn cudaMalloc(pointer: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(pointer: *mut c_void) -> i32;
    pub fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        size: usize,
        kind: i32,
    ) -> i32;
    pub fn bb5_cuda_prefetch_h2d(destination: *mut c_void, source: *const c_void, size: u64)
    -> i32;
    pub fn bb5_cuda_memcpy_h2d(destination: *mut c_void, source: *const c_void, size: u64) -> i32;
    pub fn bb5_cuda_memcpy_d2d(destination: *mut c_void, source: *const c_void, size: u64) -> i32;
    pub fn bb5_cuda_memset(destination: *mut c_void, value: i32, size: u64) -> i32;
    pub fn bb5_cuda_synchronize_copy() -> i32;
    pub fn bb5_cuda_synchronize() -> i32;
    pub fn bb5_cuda_device_name(device: i32, name: *mut u8, size: i32) -> i32;
    pub fn bb5_cuda_set_device(device: i32) -> i32;
    pub fn bb5_cuda_device_properties(device: i32, text: *mut u8, size: i32) -> i32;
    pub fn bb5_cuda_driver_version(version: *mut i32) -> i32;
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn bb5_cublas_add_search_dir(dir: *const std::ffi::c_char) -> i32;
    pub fn bb5_cublas_available() -> i32;
}

/// Adds a directory searched first for `libcublas.so.13` (cuBLAS is opened
/// at the first GEMM; afterwards this has no effect). Used by the Python
/// module for the pip `nvidia-cublas` package.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub fn add_cublas_search_dir(dir: &std::path::Path) {
    use std::os::unix::ffi::OsStrExt;
    if let Ok(dir) = std::ffi::CString::new(dir.as_os_str().as_bytes()) {
        unsafe { bb5_cublas_add_search_dir(dir.as_ptr()) };
    }
}

/// Whether cuBLAS can be opened (opens it).
pub fn cublas_available() -> bool {
    unsafe { bb5_cublas_available() != 0 }
}

/// `(free, total)` device memory in bytes.
pub fn memory_info() -> Option<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    (unsafe { cudaMemGetInfo(&mut free, &mut total) } == SUCCESS).then_some((free, total))
}

pub fn available() -> bool {
    let mut count = 0;
    unsafe { cudaGetDeviceCount(&mut count) == SUCCESS && count > 0 }
}
