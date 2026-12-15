//! Element-wise Tensor / FrameBuffer kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    fn bb5_add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: u64) -> i32;
    fn bb5_zero_f32(output: *mut f32, size: u64) -> i32;
}

pub fn add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: usize) -> i32 {
    unsafe { bb5_add_f32(lhs, rhs, output, size as u64) }
}

pub fn zero_f32(output: *mut f32, size: usize) -> i32 {
    unsafe { bb5_zero_f32(output, size as u64) }
}
