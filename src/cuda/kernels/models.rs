// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Dense and activation layer kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    pub fn bb5_dense_forward_f32(
        input: *const f32,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        weights: *const f32,
        bias: *const f32,
        frames: u64,
        input_size: u64,
        output_size: u64,
    ) -> i32;
    pub fn bb5_dense_backward_f32(
        input: *const f32,
        input_stride: u64,
        gradient: *const f32,
        gradient_stride: u64,
        input_gradient: *mut f32,
        input_gradient_stride: u64,
        grad_weights: *mut f32,
        grad_bias: *mut f32,
        weights: *const f32,
        frames: u64,
        input_size: u64,
        output_size: u64,
    ) -> i32;
    pub fn bb5_relu_forward_f32(
        input: *const f32,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        nodes: u64,
    ) -> i32;
    pub fn bb5_relu_backward_f32(
        input: *const f32,
        input_stride: u64,
        gradient: *const f32,
        gradient_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        nodes: u64,
    ) -> i32;
}
