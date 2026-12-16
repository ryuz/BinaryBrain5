// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Kernels of `Dropout`, `BitEncode` and `InsertBitError` (cuda/lut.cu).

use std::ffi::c_void;

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    pub(crate) fn bb5_mask_nodes(
        x: *const c_void,
        y: *mut c_void,
        mask: *const u8,
        nodes: u64,
        words: u64,
    ) -> i32;
    pub(crate) fn bb5_bit_encode(
        x: *const f32,
        x_stride: u64,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        bit_size: i32,
        scale: f32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_bit_error_forward(
        x: *const c_void,
        x_stride: u64,
        y: *mut c_void,
        y_stride: u64,
        bit: i32,
        seed: i32,
        error_th: i32,
        mask_mode: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_bit_error_backward(
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        seed: i32,
        error_th: i32,
        mask_mode: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
}
