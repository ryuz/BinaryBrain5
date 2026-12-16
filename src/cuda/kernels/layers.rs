// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Kernels of the FP32 helper layers in `crate::layers` (Binarize, HardTanh,
//! BatchNormalization), implemented in `cuda/layers.cu`.
//!
//! Sizes and strides are in elements. Each function is a unit that can later
//! be replaced by a Rust implementation without changing its callers.

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    pub(crate) fn bb5_binarize_forward(
        x: *const f32,
        x_stride: u64,
        y: *mut std::ffi::c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
        th: f32,
        lo: f32,
        hi: f32,
    ) -> i32;
    pub(crate) fn bb5_hardtanh_forward(
        x: *const f32,
        x_stride: u64,
        y: *mut f32,
        y_stride: u64,
        nodes: u64,
        frames: u64,
        min_value: f32,
        max_value: f32,
    ) -> i32;
    pub(crate) fn bb5_hardtanh_backward(
        x: *const f32,
        x_stride: u64,
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        nodes: u64,
        frames: u64,
        min_value: f32,
        max_value: f32,
    ) -> i32;
    pub(crate) fn bb5_bn_forward_training(
        x: *const f32,
        x_stride: u64,
        y: *mut f32,
        y_stride: u64,
        gamma: *const f32,
        beta: *const f32,
        mean: *mut f32,
        rstd: *mut f32,
        running_mean: *mut f32,
        running_var: *mut f32,
        momentum: f32,
        nodes: u64,
        frames: u64,
        update_running: i32,
    ) -> i32;
    pub(crate) fn bb5_bn_forward_inference(
        x: *const f32,
        x_stride: u64,
        y: *mut f32,
        y_stride: u64,
        gamma: *const f32,
        beta: *const f32,
        running_mean: *const f32,
        running_var: *const f32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_bn_backward(
        x: *const f32,
        x_stride: u64,
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        gamma: *const f32,
        dgamma: *mut f32,
        dbeta: *mut f32,
        mean: *const f32,
        rstd: *const f32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_quantize_signed(
        x: *const f32,
        x_stride: u64,
        y: *mut f32,
        y_stride: u64,
        nodes: u64,
        frames: u64,
        bits: i32,
        scale: f32,
    ) -> i32;
    pub(crate) fn bb5_depthwise_dense_forward(
        x: *const f32,
        x_stride: u64,
        y: *mut f32,
        y_stride: u64,
        w: *const f32,
        b: *const f32,
        depth: u64,
        output_point: u64,
        input_point: u64,
        bits: i32,
        scale: f32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_depthwise_dense_backward(
        x: *const f32,
        x_stride: u64,
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        w: *const f32,
        dw: *mut f32,
        db: *mut f32,
        depth: u64,
        output_point: u64,
        input_point: u64,
        bits: i32,
        scale: f32,
        frames: u64,
    ) -> i32;
}
