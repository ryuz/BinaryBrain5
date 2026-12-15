//! Kernels of the BinaryBrain4 compatible layers (`crate::layers`),
//! implemented in `cuda/lut.cu`.
//!
//! The functions are declared directly (callers pass `u64` sizes and strides
//! in elements; BIT buffers in 32-bit words). Binary inputs and outputs are
//! untyped pointers with a `*_bit` flag: F32 (0/1) or BIT. Each is a unit
//! that can later be replaced by a Rust implementation without changing its
//! callers.

use std::ffi::c_void;

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    /// Copies binary frames between F32 (0/1) and BIT buffers (`*_bit`).
    pub(crate) fn bb5_binary_convert(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_patterns(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        table: *const i32,
        n: i32,
        patterns: *mut u8,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_pattern_counts(
        patterns: *const u8,
        nodes: u64,
        frames: u64,
        counts: *mut u32,
    ) -> i32;
    pub(crate) fn bb5_lut_lookup(
        patterns: *const u8,
        values: *const f32,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_grad_sums(
        patterns: *const u8,
        mask: *const u8,
        dy: *const f32,
        dy_stride: u64,
        nodes: u64,
        frames: u64,
        sums: *mut f32,
    ) -> i32;
    pub(crate) fn bb5_lut_backward_input(
        patterns: *const u8,
        dy: *const f32,
        dy_stride: u64,
        table: *const i32,
        n: i32,
        scale: *const f32,
        offset: *const f32,
        mask: *const u8,
        coefficients: *const f32,
        dx: *mut f32,
        dx_stride: u64,
        input_nodes: u64,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_average_lut_forward(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        table: *const i32,
        n: i32,
        binarize: i32,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_binary_lut_forward(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        table: *const i32,
        n: i32,
        lut: *const u64,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_average_lut_backward(
        dy: *const f32,
        dy_stride: u64,
        table: *const i32,
        n: i32,
        dx: *mut f32,
        dx_stride: u64,
        input_nodes: u64,
        nodes: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_max_pooling_forward(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        channels: u64,
        h: u64,
        w: u64,
        fh: u64,
        fw: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_max_pooling_backward(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        channels: u64,
        h: u64,
        w: u64,
        fh: u64,
        fw: u64,
        binary: i32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_node_forward(
        w: *mut f32,
        counts: *const u32,
        table: *mut f32,
        mean: *mut f32,
        rstd: *mut f32,
        running_mean: *mut f32,
        running_var: *mut f32,
        bits: *mut f32,
        mask: *mut u8,
        nodes: u64,
        n: i32,
        batch_norm: i32,
        train: i32,
        clamp: i32,
        lo: f32,
        hi: f32,
        momentum: f32,
        gamma: f32,
        beta: f32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_node_backward(
        w: *const f32,
        table: *const f32,
        mean: *const f32,
        rstd: *const f32,
        counts: *const u32,
        sums: *const f32,
        dw: *mut f32,
        scale: *mut f32,
        offset: *mut f32,
        coefficients: *mut f32,
        nodes: u64,
        n: i32,
        batch_norm: i32,
        lo: f32,
        hi: f32,
        gamma: f32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_layers_adam_update(
        params: *mut f32,
        grads: *mut f32,
        m: *mut f32,
        v: *mut f32,
        n: u64,
        lr_t: f32,
        beta1: f32,
        beta2: f32,
    ) -> i32;
    pub(crate) fn bb5_lut_im2col_forward(
        x: *const c_void,
        x_stride: u64,
        col: *mut c_void,
        col_stride: u64,
        bit: i32,
        channels: u64,
        h: u64,
        w: u64,
        fh: u64,
        fw: u64,
        oh: u64,
        ow: u64,
        sy: u64,
        sx: u64,
        off_y: i64,
        off_x: i64,
        border: i32,
        border_value: f32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_im2col_backward(
        dcol: *const f32,
        dcol_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        channels: u64,
        h: u64,
        w: u64,
        fh: u64,
        fw: u64,
        oh: u64,
        ow: u64,
        sy: u64,
        sx: u64,
        off_y: i64,
        off_x: i64,
        border: i32,
        border_value: f32,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_col2im_forward(
        src: *const c_void,
        src_stride: u64,
        dst: *mut c_void,
        dst_stride: u64,
        bit: i32,
        channels: u64,
        pixels: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_col2im_backward(
        dy: *const f32,
        dy_stride: u64,
        dcol: *mut f32,
        dcol_stride: u64,
        channels: u64,
        pixels: u64,
        frames: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_real_to_binary_forward(
        x: *const f32,
        x_stride: u64,
        y: *mut c_void,
        y_stride: u64,
        y_bit: i32,
        nodes: u64,
        frames: u64,
        m: u64,
        lo: f32,
        scale: f32,
    ) -> i32;
    pub(crate) fn bb5_lut_real_to_binary_backward(
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        nodes: u64,
        frames: u64,
        m: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_binary_to_real_forward(
        x: *const c_void,
        x_stride: u64,
        x_bit: i32,
        y: *mut f32,
        y_stride: u64,
        nodes: u64,
        frames: u64,
        m: u64,
    ) -> i32;
    pub(crate) fn bb5_lut_binary_to_real_backward(
        dy: *const f32,
        dy_stride: u64,
        dx: *mut f32,
        dx_stride: u64,
        nodes: u64,
        frames: u64,
        m: u64,
    ) -> i32;
}
