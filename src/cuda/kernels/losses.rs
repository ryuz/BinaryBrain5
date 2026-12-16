// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Loss function kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

unsafe extern "C" {
    /// MSE: `dy = (y - t) * grad_scale`, per frame `sum((y - t)^2) * loss_scale`.
    pub(crate) fn bb5_mean_squared_error_f32(
        y: *const f32,
        y_stride: u64,
        t: *const f32,
        t_stride: u64,
        dy: *mut f32,
        dy_stride: u64,
        frame_loss: *mut f64,
        frames: u64,
        nodes: u64,
        grad_scale: f32,
        loss_scale: f64,
    ) -> i32;
    /// Sigmoid cross entropy (BinaryBrain4 `LossSigmoidCrossEntropy`).
    pub(crate) fn bb5_sigmoid_cross_entropy_f32(
        y: *const f32,
        y_stride: u64,
        t: *const f32,
        t_stride: u64,
        dy: *mut f32,
        dy_stride: u64,
        frame_loss: *mut f64,
        frames: u64,
        nodes: u64,
        batch: f32,
    ) -> i32;
    pub(crate) fn bb5_cross_entropy_f32(
        y: *const f32,
        y_stride: u64,
        t: *const f32,
        t_stride: u64,
        dy: *mut f32,
        dy_stride: u64,
        frame_loss: *mut f64,
        frames: u64,
        nodes: u64,
        batch: f32,
        binary: i32,
    ) -> i32;
    fn bb5_softmax_cross_entropy_f32(
        logits: *const f32,
        logits_stride: u64,
        target: *const f32,
        target_stride: u64,
        gradient: *mut f32,
        gradient_stride: u64,
        statistics: *mut f32,
        statistics_stride: u64,
        frames: u64,
        channels: u64,
        pixels: u64,
        gradient_scale: f64,
    ) -> i32;
}

pub fn softmax_cross_entropy(
    logits: *const f32,
    logits_stride: usize,
    target: *const f32,
    target_stride: usize,
    gradient: *mut f32,
    gradient_stride: usize,
    statistics: *mut f32,
    statistics_stride: usize,
    frames: usize,
    channels: usize,
    pixels: usize,
    gradient_scale: f64,
) -> i32 {
    unsafe {
        bb5_softmax_cross_entropy_f32(
            logits,
            logits_stride as u64,
            target,
            target_stride as u64,
            gradient,
            gradient_stride as u64,
            statistics,
            statistics_stride as u64,
            frames as u64,
            channels as u64,
            pixels as u64,
            gradient_scale,
        )
    }
}
