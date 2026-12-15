//! Loss function kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

unsafe extern "C" {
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
        nodes: u64,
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
    nodes: usize,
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
            nodes as u64,
            gradient_scale,
        )
    }
}
