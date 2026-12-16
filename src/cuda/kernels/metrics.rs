// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Metrics kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

unsafe extern "C" {
    fn bb5_categorical_accuracy_f32(
        logits: *const f32,
        logits_stride: u64,
        target: *const f32,
        target_stride: u64,
        statistics: *mut f32,
        statistics_stride: u64,
        frames: u64,
        channels: u64,
        pixels: u64,
    ) -> i32;
}

pub fn categorical_accuracy(
    logits: *const f32,
    logits_stride: usize,
    target: *const f32,
    target_stride: usize,
    statistics: *mut f32,
    statistics_stride: usize,
    frames: usize,
    channels: usize,
    pixels: usize,
) -> i32 {
    unsafe {
        bb5_categorical_accuracy_f32(
            logits,
            logits_stride as u64,
            target,
            target_stride as u64,
            statistics,
            statistics_stride as u64,
            frames as u64,
            channels as u64,
            pixels as u64,
        )
    }
}
