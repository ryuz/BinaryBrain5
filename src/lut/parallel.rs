//! Frame-parallel execution helpers.
//!
//! Frame buffers store `values[node * stride + frame]`, so splitting the work
//! by frame ranges lets every thread write disjoint elements of every node.

use std::ops::Range;

/// Minimum number of frames per worker; smaller jobs run on one thread.
const MIN_FRAMES_PER_THREAD: usize = 1024;

/// Splits `0..frame_size` into contiguous ranges and runs `f` on each range
/// in parallel, returning the per-range results in order.
pub(crate) fn map_frame_ranges<T: Send>(
    frame_size: usize,
    f: impl Fn(Range<usize>) -> T + Sync,
) -> Vec<T> {
    map_ranges(frame_size, MIN_FRAMES_PER_THREAD, 32, f)
}

/// Splits `0..len` into at most one range per CPU (each at least
/// `min_per_thread` long, boundaries aligned to `align`) and runs `f` on the
/// ranges in parallel.
pub(crate) fn map_ranges<T: Send>(
    len: usize,
    min_per_thread: usize,
    align: usize,
    f: impl Fn(Range<usize>) -> T + Sync,
) -> Vec<T> {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let threads = available.min(len.div_ceil(min_per_thread.max(1))).max(1);
    if threads <= 1 {
        return vec![f(0..len)];
    }
    let chunk = len.div_ceil(threads).div_ceil(align.max(1)) * align.max(1);
    let ranges: Vec<Range<usize>> = (0..len)
        .step_by(chunk)
        .map(|start| start..(start + chunk).min(len))
        .collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                let f = &f;
                scope.spawn(move || f(range))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("LUT worker thread panicked"))
            .collect()
    })
}

/// Same as [`map_frame_ranges`] without results.
pub(crate) fn for_frame_ranges(frame_size: usize, f: impl Fn(Range<usize>) + Sync) {
    map_frame_ranges(frame_size, f);
}

/// Raw pointer that may be shared between frame-range workers.
///
/// Workers must only touch frames inside their own range, which makes the
/// accesses disjoint.
#[derive(Clone, Copy)]
pub(crate) struct SharedMut(pub *mut f32);

// SAFETY: see the type documentation; every worker writes a disjoint frame range.
unsafe impl Send for SharedMut {}
unsafe impl Sync for SharedMut {}

impl SharedMut {
    /// # Safety
    /// `index` must be in bounds and only accessed by one worker.
    #[inline]
    pub(crate) unsafe fn write(self, index: usize, value: f32) {
        unsafe { *self.0.add(index) = value };
    }

    /// # Safety
    /// `index` must be in bounds and only accessed by one worker.
    #[inline]
    pub(crate) unsafe fn add(self, index: usize, value: f32) {
        unsafe { *self.0.add(index) += value };
    }
}
