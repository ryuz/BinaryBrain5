// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Frame-parallel execution helpers.
//!
//! Frame buffers store `values[node * stride + frame]`, so splitting the work
//! by frame ranges lets every thread write disjoint elements of every node.

use std::ops::Range;

/// Minimum number of frames per worker; smaller jobs run on one thread.
const MIN_FRAMES_PER_THREAD: usize = 1024;

static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Limits the host worker threads (BinaryBrain4 `omp_set_num_threads`);
/// 0 uses every CPU.
pub fn set_num_threads(threads: usize) {
    THREADS.store(threads, std::sync::atomic::Ordering::Relaxed);
}

fn num_threads() -> usize {
    match THREADS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1),
        threads => threads,
    }
}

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
    let available = num_threads();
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
pub(crate) struct SharedMut<T = f32>(pub *mut T);

impl<T> Clone for SharedMut<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SharedMut<T> {}

// SAFETY: see the type documentation; every worker writes disjoint elements.
unsafe impl<T: Send> Send for SharedMut<T> {}
unsafe impl<T: Send> Sync for SharedMut<T> {}

impl<T: Copy + std::ops::AddAssign> SharedMut<T> {
    /// # Safety
    /// `index` must be in bounds and only accessed by one worker.
    #[inline]
    pub(crate) unsafe fn write(self, index: usize, value: T) {
        unsafe { *self.0.add(index) = value };
    }

    /// # Safety
    /// `index` must be in bounds and only accessed by one worker.
    #[inline]
    pub(crate) unsafe fn add(self, index: usize, value: T) {
        unsafe { *self.0.add(index) += value };
    }
}

/// Frames per cache tile: loops over nodes run inside a tile so that the
/// input rows of the tile stay in the CPU cache.
pub(crate) const FRAME_TILE: usize = 256;

/// Splits `range` into consecutive tiles of at most [`FRAME_TILE`] frames.
pub(crate) fn tiles(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = range.end;
    range
        .step_by(FRAME_TILE)
        .map(move |start| start..(start + FRAME_TILE).min(end))
}

/// Runs `f` on ranges of `0..len` items (e.g. nodes) in parallel.
pub(crate) fn for_item_ranges(len: usize, f: impl Fn(Range<usize>) + Sync) {
    map_ranges(len, 1, 1, f);
}
