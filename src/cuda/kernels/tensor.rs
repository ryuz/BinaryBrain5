// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Element-wise Tensor / FrameBuffer kernels.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    fn bb5_add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: u64) -> i32;
    fn bb5_zero_f32(output: *mut f32, size: u64) -> i32;
    fn bb5_gather_nodes(
        source: *const std::ffi::c_void,
        destination: *mut std::ffi::c_void,
        table: *const u64,
        nodes: u64,
        words: u64,
    ) -> i32;
    fn bb5_arith_f32(
        lhs: *const f32,
        rhs: *const f32,
        scalar: f32,
        output: *mut f32,
        size: u64,
        op: i32,
        reversed: i32,
    ) -> i32;
}

/// `output = lhs op (rhs or scalar)` (operands swapped when `reversed`);
/// op: 0 add, 1 sub, 2 mul, 3 div.
pub fn arith_f32(
    lhs: *const f32,
    rhs: *const f32,
    scalar: f32,
    output: *mut f32,
    size: usize,
    op: i32,
    reversed: bool,
) -> i32 {
    unsafe {
        bb5_arith_f32(
            lhs,
            rhs,
            scalar,
            output,
            size as u64,
            op,
            i32::from(reversed),
        )
    }
}

pub fn add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: usize) -> i32 {
    unsafe { bb5_add_f32(lhs, rhs, output, size as u64) }
}

pub fn zero_f32(output: *mut f32, size: usize) -> i32 {
    unsafe { bb5_zero_f32(output, size as u64) }
}

/// Destination node `k` (`words` 32-bit words) = source node `table[k]`, or
/// source node `k` when `table` is null.
///
/// # Safety
/// Device pointers of at least `nodes * words` words (destination) and of
/// every referenced source node.
pub unsafe fn gather_nodes(
    source: *const std::ffi::c_void,
    destination: *mut std::ffi::c_void,
    table: *const u64,
    nodes: usize,
    words: usize,
) -> i32 {
    unsafe { bb5_gather_nodes(source, destination, table, nodes as u64, words as u64) }
}
