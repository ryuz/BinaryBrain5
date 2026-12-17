// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

use std::alloc::{self, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};
#[cfg(feature = "cuda")]
use std::ptr;
use std::ptr::NonNull;
#[cfg(feature = "cuda")]
use std::sync::OnceLock;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::{self, ThreadId};

const ALIGNMENT: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryError {
    AllocationFailed {
        size: usize,
        alignment: usize,
    },
    DeviceUnavailable,
    InvalidDevicePointer,
    LockPoisoned,
    /// The buffer is already borrowed by this thread in a way that conflicts
    /// (it is written while it is read, or written twice, by one operation).
    BorrowConflict,
    Cuda {
        code: i32,
        operation: &'static str,
    },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationFailed { size, alignment } => {
                write!(
                    f,
                    "failed to allocate {size} bytes aligned to {alignment} bytes"
                )
            }
            Self::DeviceUnavailable => write!(f, "CUDA device memory is unavailable"),
            Self::InvalidDevicePointer => write!(f, "device pointer is invalid"),
            Self::LockPoisoned => write!(f, "memory lock was poisoned"),
            Self::BorrowConflict => write!(
                f,
                "the same buffer is written while it is read (or written twice) in one operation"
            ),
            Self::Cuda { code, operation } => {
                write!(
                    f,
                    "CUDA operation {operation} failed with error code {code}"
                )
            }
        }
    }
}

impl std::error::Error for MemoryError {}

struct AlignedBytes {
    /// `ALIGNMENT`-aligned start of the usable bytes.
    ptr: NonNull<u8>,
    len: usize,
    /// Start of the underlying allocation (`len + ALIGNMENT` bytes, 16-byte
    /// aligned), which `ptr` points into.
    base: NonNull<u8>,
    /// False until the first host access: device-only buffers never touch
    /// host memory (allocating and zeroing tens of MB per GPU layer call
    /// dominated the FP32 CNN step time).
    allocated: bool,
}

// The allocation is owned by MemoryState: its bookkeeping is changed under
// the state mutex, its bytes are accessed under a `Memory` borrow.
unsafe impl Send for AlignedBytes {}

impl AlignedBytes {
    /// Zero bytes of `len`, allocated on the first [`Self::ensure`].
    fn lazy(len: usize) -> Self {
        Self {
            ptr: NonNull::dangling(),
            len,
            base: NonNull::dangling(),
            allocated: false,
        }
    }

    fn is_allocated(&self) -> bool {
        self.allocated || self.len == 0
    }

    /// Allocates the (zeroed) bytes if they are not allocated yet.
    fn ensure(&mut self) -> Result<(), MemoryError> {
        if !self.is_allocated() {
            *self = Self::new_zeroed(self.len)?;
        }
        Ok(())
    }

    fn new_zeroed(len: usize) -> Result<Self, MemoryError> {
        if len == 0 {
            return Ok(Self::lazy(0));
        }

        // A zeroed allocation makes a newly-created Memory safe to inspect
        // before its first explicit write. The allocation uses the system
        // allocator's natural 16-byte alignment so that large buffers come
        // from `calloc`, which maps fresh zero pages instead of clearing the
        // memory (an aligned `alloc_zeroed` memsets every byte, which made
        // allocating large device-side frame buffers cost ~0.4 ms/MB). The
        // usable range is then aligned to `ALIGNMENT` inside the allocation.
        let layout = Self::layout(len)?;
        let base = unsafe { alloc::alloc_zeroed(layout) };
        let base = NonNull::new(base).ok_or(MemoryError::AllocationFailed {
            size: len,
            alignment: ALIGNMENT,
        })?;
        let offset = base.as_ptr().align_offset(ALIGNMENT);
        // SAFETY: offset < ALIGNMENT and the allocation has len + ALIGNMENT bytes.
        let ptr = unsafe { NonNull::new_unchecked(base.as_ptr().add(offset)) };
        Ok(Self {
            ptr,
            len,
            base,
            allocated: true,
        })
    }

    fn layout(len: usize) -> Result<Layout, MemoryError> {
        len.checked_add(ALIGNMENT)
            .and_then(|size| Layout::from_size_align(size, 16).ok())
            .ok_or(MemoryError::AllocationFailed {
                size: len,
                alignment: ALIGNMENT,
            })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if !self.allocated {
            return;
        }
        let layout =
            Self::layout(self.len).expect("AlignedBytes always stores a valid allocation layout");
        unsafe { alloc::dealloc(self.base.as_ptr(), layout) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Freshness {
    None,
    Host,
    #[cfg(feature = "cuda")]
    Device,
    Both,
}

impl Freshness {
    #[cfg(feature = "cuda")]
    fn host_is_newer(self) -> bool {
        matches!(self, Self::Host)
    }

    #[cfg(feature = "cuda")]
    fn device_is_newer(self) -> bool {
        matches!(self, Self::Device)
    }
}

#[cfg(feature = "cuda")]
use crate::cuda::runtime as cuda;

#[cfg(feature = "cuda")]
struct DeviceAllocation {
    ptr: NonNull<u8>,
    len: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for DeviceAllocation {}

/// Cache of freed device allocations, reused for requests of up to the
/// same size (best fit within 2x).
///
/// Entries are kept in least recently freed order; when the cached bytes
/// exceed the limit the oldest entries are released. (A fixed number of
/// entries was not enough: after the smaller last mini-batch of an epoch the
/// slots filled with sizes that were not used again, and the regular sizes
/// went through cudaMalloc / cudaFree on every step.)
#[cfg(feature = "cuda")]
struct DevicePool {
    entries: std::collections::VecDeque<DeviceAllocation>,
    bytes: usize,
}

#[cfg(feature = "cuda")]
fn device_pool() -> &'static Mutex<DevicePool> {
    static POOL: OnceLock<Mutex<DevicePool>> = OnceLock::new();
    POOL.get_or_init(|| {
        Mutex::new(DevicePool {
            entries: std::collections::VecDeque::new(),
            bytes: 0,
        })
    })
}

/// Upper bound of cached device bytes (`BB5_DEVICE_POOL_MB`; default 3/4
/// of the device memory). The cache also gives way to new allocations when
/// the free device memory runs short (see [`DeviceAllocation::new`]).
#[cfg(feature = "cuda")]
fn device_pool_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("BB5_DEVICE_POOL_MB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .map(|mb| mb * 1024 * 1024)
            .or_else(|| cuda::memory_info().map(|(_, total)| total / 4 * 3))
            .unwrap_or(2048 * 1024 * 1024)
    })
}

#[cfg(feature = "cuda")]
impl DevicePool {
    /// The smallest cached allocation of `len..=2 * len` bytes (the most
    /// recently freed one among equal sizes). Reusing a somewhat larger
    /// block matters for networks whose buffers shrink layer by layer (a
    /// stack of valid convolutions): exact sizes would go through cudaMalloc
    /// / cudaFree (which synchronizes the device) on every step.
    fn take(&mut self, len: usize) -> Option<DeviceAllocation> {
        let limit = len.saturating_mul(2);
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.len >= len
                && entry.len <= limit
                && best.is_none_or(|(_, size)| entry.len <= size)
            {
                best = Some((index, entry.len));
            }
        }
        let (index, _) = best?;
        let entry = self.entries.remove(index)?;
        self.bytes -= entry.len;
        Some(entry)
    }

    /// Releases the cached allocations (oldest first) until `bytes <= limit`.
    fn trim(&mut self, limit: usize) {
        while self.bytes > limit {
            let Some(mut entry) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= entry.len;
            entry.release();
        }
    }
}

/// Device bytes held by live buffers (not the cache).
#[cfg(feature = "cuda")]
static DEVICE_IN_USE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Device bytes held by live buffers, without the cache of freed
/// allocations (BinaryBrain4 `get_device_allocated_memory_size`).
pub fn device_allocated_size() -> usize {
    #[cfg(feature = "cuda")]
    {
        DEVICE_IN_USE.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Returns the cached (freed) device allocations to CUDA (BinaryBrain4
/// `garbage_collect_device_memory`).
pub fn garbage_collect_device_memory() {
    #[cfg(feature = "cuda")]
    if let Ok(mut pool) = device_pool().lock() {
        pool.trim(0);
    }
}

#[cfg(feature = "cuda")]
impl DeviceAllocation {
    fn new(len: usize) -> Result<Self, MemoryError> {
        let allocation = Self::allocate(len)?;
        DEVICE_IN_USE.fetch_add(allocation.len, std::sync::atomic::Ordering::Relaxed);
        Ok(allocation)
    }

    fn allocate(len: usize) -> Result<Self, MemoryError> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len,
            });
        }

        if let Ok(mut pool) = device_pool().lock() {
            if let Some(entry) = pool.take(len) {
                return Ok(entry);
            }
        }

        // Keep a reserve of free device memory: under WSL2 (WDDM) an
        // allocation beyond it does not fail but spills to system memory,
        // which is very slow. Cached allocations make room first.
        if let Some((mut free, total)) = cuda::memory_info() {
            let reserve = (total / 32).max(256 * 1024 * 1024);
            if free < len + reserve
                && let Ok(mut pool) = device_pool().lock()
            {
                while free < len + reserve {
                    let Some(mut entry) = pool.entries.pop_front() else {
                        break;
                    };
                    pool.bytes -= entry.len;
                    free += entry.len;
                    entry.release();
                }
            }
        }

        let mut raw = ptr::null_mut();
        let mut code = unsafe { cuda::cudaMalloc(&mut raw, len) };
        if code != cuda::SUCCESS {
            // Out of memory (or another failure): release the cache and retry.
            if let Ok(mut pool) = device_pool().lock() {
                pool.trim(0);
            }
            code = unsafe { cuda::cudaMalloc(&mut raw, len) };
        }
        if code != cuda::SUCCESS {
            return Err(MemoryError::Cuda {
                code,
                operation: "cudaMalloc",
            });
        }
        let ptr = NonNull::new(raw.cast()).ok_or(MemoryError::InvalidDevicePointer)?;
        Ok(Self { ptr, len })
    }

    fn as_raw(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Frees the device memory now.
    fn release(&mut self) {
        if self.len != 0 {
            let code = unsafe { cuda::cudaFree(self.ptr.as_ptr().cast()) };
            debug_assert_eq!(code, cuda::SUCCESS, "cudaFree failed with code {code}");
            self.len = 0;
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        // Every allocation that reaches `drop` with its memory came from
        // `new` (cached entries are released or handed out by `new`).
        DEVICE_IN_USE.fetch_sub(self.len, std::sync::atomic::Ordering::Relaxed);
        let limit = device_pool_limit();
        if self.len <= limit {
            if let Ok(mut pool) = device_pool().lock() {
                pool.bytes += self.len;
                pool.entries.push_back(DeviceAllocation {
                    ptr: self.ptr,
                    len: self.len,
                });
                self.len = 0;
                pool.trim(limit);
                return;
            }
        }
        self.release();
    }
}

struct MemoryState {
    size: usize,
    host_only: bool,
    host: AlignedBytes,
    freshness: Freshness,
    #[cfg(feature = "cuda")]
    device: Option<DeviceAllocation>,
    #[cfg(feature = "cuda")]
    device_copy_pending: bool,
}

impl MemoryState {
    fn sync_device_to_host(&mut self) -> Result<(), MemoryError> {
        #[cfg(feature = "cuda")]
        if self.freshness.device_is_newer() {
            self.ensure_device_copy_complete()?;
            let sync_code = unsafe { cuda::bb5_cuda_synchronize() };
            if sync_code != cuda::SUCCESS {
                return Err(MemoryError::Cuda {
                    code: sync_code,
                    operation: "cudaStreamSynchronize",
                });
            }
            self.host.ensure()?;
            let device = self
                .device
                .as_ref()
                .ok_or(MemoryError::InvalidDevicePointer)?;
            let code = unsafe {
                cuda::cudaMemcpy(
                    self.host.ptr.as_ptr().cast(),
                    device.as_raw().cast(),
                    self.size,
                    cuda::DEVICE_TO_HOST,
                )
            };
            if code != cuda::SUCCESS {
                return Err(MemoryError::Cuda {
                    code,
                    operation: "cudaMemcpy(device-to-host)",
                });
            }
            self.freshness = Freshness::Both;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_device_copy_complete(&mut self) -> Result<(), MemoryError> {
        if !self.device_copy_pending {
            return Ok(());
        }
        let code = unsafe { cuda::bb5_cuda_synchronize_copy() };
        if code != cuda::SUCCESS {
            return Err(MemoryError::Cuda {
                code,
                operation: "cudaStreamSynchronize(copy)",
            });
        }
        self.device_copy_pending = false;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn sync_host_to_device(&mut self) -> Result<(), MemoryError> {
        if !self.freshness.host_is_newer() {
            return Ok(());
        }
        let device = self
            .device
            .as_ref()
            .ok_or(MemoryError::InvalidDevicePointer)?;
        let code = if self.host.is_allocated() {
            unsafe {
                cuda::bb5_cuda_memcpy_h2d(
                    device.as_raw().cast(),
                    self.host.ptr.as_ptr().cast(),
                    self.size as u64,
                )
            }
        } else {
            // Never written on the host: the content is all zero.
            unsafe { cuda::bb5_cuda_memset(device.as_raw().cast(), 0, self.size as u64) }
        };
        if code != cuda::SUCCESS {
            return Err(MemoryError::Cuda {
                code,
                operation: "cudaMemcpy(host-to-device)",
            });
        }
        self.freshness = Freshness::Both;
        Ok(())
    }
}

static HOST_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// BinaryBrain4 `set_host_only`: while true, new memory is host only (the
/// device is not used). Memory created before keeps its placement.
pub fn set_host_only(host_only: bool) {
    HOST_ONLY.store(host_only, std::sync::atomic::Ordering::Relaxed);
}

/// BinaryBrain4 `is_device_available`: CUDA is built in, a device exists and
/// [`set_host_only`] is off.
pub fn is_device_available() -> bool {
    #[cfg(feature = "cuda")]
    return !HOST_ONLY.load(std::sync::atomic::Ordering::Relaxed) && cuda::available();
    #[cfg(not(feature = "cuda"))]
    false
}

/// Who holds a [`Memory`]'s contents: any number of readers, or one writer.
#[derive(Default)]
struct Borrows {
    readers: Vec<ThreadId>,
    writer: Option<ThreadId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Shared,
    Exclusive,
}

/// A held borrow of a [`Memory`]'s contents, released on drop.
struct Borrow<'a> {
    memory: &'a Memory,
    access: Access,
    thread: ThreadId,
}

impl Drop for Borrow<'_> {
    fn drop(&mut self) {
        // A poisoned lock still holds consistent data (no code panics while
        // the bookkeeping is half updated).
        let mut borrows = self
            .memory
            .borrows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match self.access {
            Access::Shared => {
                if let Some(index) = borrows.readers.iter().position(|t| *t == self.thread) {
                    borrows.readers.swap_remove(index);
                }
            }
            Access::Exclusive => borrows.writer = None,
        }
        drop(borrows);
        self.memory.released.notify_all();
    }
}

/// A host or device buffer with its host / device copies kept in sync.
///
/// The guards returned by the `lock*` methods borrow the contents: any number
/// of read guards (`lock_const`, `lock_device_const`) at once, or one write
/// guard (`lock`, `lock_device`). Another thread waits for a conflicting
/// borrow to end. The same thread gets [`MemoryError::BorrowConflict`]
/// instead, since waiting would never end; reading one buffer twice (for
/// example both operands of `a + a`) is allowed. The state mutex is only held
/// while the copies are synchronized, not for the life of a guard.
pub struct Memory {
    state: Mutex<MemoryState>,
    borrows: Mutex<Borrows>,
    released: Condvar,
    device_available: bool,
}

impl Memory {
    pub fn new(size: usize, host_only: bool) -> Result<Self, MemoryError> {
        #[cfg(feature = "cuda")]
        let device_available = !host_only && is_device_available();
        #[cfg(not(feature = "cuda"))]
        let device_available = false;

        let state = MemoryState {
            size,
            host_only,
            host: AlignedBytes::lazy(size),
            freshness: if size == 0 {
                Freshness::None
            } else {
                Freshness::Host
            },
            #[cfg(feature = "cuda")]
            device: None,
            #[cfg(feature = "cuda")]
            device_copy_pending: false,
        };

        Ok(Self {
            state: Mutex::new(state),
            borrows: Mutex::new(Borrows::default()),
            released: Condvar::new(),
            device_available,
        })
    }

    pub fn size(&self) -> Result<usize, MemoryError> {
        Ok(self.lock_state()?.size)
    }

    pub fn is_host_only(&self) -> Result<bool, MemoryError> {
        Ok(self.lock_state()?.host_only)
    }

    pub fn is_device_available(&self) -> bool {
        self.device_available
    }

    pub fn lock(&self, new_buffer: bool) -> Result<HostGuard<'_>, MemoryError> {
        let borrow = self.borrow(Access::Exclusive)?;
        let mut state = self.lock_state()?;
        state.host.ensure()?;
        if new_buffer {
            state.freshness = Freshness::None;
        } else {
            state.sync_device_to_host()?;
        }
        if state.size != 0 {
            state.freshness = Freshness::Host;
        }
        Ok(HostGuard {
            ptr: state.host.ptr.as_ptr(),
            len: state.host.len,
            _borrow: borrow,
        })
    }

    pub fn lock_const(&self) -> Result<HostConstGuard<'_>, MemoryError> {
        let borrow = self.borrow(Access::Shared)?;
        let mut state = self.lock_state()?;
        state.host.ensure()?;
        state.sync_device_to_host()?;
        Ok(HostConstGuard {
            ptr: state.host.ptr.as_ptr(),
            len: state.host.len,
            _borrow: borrow,
        })
    }

    pub fn lock_device(&self, new_buffer: bool) -> Result<DeviceGuard<'_>, MemoryError> {
        if !self.device_available {
            return Err(MemoryError::DeviceUnavailable);
        }

        let borrow = self.borrow(Access::Exclusive)?;
        #[cfg(feature = "cuda")]
        let mut state = self.lock_state()?;
        #[cfg(not(feature = "cuda"))]
        let state = self.lock_state()?;
        #[cfg(feature = "cuda")]
        {
            state.ensure_device_copy_complete()?;
            if new_buffer {
                state.freshness = Freshness::None;
            } else {
                if state.device.is_none() {
                    state.device = Some(DeviceAllocation::new(state.size)?);
                }
                state.sync_host_to_device()?;
            }
            if state.device.is_none() {
                state.device = Some(DeviceAllocation::new(state.size)?);
            }
            let ptr = state
                .device
                .as_ref()
                .ok_or(MemoryError::InvalidDevicePointer)?
                .as_raw();
            if state.size != 0 {
                state.freshness = Freshness::Device;
            }
            return Ok(DeviceGuard {
                _borrow: borrow,
                ptr,
            });
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (new_buffer, state, borrow);
            Err(MemoryError::DeviceUnavailable)
        }
    }

    pub fn lock_device_const(&self) -> Result<DeviceConstGuard<'_>, MemoryError> {
        if !self.device_available {
            return Err(MemoryError::DeviceUnavailable);
        }

        let borrow = self.borrow(Access::Shared)?;
        #[cfg(feature = "cuda")]
        let mut state = self.lock_state()?;
        #[cfg(not(feature = "cuda"))]
        let state = self.lock_state()?;
        #[cfg(feature = "cuda")]
        {
            state.ensure_device_copy_complete()?;
            if state.device.is_none() {
                state.device = Some(DeviceAllocation::new(state.size)?);
            }
            state.sync_host_to_device()?;
            let ptr = state
                .device
                .as_ref()
                .ok_or(MemoryError::InvalidDevicePointer)?
                .as_raw();
            return Ok(DeviceConstGuard {
                _borrow: borrow,
                ptr,
            });
        }
        #[cfg(not(feature = "cuda"))]
        {
            drop((state, borrow));
            Err(MemoryError::DeviceUnavailable)
        }
    }

    pub fn fill_zero(&self) -> Result<(), MemoryError> {
        let _borrow = self.borrow(Access::Exclusive)?;
        let mut state = self.lock_state()?;
        if state.host.is_allocated() {
            state.host.as_mut_slice().fill(0);
        }
        #[cfg(feature = "cuda")]
        if self.device_available {
            if state.device.is_none() {
                state.device = Some(DeviceAllocation::new(state.size)?);
            }
            let device = state
                .device
                .as_ref()
                .ok_or(MemoryError::InvalidDevicePointer)?;
            let code =
                unsafe { cuda::bb5_cuda_memset(device.as_raw().cast(), 0, state.size as u64) };
            if code != cuda::SUCCESS {
                return Err(MemoryError::Cuda {
                    code,
                    operation: "cudaMemset",
                });
            }
        }
        state.freshness = if state.size == 0 {
            Freshness::None
        } else {
            Freshness::Both
        };
        Ok(())
    }

    pub fn prefetch_device(&self) -> Result<(), MemoryError> {
        if !self.device_available {
            return Err(MemoryError::DeviceUnavailable);
        }

        #[cfg(feature = "cuda")]
        {
            let _borrow = self.borrow(Access::Shared)?;
            let mut state = self.lock_state()?;
            if state.device.is_none() {
                state.device = Some(DeviceAllocation::new(state.size)?);
            }
            if state.freshness.host_is_newer() && !state.host.is_allocated() {
                state.sync_host_to_device()?;
            } else if state.freshness.host_is_newer() {
                let device = state
                    .device
                    .as_ref()
                    .ok_or(MemoryError::InvalidDevicePointer)?;
                let code = unsafe {
                    cuda::bb5_cuda_prefetch_h2d(
                        device.as_raw().cast(),
                        state.host.ptr.as_ptr().cast(),
                        state.size as u64,
                    )
                };
                if code != cuda::SUCCESS {
                    return Err(MemoryError::Cuda {
                        code,
                        operation: "cudaMemcpyAsync(host-to-device)",
                    });
                }
                state.freshness = Freshness::Both;
                state.device_copy_pending = true;
            }
            return Ok(());
        }

        #[cfg(not(feature = "cuda"))]
        Err(MemoryError::DeviceUnavailable)
    }

    pub fn dispose(&self) -> Result<(), MemoryError> {
        let _borrow = self.borrow(Access::Exclusive)?;
        let mut state = self.lock_state()?;
        state.freshness = Freshness::None;
        Ok(())
    }

    pub fn resize(&self, size: usize) -> Result<(), MemoryError> {
        let _borrow = self.borrow(Access::Exclusive)?;
        let mut state = self.lock_state()?;
        state.host = AlignedBytes::lazy(size);
        state.size = size;
        state.freshness = if size == 0 {
            Freshness::None
        } else {
            Freshness::Host
        };
        #[cfg(feature = "cuda")]
        {
            state.device = None;
            state.device_copy_pending = false;
        }
        Ok(())
    }

    pub fn set_host_only(&self, host_only: bool) -> Result<(), MemoryError> {
        let _borrow = self.borrow(Access::Exclusive)?;
        let mut state = self.lock_state()?;
        if state.host_only == host_only {
            return Ok(());
        }

        if host_only {
            state.sync_device_to_host()?;
            #[cfg(feature = "cuda")]
            {
                state.device = None;
                state.device_copy_pending = false;
            }
        }
        state.host_only = host_only;
        Ok(())
    }

    pub fn clone_memory(&self) -> Result<Self, MemoryError> {
        let host_only = self.is_host_only()?;
        let source = self.lock_const()?;
        let clone = Self::new(source.len(), host_only)?;
        {
            let mut destination = clone.lock(true)?;
            destination.copy_from(&source);
        }
        Ok(clone)
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, MemoryState>, MemoryError> {
        self.state.lock().map_err(|_| MemoryError::LockPoisoned)
    }

    /// Borrows the contents, waiting while another thread holds a
    /// conflicting borrow.
    fn borrow(&self, access: Access) -> Result<Borrow<'_>, MemoryError> {
        let thread = thread::current().id();
        let mut borrows = self.borrows.lock().map_err(|_| MemoryError::LockPoisoned)?;
        loop {
            let conflict = borrows.writer.is_some()
                || (access == Access::Exclusive && !borrows.readers.is_empty());
            if !conflict {
                break;
            }
            if borrows.writer == Some(thread)
                || (access == Access::Exclusive && borrows.readers.contains(&thread))
            {
                return Err(MemoryError::BorrowConflict);
            }
            borrows = self
                .released
                .wait(borrows)
                .map_err(|_| MemoryError::LockPoisoned)?;
        }
        match access {
            Access::Shared => borrows.readers.push(thread),
            Access::Exclusive => borrows.writer = Some(thread),
        }
        Ok(Borrow {
            memory: self,
            access,
            thread,
        })
    }
}

/// Read access to the host copy (see [`Memory`]).
pub struct HostConstGuard<'a> {
    ptr: *mut u8,
    len: usize,
    _borrow: Borrow<'a>,
}

// The guard only hands out `&[u8]` of memory that no writer can touch while
// the borrow lives.
unsafe impl Sync for HostConstGuard<'_> {}

impl Deref for HostConstGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` is the host allocation of `len` bytes (dangling only
        // when `len` is 0); the shared borrow keeps writers and reallocation out.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl HostConstGuard<'_> {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

/// Write access to the host copy (see [`Memory`]).
pub struct HostGuard<'a> {
    ptr: *mut u8,
    len: usize,
    _borrow: Borrow<'a>,
}

// `&HostGuard` only hands out `&[u8]`; the exclusive borrow keeps every other
// access out.
unsafe impl Sync for HostGuard<'_> {}

impl Deref for HostGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        // SAFETY: as in `HostConstGuard`; the borrow is exclusive.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl DerefMut for HostGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: as in `HostConstGuard`; the borrow is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl HostGuard<'_> {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    fn copy_from(&mut self, source: &[u8]) {
        self.copy_from_slice(source);
    }
}

/// Read access to the device copy (see [`Memory`]).
#[cfg(feature = "cuda")]
pub struct DeviceConstGuard<'a> {
    _borrow: Borrow<'a>,
    ptr: *mut u8,
}

#[cfg(not(feature = "cuda"))]
pub struct DeviceConstGuard<'a> {
    _borrow: Borrow<'a>,
}

#[cfg(feature = "cuda")]
impl DeviceConstGuard<'_> {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

/// Write access to the device copy (see [`Memory`]).
#[cfg(feature = "cuda")]
pub struct DeviceGuard<'a> {
    _borrow: Borrow<'a>,
    ptr: *mut u8,
}

#[cfg(not(feature = "cuda"))]
pub struct DeviceGuard<'a> {
    _borrow: Borrow<'a>,
}

#[cfg(feature = "cuda")]
impl DeviceGuard<'_> {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_memory_is_aligned_and_writable() {
        let memory = Memory::new(128, true).unwrap();
        let mut host = memory.lock(false).unwrap();
        assert_eq!((host.as_ptr() as usize) % ALIGNMENT, 0);
        host[0] = 0x12;
        host[127] = 0x34;
        drop(host);

        let host = memory.lock_const().unwrap();
        assert_eq!(host[0], 0x12);
        assert_eq!(host[127], 0x34);
    }

    #[test]
    fn zero_fill_and_dispose_have_explicit_semantics() {
        let memory = Memory::new(8, true).unwrap();
        {
            let mut host = memory.lock(false).unwrap();
            host.fill(0xaa);
        }
        memory.fill_zero().unwrap();
        assert!(memory.lock_const().unwrap().iter().all(|value| *value == 0));
        memory.dispose().unwrap();
        assert_eq!(memory.lock_const().unwrap().len(), 8);
    }

    #[test]
    fn resize_discards_contents() {
        let memory = Memory::new(4, true).unwrap();
        memory.lock(false).unwrap().fill(0x5a);
        memory.resize(16).unwrap();
        assert_eq!(memory.size().unwrap(), 16);
        assert!(memory.lock_const().unwrap().iter().all(|value| *value == 0));
    }

    #[test]
    fn clone_copies_host_contents() {
        let memory = Memory::new(4, true).unwrap();
        memory.lock(false).unwrap().copy_from(&[1, 2, 3, 4]);
        let clone = memory.clone_memory().unwrap();
        assert_eq!(&*clone.lock_const().unwrap(), &[1, 2, 3, 4]);
        assert!(!clone.is_device_available());
    }

    #[test]
    fn host_only_can_be_toggled_without_losing_contents() {
        let memory = Memory::new(4, true).unwrap();
        memory.lock(false).unwrap().copy_from(&[9, 8, 7, 6]);
        memory.set_host_only(false).unwrap();
        memory.set_host_only(true).unwrap();
        assert_eq!(&*memory.lock_const().unwrap(), &[9, 8, 7, 6]);
    }

    #[test]
    fn zero_sized_memory_is_supported() {
        let memory = Memory::new(0, true).unwrap();
        assert_eq!(memory.size().unwrap(), 0);
        assert!(memory.lock(false).unwrap().is_empty());
        memory.fill_zero().unwrap();
        memory.resize(0).unwrap();
    }

    #[test]
    fn device_access_is_explicit_when_unavailable() {
        let memory = Memory::new(4, true).unwrap();
        assert_eq!(
            memory.lock_device(false).err(),
            Some(MemoryError::DeviceUnavailable)
        );
        assert_eq!(
            memory.lock_device_const().err(),
            Some(MemoryError::DeviceUnavailable)
        );
    }

    #[test]
    fn one_thread_can_read_a_buffer_twice() {
        // `a + a`: both operands are read guards of the same memory.
        let memory = Memory::new(4, true).unwrap();
        memory.lock(false).unwrap().copy_from(&[1, 2, 3, 4]);
        let first = memory.lock_const().unwrap();
        let second = memory.lock_const().unwrap();
        assert_eq!(&*first, &*second);
        // The state is not locked by the guards.
        assert_eq!(memory.size().unwrap(), 4);
        assert!(memory.is_host_only().unwrap());
    }

    #[test]
    fn conflicting_borrows_in_one_thread_fail_instead_of_waiting() {
        let memory = Memory::new(4, true).unwrap();
        {
            let _read = memory.lock_const().unwrap();
            assert_eq!(memory.lock(false).err(), Some(MemoryError::BorrowConflict));
            assert_eq!(memory.fill_zero().err(), Some(MemoryError::BorrowConflict));
            assert_eq!(memory.resize(8).err(), Some(MemoryError::BorrowConflict));
        }
        {
            let _write = memory.lock(false).unwrap();
            assert_eq!(memory.lock_const().err(), Some(MemoryError::BorrowConflict));
            assert_eq!(memory.lock(true).err(), Some(MemoryError::BorrowConflict));
        }
        // Every borrow was released.
        memory.lock(false).unwrap().copy_from(&[5, 6, 7, 8]);
        assert_eq!(&*memory.lock_const().unwrap(), &[5, 6, 7, 8]);
    }

    #[test]
    fn another_thread_waits_for_a_writer() {
        let memory = std::sync::Arc::new(Memory::new(4, true).unwrap());
        let mut write = memory.lock(false).unwrap();
        let reader = {
            let memory = memory.clone();
            std::thread::spawn(move || memory.lock_const().unwrap().to_vec())
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        write.copy_from(&[4, 3, 2, 1]);
        drop(write);
        assert_eq!(reader.join().unwrap(), vec![4, 3, 2, 1]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn one_thread_can_read_a_device_buffer_twice() {
        if !is_device_available() {
            return;
        }
        let memory = Memory::new(4, false).unwrap();
        memory.lock(false).unwrap().copy_from(&[1, 2, 3, 4]);
        let first = memory.lock_device_const().unwrap();
        let second = memory.lock_device_const().unwrap();
        let host = memory.lock_const().unwrap();
        assert_eq!(first.as_ptr(), second.as_ptr());
        assert_eq!(&*host, &[1, 2, 3, 4]);
        drop((first, second, host));
        assert!(memory.lock_device(false).is_ok());
    }
}
