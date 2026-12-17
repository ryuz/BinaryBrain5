// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! CUDA helpers of the layers.

use super::LayerError;
use crate::memory::Memory;
use crate::tensor::{DType, FrameBuffer, TensorError};

/// A typed device array backed by [`Memory`].
pub(crate) struct DeviceArray {
    memory: Memory,
}

impl DeviceArray {
    pub(crate) fn from_slice<T: Copy>(values: &[T]) -> Result<Self, LayerError> {
        let bytes = std::mem::size_of_val(values);
        let memory = Memory::new(bytes.max(4), false).map_err(TensorError::from)?;
        {
            let mut guard = memory.lock(true).map_err(TensorError::from)?;
            // SAFETY: plain-old-data copy of `bytes` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    guard.as_mut_ptr(),
                    bytes,
                );
            }
        }
        Ok(Self { memory })
    }

    pub(crate) fn new(bytes: usize) -> Result<Self, LayerError> {
        Ok(Self {
            memory: Memory::new(bytes.max(4), false).map_err(TensorError::from)?,
        })
    }

    pub(crate) fn ptr<T>(&self) -> Result<*const T, LayerError> {
        let guard = self.memory.lock_device_const().map_err(TensorError::from)?;
        Ok(guard.as_ptr().cast())
    }

    /// Device pointer for kernels that write the whole array.
    pub(crate) fn mut_ptr<T>(&self) -> Result<*mut T, LayerError> {
        let mut guard = self.memory.lock_device(true).map_err(TensorError::from)?;
        Ok(guard.as_mut_ptr().cast())
    }

    /// Device pointer for kernels that read and update the array.
    pub(crate) fn mut_ptr_keep<T>(&self) -> Result<*mut T, LayerError> {
        let mut guard = self.memory.lock_device(false).map_err(TensorError::from)?;
        Ok(guard.as_mut_ptr().cast())
    }

    /// A copy of the array made on the device.
    pub(crate) fn clone_device(&self) -> Result<Self, LayerError> {
        let bytes = self.memory.size().map_err(TensorError::from)?;
        let copy = Self::new(bytes)?;
        let source = self.ptr::<u8>()?;
        let destination = copy.mut_ptr::<u8>()?;
        check(unsafe {
            crate::cuda::runtime::bb5_cuda_memcpy_d2d(
                destination.cast(),
                source.cast(),
                bytes as u64,
            )
        })?;
        Ok(copy)
    }

    pub(crate) fn to_vec<T: Copy + Default>(&self, len: usize) -> Result<Vec<T>, LayerError> {
        let guard = self.memory.lock_const().map_err(TensorError::from)?;
        let mut values = vec![T::default(); len];
        // SAFETY: the memory holds at least `len` values of `T`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                guard.as_ptr(),
                values.as_mut_ptr().cast::<u8>(),
                len * std::mem::size_of::<T>(),
            );
        }
        Ok(values)
    }
}

/// True when the layers should run `input` (F32 or BIT) on the GPU.
pub(crate) fn use_device(input: &FrameBuffer) -> bool {
    (input.dtype() == DType::F32 || input.dtype() == DType::Bit) && input.is_device_available()
}

/// New device F32 frame buffer.
pub(crate) fn device_buffer(frames: usize, shape: &[usize]) -> Result<FrameBuffer, LayerError> {
    Ok(FrameBuffer::new(frames, shape.to_vec(), DType::F32, false)?)
}

/// New device frame buffer for binary values: BIT when `bit`, else F32.
pub(crate) fn binary_device_buffer(
    frames: usize,
    shape: &[usize],
    bit: bool,
) -> Result<FrameBuffer, LayerError> {
    let dtype = if bit { DType::Bit } else { DType::F32 };
    Ok(FrameBuffer::new(frames, shape.to_vec(), dtype, false)?)
}

pub(crate) fn check(code: i32) -> Result<(), LayerError> {
    if code == 0 {
        Ok(())
    } else {
        Err(LayerError::Tensor(TensorError::Cuda { code }))
    }
}

/// Connection table as `i32` on the device.
pub(crate) fn upload_table(table: &[u32]) -> Result<DeviceArray, LayerError> {
    let values: Vec<i32> = table.iter().map(|&v| v as i32).collect();
    DeviceArray::from_slice(&values)
}

/// Copies `len` F32 values from device memory to the host.
pub(crate) fn copy_to_host(ptr: *const f32, len: usize) -> Result<Vec<f32>, LayerError> {
    let mut values = vec![0.0f32; len];
    // Kernels run on the non-blocking BinaryBrain5 stream, which the
    // legacy-stream `cudaMemcpy` does not wait for.
    check(unsafe { crate::cuda::runtime::bb5_cuda_synchronize() })?;
    check(unsafe {
        crate::cuda::runtime::cudaMemcpy(
            values.as_mut_ptr().cast(),
            ptr.cast(),
            len * 4,
            crate::cuda::runtime::DEVICE_TO_HOST,
        )
    })?;
    Ok(values)
}
