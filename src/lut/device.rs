//! CUDA helpers of the LUT layers.

use super::LutError;
use crate::memory::Memory;
use crate::tensor::{DType, FrameBuffer, TensorError};

/// A typed device array backed by [`Memory`].
pub(crate) struct DeviceArray {
    memory: Memory,
}

impl DeviceArray {
    pub(crate) fn from_slice<T: Copy>(values: &[T]) -> Result<Self, LutError> {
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

    pub(crate) fn new(bytes: usize) -> Result<Self, LutError> {
        Ok(Self {
            memory: Memory::new(bytes.max(4), false).map_err(TensorError::from)?,
        })
    }

    pub(crate) fn ptr<T>(&self) -> Result<*const T, LutError> {
        let guard = self.memory.lock_device_const().map_err(TensorError::from)?;
        Ok(guard.as_ptr().cast())
    }

    /// Device pointer for kernels that write the whole array.
    pub(crate) fn mut_ptr<T>(&self) -> Result<*mut T, LutError> {
        let mut guard = self.memory.lock_device(true).map_err(TensorError::from)?;
        Ok(guard.as_mut_ptr().cast())
    }

    pub(crate) fn to_vec<T: Copy + Default>(&self, len: usize) -> Result<Vec<T>, LutError> {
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

/// True when the LUT layers should run `input` on the GPU.
pub(crate) fn use_device(input: &FrameBuffer) -> bool {
    input.dtype() == DType::F32 && input.is_device_available()
}

/// New device F32 frame buffer.
pub(crate) fn device_buffer(frames: usize, shape: &[usize]) -> Result<FrameBuffer, LutError> {
    Ok(FrameBuffer::new(frames, shape.to_vec(), DType::F32, false)?)
}

pub(crate) fn check(code: i32) -> Result<(), LutError> {
    if code == 0 {
        Ok(())
    } else {
        Err(LutError::Tensor(TensorError::Cuda { code }))
    }
}

/// Connection table as `i32` on the device.
pub(crate) fn upload_table(table: &[u32]) -> Result<DeviceArray, LutError> {
    let values: Vec<i32> = table.iter().map(|&v| v as i32).collect();
    DeviceArray::from_slice(&values)
}
