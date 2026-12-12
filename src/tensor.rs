use crate::memory::{Memory, MemoryError};
use std::fmt;

const FRAME_ALIGNMENT_BYTES: usize = 32;

#[cfg(feature = "cuda")]
mod cuda_ops {
    #[link(name = "bb5_cuda_kernels", kind = "static")]
    unsafe extern "C" {
        fn bb5_add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: u64) -> i32;
    }

    pub fn add_f32(lhs: *const f32, rhs: *const f32, output: *mut f32, size: usize) -> i32 {
        unsafe { bb5_add_f32(lhs, rhs, output, size as u64) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
}

impl DType {
    pub fn size_bytes(self) -> usize {
        4
    }

    pub fn from_name(name: &str) -> Result<Self, TensorError> {
        match name.to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(Self::F32),
            _ => Err(TensorError::UnsupportedDType(name.to_owned())),
        }
    }
}

#[derive(Debug)]
pub enum TensorError {
    Memory(MemoryError),
    InvalidShape,
    ShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },
    UnsupportedDType(String),
    NotContiguous,
    Cuda { code: i32 },
    IndexOutOfBounds,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory(error) => write!(f, "{error}"),
            Self::InvalidShape => write!(f, "tensor shape contains an invalid dimension"),
            Self::ShapeMismatch { lhs, rhs } => {
                write!(f, "tensor shapes do not match: {lhs:?} vs {rhs:?}")
            }
            Self::UnsupportedDType(dtype) => write!(f, "unsupported dtype: {dtype}"),
            Self::NotContiguous => write!(f, "tensor is not contiguous"),
            Self::Cuda { code } => write!(f, "CUDA operation failed with error code {code}"),
            Self::IndexOutOfBounds => write!(f, "tensor index is out of bounds"),
        }
    }
}

impl std::error::Error for TensorError {}

impl From<MemoryError> for TensorError {
    fn from(error: MemoryError) -> Self {
        Self::Memory(error)
    }
}

#[derive(Clone)]
pub struct Tensor {
    memory: std::sync::Arc<Memory>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    size: usize,
    dtype: DType,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, host_only: bool) -> Result<Self, TensorError> {
        Self::with_dtype(shape, DType::F32, host_only)
    }

    pub fn with_dtype(
        shape: Vec<usize>,
        dtype: DType,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let mut size = 1usize;
        let mut strides = vec![0; shape.len()];
        for index in (0..shape.len()).rev() {
            if shape[index] == 0 {
                return Err(TensorError::InvalidShape);
            }
            strides[index] = size;
            size = size
                .checked_mul(shape[index])
                .ok_or(TensorError::InvalidShape)?;
        }
        let memory = Memory::new(size * dtype.size_bytes(), host_only)?;
        Ok(Self {
            memory: std::sync::Arc::new(memory),
            shape,
            strides,
            size,
            dtype,
        })
    }

    pub fn from_values(
        shape: Vec<usize>,
        values: Vec<f32>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let tensor = Self::new(shape, host_only)?;
        if values.len() != tensor.size {
            return Err(TensorError::InvalidShape);
        }
        {
            let mut host = tensor.memory.lock(false)?;
            as_f32_slice_mut(&mut host, tensor.size)?.copy_from_slice(&values);
        }
        Ok(tensor)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn is_host_only(&self) -> Result<bool, TensorError> {
        Ok(self.memory.is_host_only()?)
    }

    pub fn is_device_available(&self) -> bool {
        self.memory.is_device_available()
    }

    pub fn fill(&self, value: f32) -> Result<(), TensorError> {
        let mut host = self.memory.lock(false)?;
        let values = as_f32_slice_mut(&mut host, self.size)?;
        values.fill(value);
        Ok(())
    }

    pub fn get(&self, indices: &[usize]) -> Result<f32, TensorError> {
        let offset = self.offset(indices)?;
        let host = self.memory.lock_const()?;
        let values = as_f32_slice(&host, self.size)?;
        Ok(values[offset])
    }

    pub fn set(&self, indices: &[usize], value: f32) -> Result<(), TensorError> {
        let offset = self.offset(indices)?;
        let mut host = self.memory.lock(false)?;
        let values = as_f32_slice_mut(&mut host, self.size)?;
        values[offset] = value;
        Ok(())
    }

    pub fn to_vec(&self) -> Result<Vec<f32>, TensorError> {
        let host = self.memory.lock_const()?;
        Ok(as_f32_slice(&host, self.size)?.to_vec())
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, TensorError> {
        if self.shape != rhs.shape {
            return Err(TensorError::ShapeMismatch {
                lhs: self.shape.clone(),
                rhs: rhs.shape.clone(),
            });
        }
        if self.dtype != DType::F32 || rhs.dtype != DType::F32 {
            return Err(TensorError::UnsupportedDType(
                "only f32 is implemented".into(),
            ));
        }

        #[cfg(feature = "cuda")]
        if self.is_device_available() && rhs.is_device_available() {
            let output = Self::new(self.shape.clone(), false)?;
            let code = {
                let lhs = self.memory.lock_device_const()?;
                let rhs = rhs.memory.lock_device_const()?;
                let mut output_device = output.memory.lock_device(true)?;
                cuda_ops::add_f32(
                    lhs.as_ptr().cast(),
                    rhs.as_ptr().cast(),
                    output_device.as_mut_ptr().cast(),
                    self.size,
                )
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            return Ok(output);
        }

        let output = Self::new(self.shape.clone(), true)?;
        let lhs = self.to_vec()?;
        let rhs = rhs.to_vec()?;
        {
            let mut result = output.memory.lock(true)?;
            let result = as_f32_slice_mut(&mut result, self.size)?;
            for ((destination, lhs), rhs) in result.iter_mut().zip(lhs).zip(rhs) {
                *destination = lhs + rhs;
            }
        }
        Ok(output)
    }

    pub fn device_sync(&self) -> Result<(), TensorError> {
        let _host = self.memory.lock_const()?;
        Ok(())
    }

    fn offset(&self, indices: &[usize]) -> Result<usize, TensorError> {
        if indices.len() != self.shape.len() {
            return Err(TensorError::IndexOutOfBounds);
        }
        let mut offset = 0;
        for ((index, dimension), stride) in indices.iter().zip(&self.shape).zip(&self.strides) {
            if *index >= *dimension {
                return Err(TensorError::IndexOutOfBounds);
            }
            offset += index * stride;
        }
        Ok(offset)
    }
}

pub struct FrameBuffer {
    tensor: Tensor,
    frame_size: usize,
    frame_stride: usize,
    node_shape: Vec<usize>,
    node_size: usize,
}

impl FrameBuffer {
    pub fn new(
        frame_size: usize,
        node_shape: Vec<usize>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        if frame_size == 0 || node_shape.is_empty() || node_shape.iter().any(|size| *size == 0) {
            return Err(TensorError::InvalidShape);
        }
        let node_size = node_shape
            .iter()
            .try_fold(1usize, |size, value| size.checked_mul(*value))
            .ok_or(TensorError::InvalidShape)?;
        let frame_stride = align_up(frame_size * DType::F32.size_bytes(), FRAME_ALIGNMENT_BYTES);
        let stride_elements = frame_stride / DType::F32.size_bytes();
        let tensor = Tensor::new(vec![node_size, stride_elements], host_only)?;
        Ok(Self {
            tensor,
            frame_size,
            frame_stride,
            node_shape,
            node_size,
        })
    }

    pub fn from_values(
        frame_size: usize,
        node_shape: Vec<usize>,
        values: Vec<f32>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let buffer = Self::new(frame_size, node_shape, host_only)?;
        if values.len() != frame_size * buffer.node_size {
            return Err(TensorError::InvalidShape);
        }
        for frame in 0..frame_size {
            for node in 0..buffer.node_size {
                buffer.set(frame, node, values[frame * buffer.node_size + node])?;
            }
        }
        Ok(buffer)
    }

    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    pub fn frame_stride(&self) -> usize {
        self.frame_stride
    }

    pub fn node_shape(&self) -> &[usize] {
        &self.node_shape
    }

    pub fn node_size(&self) -> usize {
        self.node_size
    }

    pub fn is_device_available(&self) -> bool {
        self.tensor.is_device_available()
    }

    pub fn fill(&self, value: f32) -> Result<(), TensorError> {
        self.tensor.fill(value)
    }

    pub fn get(&self, frame: usize, node: usize) -> Result<f32, TensorError> {
        if frame >= self.frame_size || node >= self.node_size {
            return Err(TensorError::IndexOutOfBounds);
        }
        self.tensor.get(&[node, frame])
    }

    pub fn set(&self, frame: usize, node: usize, value: f32) -> Result<(), TensorError> {
        if frame >= self.frame_size || node >= self.node_size {
            return Err(TensorError::IndexOutOfBounds);
        }
        self.tensor.set(&[node, frame], value)
    }

    pub fn to_vec(&self) -> Result<Vec<f32>, TensorError> {
        let values = self.tensor.to_vec()?;
        let stride = self.frame_stride / DType::F32.size_bytes();
        let mut result = Vec::with_capacity(self.frame_size * self.node_size);
        for frame in 0..self.frame_size {
            for node in 0..self.node_size {
                result.push(values[node * stride + frame]);
            }
        }
        Ok(result)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, TensorError> {
        if self.frame_size != rhs.frame_size || self.node_shape != rhs.node_shape {
            return Err(TensorError::ShapeMismatch {
                lhs: self.node_shape.clone(),
                rhs: rhs.node_shape.clone(),
            });
        }
        let tensor = self.tensor.add(&rhs.tensor)?;
        Ok(Self {
            tensor,
            frame_size: self.frame_size,
            frame_stride: self.frame_stride,
            node_shape: self.node_shape.clone(),
            node_size: self.node_size,
        })
    }

    pub fn device_sync(&self) -> Result<(), TensorError> {
        self.tensor.device_sync()
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) / alignment * alignment
}

fn as_f32_slice(bytes: &[u8], size: usize) -> Result<&[f32], TensorError> {
    let (prefix, values, suffix) = unsafe { bytes.align_to::<f32>() };
    if !prefix.is_empty() || !suffix.is_empty() || values.len() != size {
        return Err(TensorError::NotContiguous);
    }
    Ok(values)
}

fn as_f32_slice_mut(bytes: &mut [u8], size: usize) -> Result<&mut [f32], TensorError> {
    let (prefix, values, suffix) = unsafe { bytes.align_to_mut::<f32>() };
    if !prefix.is_empty() || !suffix.is_empty() || values.len() != size {
        return Err(TensorError::NotContiguous);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_uses_row_major_strides() {
        let tensor = Tensor::new(vec![2, 3], true).unwrap();
        assert_eq!(tensor.strides(), &[3, 1]);
        tensor.set(&[1, 2], 7.0).unwrap();
        assert_eq!(tensor.get(&[1, 2]).unwrap(), 7.0);
    }

    #[test]
    fn tensor_adds_values() {
        let lhs = Tensor::new(vec![2], true).unwrap();
        let rhs = Tensor::new(vec![2], true).unwrap();
        lhs.fill(2.0).unwrap();
        rhs.fill(3.0).unwrap();
        assert_eq!(lhs.add(&rhs).unwrap().to_vec().unwrap(), vec![5.0, 5.0]);
    }

    #[test]
    fn framebuffer_keeps_chwn_logical_order() {
        let buffer = FrameBuffer::new(3, vec![2], true).unwrap();
        assert_eq!(buffer.frame_stride(), 32);
        buffer.set(2, 1, 9.0).unwrap();
        assert_eq!(buffer.get(2, 1).unwrap(), 9.0);
        assert_eq!(buffer.to_vec().unwrap(), vec![0.0, 0.0, 0.0, 0.0, 0.0, 9.0]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tensor_adds_on_gpu_when_available() {
        let lhs = Tensor::new(vec![8], false).unwrap();
        let rhs = Tensor::new(vec![8], false).unwrap();
        if !lhs.is_device_available() || !rhs.is_device_available() {
            return;
        }
        lhs.fill(2.0).unwrap();
        rhs.fill(3.0).unwrap();
        let result = lhs.add(&rhs).unwrap();
        assert_eq!(result.to_vec().unwrap(), vec![5.0; 8]);
    }
}
