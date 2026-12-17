// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

use crate::memory::{Memory, MemoryError};
use half::f16;
use std::fmt;

const FRAME_ALIGNMENT_BYTES: usize = 32;

#[cfg(feature = "cuda")]
use crate::cuda::kernels::tensor as cuda_ops;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bit,
    Binary,
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl DType {
    pub fn from_name(name: &str) -> Result<Self, TensorError> {
        match name.to_ascii_lowercase().as_str() {
            "bit" | "bool" => Ok(Self::Bit),
            "binary" | "bin" => Ok(Self::Binary),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f64" | "fp64" | "float64" => Ok(Self::F64),
            "i8" | "int8" => Ok(Self::I8),
            "i16" | "int16" => Ok(Self::I16),
            "i32" | "int32" => Ok(Self::I32),
            "i64" | "int64" => Ok(Self::I64),
            "u8" | "uint8" => Ok(Self::U8),
            "u16" | "uint16" => Ok(Self::U16),
            "u32" | "uint32" => Ok(Self::U32),
            "u64" | "uint64" => Ok(Self::U64),
            _ => Err(TensorError::UnsupportedDType(name.to_owned())),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bit => "bit",
            Self::Binary => "binary",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    pub fn numpy_name(self) -> &'static str {
        match self {
            Self::Bit => "bool",
            Self::Binary => "uint8",
            Self::F16 => "float16",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::U64 => "uint64",
        }
    }

    pub fn bit_size(self) -> usize {
        match self {
            Self::Bit => 1,
            Self::Binary | Self::I8 | Self::U8 => 8,
            Self::F16 => 16,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::F64 | Self::I64 | Self::U64 => 64,
            Self::I16 | Self::U16 => 16,
        }
    }

    pub fn byte_size(self) -> usize {
        self.bit_size().div_ceil(8)
    }

    pub fn storage_size(self, elements: usize) -> usize {
        if self == Self::Bit {
            elements.div_ceil(8)
        } else {
            elements * self.byte_size()
        }
    }

    pub fn is_bit_packed(self) -> bool {
        self == Self::Bit
    }
}

#[derive(Debug)]
pub enum TensorError {
    Memory(MemoryError),
    InvalidShape,
    InvalidDataLength,
    ShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },
    UnsupportedDType(String),
    NotContiguous,
    Cuda { code: i32 },
    IndexOutOfBounds,
}

/// [`TensorError::Cuda`] code of a cuBLAS operation when libcublas.so.13
/// cannot be opened (`kCublasNotFound` in cuda/models.cu).
pub const CUBLAS_NOT_FOUND: i32 = 19999;

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory(error) => write!(f, "{error}"),
            Self::InvalidShape => write!(f, "tensor shape contains an invalid dimension"),
            Self::InvalidDataLength => write!(f, "data length does not match the tensor shape"),
            Self::ShapeMismatch { lhs, rhs } => {
                write!(f, "tensor shapes do not match: {lhs:?} vs {rhs:?}")
            }
            Self::UnsupportedDType(dtype) => write!(f, "unsupported dtype: {dtype}"),
            Self::NotContiguous => write!(f, "tensor storage is not contiguous"),
            Self::Cuda {
                code: CUBLAS_NOT_FOUND,
            } => write!(
                f,
                "cuBLAS (libcublas.so.13) was not found: install it with `pip install \
                 binarybrain5[cuda]` (nvidia-cublas) or add the CUDA Toolkit library \
                 directory to LD_LIBRARY_PATH"
            ),
            Self::Cuda { code } if *code >= 10000 => {
                write!(f, "cuBLAS operation failed with status {}", code - 10000)
            }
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
        let (size, strides) = calculate_shape(&shape)?;
        let memory = Memory::new(dtype.storage_size(size), host_only)?;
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
        dtype: DType,
        values: Vec<f64>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let tensor = Self::with_dtype(shape, dtype, host_only)?;
        if values.len() != tensor.size {
            return Err(TensorError::InvalidDataLength);
        }
        let mut bytes = vec![0; dtype.storage_size(tensor.size)];
        for (index, value) in values.into_iter().enumerate() {
            encode_value(dtype, &mut bytes, index, value);
        }
        tensor.write_bytes(&bytes)?;
        Ok(tensor)
    }

    pub fn from_bytes(
        shape: Vec<usize>,
        dtype: DType,
        bytes: Vec<u8>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let tensor = Self::with_dtype(shape, dtype, host_only)?;
        if bytes.len() != dtype.storage_size(tensor.size) {
            return Err(TensorError::InvalidDataLength);
        }
        tensor.write_bytes(&bytes)?;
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

    pub fn fill(&self, value: f64) -> Result<(), TensorError> {
        let mut bytes = vec![0; self.dtype.storage_size(self.size)];
        for index in 0..self.size {
            encode_value(self.dtype, &mut bytes, index, value);
        }
        self.write_bytes(&bytes)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn zero_device(&self) -> Result<(), TensorError> {
        self.with_existing_device_mut_ptr(|ptr| {
            let code = cuda_ops::zero_f32(ptr.cast(), self.size);
            if code == 0 {
                Ok(())
            } else {
                Err(TensorError::Cuda { code })
            }
        })
    }

    pub fn get(&self, indices: &[usize]) -> Result<f64, TensorError> {
        let offset = self.offset(indices)?;
        let bytes = self.to_bytes()?;
        Ok(decode_value(self.dtype, &bytes, offset))
    }

    pub fn set(&self, indices: &[usize], value: f64) -> Result<(), TensorError> {
        let offset = self.offset(indices)?;
        let mut bytes = self.to_bytes()?;
        encode_value(self.dtype, &mut bytes, offset, value);
        self.write_bytes(&bytes)
    }

    pub fn to_vec(&self) -> Result<Vec<f64>, TensorError> {
        let bytes = self.to_bytes()?;
        Ok((0..self.size)
            .map(|index| decode_value(self.dtype, &bytes, index))
            .collect())
    }

    pub fn deep_clone(&self) -> Result<Self, TensorError> {
        Self::from_bytes(
            self.shape.clone(),
            self.dtype,
            self.to_bytes()?,
            self.is_host_only()?,
        )
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, TensorError> {
        Ok(self.memory.lock_const()?.to_vec())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_device_ptr<R>(
        &self,
        f: impl FnOnce(*const u8) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let guard = self.memory.lock_device_const()?;
        f(guard.as_ptr())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_existing_device_mut_ptr<R>(
        &self,
        f: impl FnOnce(*mut u8) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let mut guard = self.memory.lock_device(false)?;
        f(guard.as_mut_ptr())
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, TensorError> {
        if self.shape != rhs.shape || self.dtype != rhs.dtype {
            return Err(TensorError::ShapeMismatch {
                lhs: self.shape.clone(),
                rhs: rhs.shape.clone(),
            });
        }

        #[cfg(feature = "cuda")]
        if self.dtype == DType::F32 && self.is_device_available() && rhs.is_device_available() {
            let output = Self::with_dtype(self.shape.clone(), self.dtype, false)?;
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

        let lhs = self.to_bytes()?;
        let rhs = rhs.to_bytes()?;
        let bytes = add_encoded(self.dtype, &lhs, &rhs, self.size);
        Self::from_bytes(self.shape.clone(), self.dtype, bytes, true)
    }

    pub fn device_sync(&self) -> Result<(), TensorError> {
        let _host = self.memory.lock_const()?;
        Ok(())
    }

    pub fn prefetch_device(&self) -> Result<(), TensorError> {
        self.memory.prefetch_device()?;
        Ok(())
    }

    pub fn reshape(mut self, shape: Vec<usize>) -> Result<Self, TensorError> {
        let (size, strides) = calculate_shape(&shape)?;
        if size != self.size {
            return Err(TensorError::InvalidShape);
        }
        self.shape = shape;
        self.strides = strides;
        Ok(self)
    }

    pub fn transpose(&self, axes: Vec<usize>) -> Result<Self, TensorError> {
        if axes.len() != self.shape.len() {
            return Err(TensorError::InvalidShape);
        }
        let mut seen = vec![false; axes.len()];
        for &axis in &axes {
            if axis >= axes.len() || seen[axis] {
                return Err(TensorError::InvalidShape);
            }
            seen[axis] = true;
        }

        let output_shape: Vec<usize> = axes.iter().map(|&axis| self.shape[axis]).collect();
        let output_strides = calculate_shape(&output_shape)?.1;
        let source = self.to_bytes()?;
        let mut output = vec![0; self.dtype.storage_size(self.size)];
        for output_index in 0..self.size {
            let mut remainder = output_index;
            let mut source_index = 0;
            for (output_axis, &source_axis) in axes.iter().enumerate() {
                let coordinate = remainder / output_strides[output_axis];
                remainder %= output_strides[output_axis];
                source_index += coordinate * self.strides[source_axis];
            }
            let value = decode_value(self.dtype, &source, source_index);
            encode_value(self.dtype, &mut output, output_index, value);
        }
        Self::from_bytes(output_shape, self.dtype, output, self.is_host_only()?)
    }

    fn write_bytes(&self, bytes: &[u8]) -> Result<(), TensorError> {
        let mut host = self.memory.lock(true)?;
        if host.len() != bytes.len() {
            return Err(TensorError::InvalidDataLength);
        }
        host.copy_from_slice(bytes);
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

/// Operation of [`FrameBuffer::arith`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

/// Right operand of [`FrameBuffer::arith`].
#[derive(Clone, Copy)]
pub enum ArithOperand<'a> {
    Buffer(&'a FrameBuffer),
    Scalar(f64),
}

/// Cloning a `FrameBuffer` is shallow: the clone shares the same storage.
/// Use [`FrameBuffer::deep_clone`] for an independent copy.
#[derive(Clone)]
pub struct FrameBuffer {
    storage: Tensor,
    data_type: DType,
    frame_size: usize,
    frame_stride: usize,
    node_shape: Vec<usize>,
    node_size: usize,
}

impl FrameBuffer {
    pub fn new(
        frame_size: usize,
        node_shape: Vec<usize>,
        data_type: DType,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        if frame_size == 0 || node_shape.is_empty() || node_shape.iter().any(|size| *size == 0) {
            return Err(TensorError::InvalidShape);
        }
        let node_size = node_shape
            .iter()
            .try_fold(1usize, |size, value| size.checked_mul(*value))
            .ok_or(TensorError::InvalidShape)?;
        let frame_bytes = data_type.storage_size(frame_size);
        let frame_stride = align_up(frame_bytes, FRAME_ALIGNMENT_BYTES);
        let storage_type = if data_type == DType::F32 {
            DType::F32
        } else {
            DType::U8
        };
        let storage_elements = node_size
            * if storage_type == DType::F32 {
                frame_stride / 4
            } else {
                frame_stride
            };
        let storage = Tensor::with_dtype(vec![storage_elements], storage_type, host_only)?;
        Ok(Self {
            storage,
            data_type,
            frame_size,
            frame_stride,
            node_shape,
            node_size,
        })
    }

    pub fn from_values(
        frame_size: usize,
        node_shape: Vec<usize>,
        data_type: DType,
        values: Vec<f64>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let buffer = Self::new(frame_size, node_shape, data_type, host_only)?;
        if values.len() != frame_size * buffer.node_size {
            return Err(TensorError::InvalidDataLength);
        }
        let mut bytes = buffer.storage.to_bytes()?;
        for (index, value) in values.into_iter().enumerate() {
            let frame = index / buffer.node_size;
            let node = index % buffer.node_size;
            let offset = buffer.value_offset(frame, node)?;
            if data_type == DType::Bit {
                let mask = 1u8 << (frame % 8);
                if value > 0.0 {
                    bytes[offset] |= mask;
                } else {
                    bytes[offset] &= !mask;
                }
            } else {
                encode_value(data_type, &mut bytes[offset..], 0, value);
            }
        }
        buffer.storage.write_bytes(&bytes)?;
        Ok(buffer)
    }

    pub fn from_f32_bytes(
        frame_size: usize,
        node_shape: Vec<usize>,
        bytes: Vec<u8>,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let buffer = Self::new(frame_size, node_shape, DType::F32, host_only)?;
        let expected = frame_size
            .checked_mul(buffer.node_size)
            .and_then(|size| size.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(TensorError::InvalidDataLength)?;
        if bytes.len() != expected {
            return Err(TensorError::InvalidDataLength);
        }
        let mut storage = buffer.storage.to_bytes()?;
        for frame in 0..frame_size {
            for node in 0..buffer.node_size {
                let source = (frame * buffer.node_size + node) * std::mem::size_of::<f32>();
                let destination = buffer.value_offset(frame, node)?;
                storage[destination..destination + 4].copy_from_slice(&bytes[source..source + 4]);
            }
        }
        buffer.storage.write_bytes(&storage)?;
        Ok(buffer)
    }

    pub fn copy_f32_bytes(&self, bytes: &[u8]) -> Result<(), TensorError> {
        if self.data_type != DType::F32 {
            return Err(TensorError::UnsupportedDType(
                self.data_type.name().to_owned(),
            ));
        }
        let expected = self
            .frame_size
            .checked_mul(self.node_size)
            .and_then(|size| size.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(TensorError::InvalidDataLength)?;
        if bytes.len() != expected {
            return Err(TensorError::InvalidDataLength);
        }
        let mut storage = self.storage.to_bytes()?;
        for frame in 0..self.frame_size {
            for node in 0..self.node_size {
                let source = (frame * self.node_size + node) * std::mem::size_of::<f32>();
                let destination = self.value_offset(frame, node)?;
                storage[destination..destination + 4].copy_from_slice(&bytes[source..source + 4]);
            }
        }
        self.storage.write_bytes(&storage)?;
        Ok(())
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

    pub fn dtype(&self) -> DType {
        self.data_type
    }

    /// Return a view with a different logical node shape.
    ///
    /// FrameBuffer storage is node-major, so reshaping does not require
    /// reordering or copying any frame data. Sharing the storage is
    /// especially important for device-resident buffers: it keeps reshape
    /// entirely on the device and avoids an implicit device-to-host copy.
    pub fn reshape(&self, node_shape: Vec<usize>) -> Result<Self, TensorError> {
        if node_shape.is_empty() || node_shape.iter().any(|size| *size == 0) {
            return Err(TensorError::InvalidShape);
        }
        let node_size = node_shape
            .iter()
            .try_fold(1usize, |size, value| size.checked_mul(*value))
            .ok_or(TensorError::InvalidShape)?;
        if node_size != self.node_size {
            return Err(TensorError::InvalidShape);
        }
        Ok(Self {
            storage: self.storage.clone(),
            data_type: self.data_type,
            frame_size: self.frame_size,
            frame_stride: self.frame_stride,
            node_shape,
            node_size,
        })
    }

    pub fn is_device_available(&self) -> bool {
        self.storage.is_device_available()
    }

    /// Runs `f` with the host copy of an F32 frame buffer.
    ///
    /// The slice uses the native layout `values[node * stride + frame]`, where
    /// `stride` (in elements) is the aligned frame stride. Values for
    /// `frame >= frame_size` are padding.
    pub fn with_f32_host<R>(&self, f: impl FnOnce(&[f32], usize) -> R) -> Result<R, TensorError> {
        self.require_f32()?;
        let guard = self.storage.memory.lock_const()?;
        let bytes: &[u8] = &guard;
        // SAFETY: host memory is 32-byte aligned and holds whole f32 values.
        let values =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) };
        Ok(f(values, self.frame_stride / std::mem::size_of::<f32>()))
    }

    /// Mutable counterpart of [`FrameBuffer::with_f32_host`]. With
    /// `overwrite = true` the current contents are not synchronized from the
    /// device first, so `f` must write every value it later reads.
    pub fn with_f32_host_mut<R>(
        &self,
        overwrite: bool,
        f: impl FnOnce(&mut [f32], usize) -> R,
    ) -> Result<R, TensorError> {
        self.require_f32()?;
        let mut guard = self.storage.memory.lock(overwrite)?;
        let bytes: &mut [u8] = &mut guard;
        // SAFETY: host memory is 32-byte aligned and holds whole f32 values.
        let values = unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), bytes.len() / 4)
        };
        Ok(f(values, self.frame_stride / std::mem::size_of::<f32>()))
    }

    /// True for a BIT frame buffer (binary frames packed 8 per byte, frame
    /// `f` is bit `f % 8` of byte `f / 8`, as BinaryBrain4).
    pub fn is_bit(&self) -> bool {
        self.data_type == DType::Bit
    }

    /// The frame buffer as F32: a shallow clone when it already is F32.
    pub fn to_f32(&self) -> Result<Self, TensorError> {
        self.convert_dtype(DType::F32)
    }

    /// A BIT frame buffer as F32 with the values `lo` (bit 0) and `hi`
    /// (bit 1), on the same side. BinaryBrain4 converts BIT to FP32 as
    /// `-1` / `+1` (`BB_BINARY_LO` / `BB_BINARY_HI`) when a real-valued layer
    /// takes a BIT input.
    pub fn bit_to_f32_levels(&self, lo: f32, hi: f32) -> Result<Self, TensorError> {
        if self.data_type != DType::Bit {
            return Err(TensorError::UnsupportedDType(format!(
                "{:?}",
                self.data_type
            )));
        }
        let host_only = !self.is_device_available();
        let output = Self::new(
            self.frame_size,
            self.node_shape.clone(),
            DType::F32,
            host_only,
        )?;
        #[cfg(feature = "cuda")]
        if !host_only {
            let (x, x_stride, _) = self.binary_device_ptr()?;
            let (y, y_stride, _) = output.binary_device_mut_ptr(true)?;
            let code = unsafe {
                crate::cuda::kernels::lut::bb5_bit_to_levels(
                    x,
                    x_stride as u64,
                    y.cast(),
                    y_stride as u64,
                    self.node_size as u64,
                    self.frame_size as u64,
                    lo,
                    hi,
                )
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            return Ok(output);
        }
        let frames = self.frame_size;
        let stride = self.frame_stride;
        let guard = self.storage.memory.lock_const()?;
        let bits: &[u8] = &guard;
        output.with_f32_host_mut(true, |y, y_stride| {
            for node in 0..self.node_size {
                let row = &bits[node * stride..];
                for frame in 0..frames {
                    y[node * y_stride + frame] = if (row[frame / 8] >> (frame % 8)) & 1 != 0 {
                        hi
                    } else {
                        lo
                    };
                }
            }
        })?;
        Ok(output)
    }

    /// The frame buffer as BIT (`value > 0` is 1): a shallow clone when it
    /// already is BIT.
    pub fn to_bit(&self) -> Result<Self, TensorError> {
        self.convert_dtype(DType::Bit)
    }

    /// Converts to `dtype` on the same side (device when available). Returns
    /// a shallow clone when the type already matches.
    pub fn convert_dtype(&self, dtype: DType) -> Result<Self, TensorError> {
        if self.data_type == dtype {
            return Ok(self.clone());
        }
        let binary = |t: DType| t == DType::F32 || t == DType::Bit;
        let host_only = !self.is_device_available();
        let output = Self::new(self.frame_size, self.node_shape.clone(), dtype, host_only)?;
        if !(binary(self.data_type) && binary(dtype)) {
            let output = Self::from_values(
                self.frame_size,
                self.node_shape.clone(),
                dtype,
                self.to_vec()?,
                host_only,
            )?;
            return Ok(output);
        }
        #[cfg(feature = "cuda")]
        if !host_only {
            let (x, x_stride, x_bit) = self.binary_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            let code = unsafe {
                crate::cuda::kernels::lut::bb5_binary_convert(
                    x,
                    x_stride as u64,
                    x_bit as i32,
                    y,
                    y_stride as u64,
                    y_bit as i32,
                    self.node_size as u64,
                    self.frame_size as u64,
                )
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            return Ok(output);
        }
        let frames = self.frame_size;
        let stride = self.frame_stride;
        if self.data_type == DType::Bit {
            let guard = self.storage.memory.lock_const()?;
            let bits: &[u8] = &guard;
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..self.node_size {
                    let row = &bits[node * stride..];
                    for frame in 0..frames {
                        y[node * y_stride + frame] = ((row[frame / 8] >> (frame % 8)) & 1) as f32;
                    }
                }
            })?;
        } else {
            let mut bits = vec![0u8; output.frame_stride * self.node_size];
            self.with_f32_host(|x, x_stride| {
                for node in 0..self.node_size {
                    let row = &mut bits[node * output.frame_stride..];
                    for frame in 0..frames {
                        if x[node * x_stride + frame] > 0.0 {
                            row[frame / 8] |= 1 << (frame % 8);
                        }
                    }
                }
            })?;
            output.storage.write_bytes(&bits)?;
        }
        Ok(output)
    }

    /// Device pointer of an F32 or BIT frame buffer, its stride (F32 values
    /// or 32-bit words) and whether it is BIT.
    #[cfg(feature = "cuda")]
    pub(crate) fn binary_device_ptr(
        &self,
    ) -> Result<(*const std::ffi::c_void, usize, bool), TensorError> {
        self.require_binary()?;
        let guard = self.storage.memory.lock_device_const()?;
        Ok((guard.as_ptr().cast(), self.frame_stride / 4, self.is_bit()))
    }

    /// Mutable counterpart of [`FrameBuffer::binary_device_ptr`].
    #[cfg(feature = "cuda")]
    pub(crate) fn binary_device_mut_ptr(
        &self,
        overwrite: bool,
    ) -> Result<(*mut std::ffi::c_void, usize, bool), TensorError> {
        self.require_binary()?;
        let mut guard = self.storage.memory.lock_device(overwrite)?;
        Ok((
            guard.as_mut_ptr().cast(),
            self.frame_stride / 4,
            self.is_bit(),
        ))
    }

    #[cfg(feature = "cuda")]
    fn require_binary(&self) -> Result<(), TensorError> {
        if self.data_type == DType::F32 || self.data_type == DType::Bit {
            Ok(())
        } else {
            Err(TensorError::UnsupportedDType(
                self.data_type.name().to_owned(),
            ))
        }
    }

    fn require_f32(&self) -> Result<(), TensorError> {
        if self.data_type == DType::F32 {
            Ok(())
        } else {
            Err(TensorError::UnsupportedDType(
                self.data_type.name().to_owned(),
            ))
        }
    }

    /// Sets every value (the stride padding keeps its contents).
    pub fn fill(&self, value: f64) -> Result<(), TensorError> {
        // One read and one write of the storage (`set` per value copied the
        // whole buffer each time).
        let mut bytes = self.storage.to_bytes()?;
        for node in 0..self.node_size {
            for frame in 0..self.frame_size {
                let offset = self.value_offset(frame, node)?;
                if self.data_type == DType::Bit {
                    let mask = 1 << (frame % 8);
                    if value > 0.0 {
                        bytes[offset] |= mask;
                    } else {
                        bytes[offset] &= !mask;
                    }
                } else {
                    encode_value(self.data_type, &mut bytes[offset..], 0, value);
                }
            }
        }
        self.storage_bytes(&bytes)
    }

    pub fn get(&self, frame: usize, node: usize) -> Result<f64, TensorError> {
        let offset = self.value_offset(frame, node)?;
        let bytes = self.storage.memory.lock_const()?;
        if self.data_type == DType::Bit {
            return Ok(if bytes[offset] & (1 << (frame % 8)) != 0 {
                1.0
            } else {
                0.0
            });
        }
        Ok(decode_value(self.data_type, &bytes[offset..], 0))
    }

    pub fn set(&self, frame: usize, node: usize, value: f64) -> Result<(), TensorError> {
        let offset = self.value_offset(frame, node)?;
        // Only this value is written (the host copy becomes the current one).
        let mut bytes = self.storage.memory.lock(false)?;
        if self.data_type == DType::Bit {
            let mask = 1 << (frame % 8);
            if value > 0.0 {
                bytes[offset] |= mask;
            } else {
                bytes[offset] &= !mask;
            }
            return Ok(());
        }
        encode_value(self.data_type, &mut bytes[offset..], 0, value);
        Ok(())
    }

    pub fn to_vec(&self) -> Result<Vec<f64>, TensorError> {
        let bytes = self.storage.to_bytes()?;
        let mut values = Vec::with_capacity(self.frame_size * self.node_size);
        for frame in 0..self.frame_size {
            for node in 0..self.node_size {
                let offset = self.value_offset(frame, node)?;
                if self.data_type == DType::Bit {
                    values.push(if bytes[offset] & (1 << (frame % 8)) != 0 {
                        1.0
                    } else {
                        0.0
                    });
                } else {
                    values.push(decode_value(self.data_type, &bytes[offset..], 0));
                }
            }
        }
        Ok(values)
    }

    pub fn deep_clone(&self) -> Result<Self, TensorError> {
        Self::from_values(
            self.frame_size,
            self.node_shape.clone(),
            self.data_type,
            self.to_vec()?,
            !self.is_device_available(),
        )
    }

    pub fn frame_range(&self, offset: usize, size: usize) -> Result<Self, TensorError> {
        let end = offset.checked_add(size).ok_or(TensorError::InvalidShape)?;
        if size == 0 || end > self.frame_size {
            return Err(TensorError::InvalidShape);
        }
        let mut values = Vec::with_capacity(size * self.node_size);
        for frame in offset..end {
            for node in 0..self.node_size {
                values.push(self.get(frame, node)?);
            }
        }
        Self::from_values(
            size,
            self.node_shape.clone(),
            self.data_type,
            values,
            !self.is_device_available(),
        )
    }

    pub fn node_range(&self, offset: usize, size: usize) -> Result<Self, TensorError> {
        let end = offset.checked_add(size).ok_or(TensorError::InvalidShape)?;
        if size == 0 || end > self.node_size {
            return Err(TensorError::InvalidShape);
        }
        let table: Vec<usize> = (offset..end).collect();
        self.gather_nodes(&table, vec![size])
    }

    pub fn concatenate(&self, rhs: &Self) -> Result<Self, TensorError> {
        Self::concat_nodes(&[self, rhs], vec![self.node_size + rhs.node_size])
    }

    /// Node gather (any data type): output node `k` is node `table[k]` of
    /// `self`. The output has the same frame size and data type.
    pub fn gather_nodes(
        &self,
        table: &[usize],
        node_shape: Vec<usize>,
    ) -> Result<Self, TensorError> {
        let size = node_shape.iter().product::<usize>();
        if size != table.len() || table.iter().any(|&node| node >= self.node_size) {
            return Err(TensorError::InvalidShape);
        }
        let output = Self::new(
            self.frame_size,
            node_shape,
            self.data_type,
            !self.is_device_available(),
        )?;
        output.copy_nodes_from(0, self, Some(table), true)?;
        Ok(output)
    }

    /// Concatenates the nodes of `parts` (same frame size and data type)
    /// into a buffer of `node_shape`.
    pub fn concat_nodes(parts: &[&Self], node_shape: Vec<usize>) -> Result<Self, TensorError> {
        let first = parts.first().ok_or(TensorError::InvalidShape)?;
        let total: usize = parts.iter().map(|part| part.node_size).sum();
        if parts
            .iter()
            .any(|part| part.frame_size != first.frame_size || part.data_type != first.data_type)
            || node_shape.iter().product::<usize>() != total
        {
            return Err(TensorError::ShapeMismatch {
                lhs: first.node_shape.clone(),
                rhs: node_shape,
            });
        }
        let host_only = !parts.iter().any(|part| part.is_device_available());
        let output = Self::new(first.frame_size, node_shape, first.data_type, host_only)?;
        let mut offset = 0;
        for (index, part) in parts.iter().enumerate() {
            output.copy_nodes_from(offset, part, None, index == 0)?;
            offset += part.node_size;
        }
        Ok(output)
    }

    /// A zero-filled frame buffer (any data type), on the device unless
    /// `host_only`.
    pub fn zeros(
        frame_size: usize,
        node_shape: Vec<usize>,
        data_type: DType,
        host_only: bool,
    ) -> Result<Self, TensorError> {
        let buffer = Self::new(frame_size, node_shape, data_type, host_only)?;
        #[cfg(feature = "cuda")]
        if buffer.is_device_available() {
            let mut guard = buffer.storage.memory.lock_device(true)?;
            let bytes = buffer.node_size * buffer.frame_stride;
            // SAFETY: the device buffer holds `bytes` bytes.
            let code = unsafe {
                crate::cuda::runtime::bb5_cuda_memset(guard.as_mut_ptr().cast(), 0, bytes as u64)
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            drop(guard);
            return Ok(buffer);
        }
        buffer.storage.memory.lock(true)?.fill(0);
        Ok(buffer)
    }

    /// Keeps node `n` where `mask[n]`, zeroes the others (any data type).
    pub fn mask_nodes(&self, mask: &[bool]) -> Result<Self, TensorError> {
        if mask.len() != self.node_size {
            return Err(TensorError::InvalidShape);
        }
        let output = Self::new(
            self.frame_size,
            self.node_shape.clone(),
            self.data_type,
            !self.is_device_available(),
        )?;
        let stride = self.frame_stride;
        #[cfg(feature = "cuda")]
        if self.is_device_available() {
            let mask_memory = crate::memory::Memory::new(mask.len(), false)?;
            {
                let mut guard = mask_memory.lock(true)?;
                for (byte, &keep) in guard.iter_mut().zip(mask) {
                    *byte = u8::from(keep);
                }
            }
            let mask_guard = mask_memory.lock_device_const()?;
            let src = self.storage.memory.lock_device_const()?;
            let mut dst = output.storage.memory.lock_device(true)?;
            // SAFETY: device buffers of `node_size * stride` bytes and a
            // mask of `node_size` bytes.
            let code = unsafe {
                crate::cuda::kernels::utility::bb5_mask_nodes(
                    src.as_ptr().cast(),
                    dst.as_mut_ptr().cast(),
                    mask_guard.as_ptr(),
                    self.node_size as u64,
                    (stride / 4) as u64,
                )
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            drop(dst);
            return Ok(output);
        }
        let src = self.storage.memory.lock_const()?;
        let mut dst = output.storage.memory.lock(true)?;
        for (node, &keep) in mask.iter().enumerate() {
            let range = node * stride..(node + 1) * stride;
            if keep {
                dst[range.clone()].copy_from_slice(&src[range]);
            } else {
                dst[range].fill(0);
            }
        }
        drop(dst);
        Ok(output)
    }

    /// Copies nodes of `source` (`table`, or all nodes in order) to the
    /// nodes from `offset` of `self`. Both have the same frame layout.
    /// `overwrite`: the other nodes of `self` need not be kept.
    fn copy_nodes_from(
        &self,
        offset: usize,
        source: &Self,
        table: Option<&[usize]>,
        overwrite: bool,
    ) -> Result<(), TensorError> {
        let stride = self.frame_stride;
        let count = table.map_or(source.node_size, <[usize]>::len);
        if source.frame_stride != stride
            || source.data_type != self.data_type
            || offset + count > self.node_size
        {
            return Err(TensorError::InvalidShape);
        }
        #[cfg(feature = "cuda")]
        if self.is_device_available() && source.is_device_available() {
            let table_memory = match table {
                Some(table) => {
                    let memory = crate::memory::Memory::new(table.len().max(1) * 8, false)?;
                    {
                        let mut guard = memory.lock(true)?;
                        for (chunk, &node) in guard.as_chunks_mut::<8>().0.iter_mut().zip(table) {
                            *chunk = (node as u64).to_le_bytes();
                        }
                    }
                    Some(memory)
                }
                None => None,
            };
            let table_guard = match &table_memory {
                Some(memory) => Some(memory.lock_device_const()?),
                None => None,
            };
            let table_ptr = table_guard
                .as_ref()
                .map_or(std::ptr::null(), |guard| guard.as_ptr().cast::<u64>());
            let src = source.storage.memory.lock_device_const()?;
            let mut dst = self.storage.memory.lock_device(overwrite)?;
            // SAFETY: device buffers of `node_size * stride` bytes; the table
            // indices were checked by the callers.
            let code = unsafe {
                cuda_ops::gather_nodes(
                    src.as_ptr().cast(),
                    dst.as_mut_ptr().add(offset * stride).cast(),
                    table_ptr,
                    count,
                    stride / 4,
                )
            };
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            return Ok(());
        }
        let src = source.storage.memory.lock_const()?;
        let mut dst = self.storage.memory.lock(overwrite)?;
        for k in 0..count {
            let from = table.map_or(k, |table| table[k]);
            dst[(offset + k) * stride..(offset + k + 1) * stride]
                .copy_from_slice(&src[from * stride..(from + 1) * stride]);
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, TensorError> {
        let values = self.to_vec()?;
        let mut bytes = vec![0; self.data_type.storage_size(values.len())];
        for (index, value) in values.into_iter().enumerate() {
            encode_value(self.data_type, &mut bytes, index, value);
        }
        Ok(bytes)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, TensorError> {
        if self.frame_size != rhs.frame_size
            || self.node_shape != rhs.node_shape
            || self.data_type != rhs.data_type
        {
            return Err(TensorError::ShapeMismatch {
                lhs: self.node_shape.clone(),
                rhs: rhs.node_shape.clone(),
            });
        }
        if self.data_type == DType::F32 {
            let storage = self.storage.add(&rhs.storage)?;
            return Ok(Self {
                storage,
                data_type: self.data_type,
                frame_size: self.frame_size,
                frame_stride: self.frame_stride,
                node_shape: self.node_shape.clone(),
                node_size: self.node_size,
            });
        }
        let lhs = self.to_vec()?;
        let rhs = rhs.to_vec()?;
        Self::from_values(
            self.frame_size,
            self.node_shape.clone(),
            self.data_type,
            lhs.into_iter().zip(rhs).map(|(a, b)| a + b).collect(),
            true,
        )
    }

    /// BinaryBrain4 FrameBuffer arithmetic (`+ - * /` with a FrameBuffer of
    /// the same shape or a scalar; `reversed`: `operand op self`). The result
    /// is F32 (BIT inputs count as 0 / 1, as `to_vec`).
    pub fn arith(
        &self,
        operand: ArithOperand<'_>,
        op: ArithOp,
        reversed: bool,
    ) -> Result<Self, TensorError> {
        if let ArithOperand::Buffer(rhs) = operand
            && (self.frame_size != rhs.frame_size || self.node_size != rhs.node_size)
        {
            return Err(TensorError::ShapeMismatch {
                lhs: self.node_shape.clone(),
                rhs: rhs.node_shape.clone(),
            });
        }
        #[cfg(feature = "cuda")]
        if self.data_type == DType::F32
            && self.is_device_available()
            && match operand {
                ArithOperand::Buffer(rhs) => {
                    rhs.data_type == DType::F32
                        && rhs.is_device_available()
                        && rhs.frame_stride == self.frame_stride
                }
                ArithOperand::Scalar(_) => true,
            }
        {
            let output = Self::new(self.frame_size, self.node_shape.clone(), DType::F32, false)?;
            // `frame_stride` is in bytes.
            let size = self.node_size * (self.frame_stride / std::mem::size_of::<f32>());
            let scalar = match operand {
                ArithOperand::Scalar(value) => value as f32,
                ArithOperand::Buffer(_) => 0.0,
            };
            let code = self.with_f32_device_ptr(|lhs, _| {
                let run = |rhs: *const f32| {
                    output.with_f32_device_mut_ptr(|out, _| {
                        Ok(cuda_ops::arith_f32(
                            lhs, rhs, scalar, out, size, op as i32, reversed,
                        ))
                    })
                };
                match operand {
                    ArithOperand::Buffer(rhs) => rhs.with_f32_device_ptr(|rhs, _| run(rhs)),
                    ArithOperand::Scalar(_) => run(std::ptr::null()),
                }
            })?;
            if code != 0 {
                return Err(TensorError::Cuda { code });
            }
            return Ok(output);
        }
        let lhs = self.to_vec()?;
        let rhs = match operand {
            ArithOperand::Buffer(rhs) => rhs.to_vec()?,
            ArithOperand::Scalar(value) => vec![value; lhs.len()],
        };
        let values = lhs
            .into_iter()
            .zip(rhs)
            .map(|(a, b)| {
                let (a, b) = if reversed {
                    (b as f32, a as f32)
                } else {
                    (a as f32, b as f32)
                };
                f64::from(match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => a / b,
                })
            })
            .collect();
        Self::from_values(
            self.frame_size,
            self.node_shape.clone(),
            DType::F32,
            values,
            !self.is_device_available(),
        )
    }

    pub fn device_sync(&self) -> Result<(), TensorError> {
        self.storage.device_sync()
    }

    pub fn prefetch_device(&self) -> Result<(), TensorError> {
        self.storage.prefetch_device()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_f32_device_ptr<R>(
        &self,
        f: impl FnOnce(*const f32, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        if self.data_type != DType::F32 {
            return Err(TensorError::UnsupportedDType(
                self.data_type.name().to_owned(),
            ));
        }

        let guard = self.storage.memory.lock_device_const()?;
        let stride = self.frame_stride / std::mem::size_of::<f32>();
        f(guard.as_ptr().cast(), stride)
    }

    /// Device pointer and element stride of an F32 frame buffer.
    ///
    /// The pointer stays valid while `self` (or a clone sharing its storage)
    /// is alive and not resized. Host data is uploaded first if needed.
    #[cfg(feature = "cuda")]
    pub(crate) fn f32_device_ptr(&self) -> Result<(*const f32, usize), TensorError> {
        self.require_f32()?;
        let guard = self.storage.memory.lock_device_const()?;
        Ok((
            guard.as_ptr().cast(),
            self.frame_stride / std::mem::size_of::<f32>(),
        ))
    }

    /// Mutable device pointer of an F32 frame buffer; marks the device copy
    /// as the authoritative one. With `overwrite = true` the current contents
    /// are not uploaded first.
    #[cfg(feature = "cuda")]
    pub(crate) fn f32_device_mut_ptr(
        &self,
        overwrite: bool,
    ) -> Result<(*mut f32, usize), TensorError> {
        self.require_f32()?;
        let mut guard = self.storage.memory.lock_device(overwrite)?;
        Ok((
            guard.as_mut_ptr().cast(),
            self.frame_stride / std::mem::size_of::<f32>(),
        ))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_f32_device_mut_ptr<R>(
        &self,
        f: impl FnOnce(*mut f32, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        if self.data_type != DType::F32 {
            return Err(TensorError::UnsupportedDType(
                self.data_type.name().to_owned(),
            ));
        }
        let mut guard = self.storage.memory.lock_device(true)?;
        let stride = self.frame_stride / std::mem::size_of::<f32>();
        f(guard.as_mut_ptr().cast(), stride)
    }

    fn value_offset(&self, frame: usize, node: usize) -> Result<usize, TensorError> {
        if frame >= self.frame_size || node >= self.node_size {
            return Err(TensorError::IndexOutOfBounds);
        }
        if self.data_type == DType::Bit {
            Ok(node * self.frame_stride + frame / 8)
        } else {
            Ok(node * self.frame_stride + frame * self.data_type.byte_size())
        }
    }

    fn storage_bytes(&self, bytes: &[u8]) -> Result<(), TensorError> {
        if self.storage.dtype() == DType::F32 {
            self.storage.write_bytes(bytes)
        } else {
            self.storage.write_bytes(bytes)
        }
    }
}

fn calculate_shape(shape: &[usize]) -> Result<(usize, Vec<usize>), TensorError> {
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
    Ok((size, strides))
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

fn encode_value(dtype: DType, bytes: &mut [u8], index: usize, value: f64) {
    if dtype == DType::Bit {
        let byte = index / 8;
        let mask = 1u8 << (index % 8);
        if value > 0.0 {
            bytes[byte] |= mask;
        } else {
            bytes[byte] &= !mask;
        }
        return;
    }
    let offset = index * dtype.byte_size();
    match dtype {
        DType::Binary => bytes[offset] = if value > 0.0 { 0xff } else { 0 },
        DType::F16 => {
            bytes[offset..offset + 2].copy_from_slice(&f16::from_f64(value).to_bits().to_ne_bytes())
        }
        DType::F32 => bytes[offset..offset + 4].copy_from_slice(&(value as f32).to_ne_bytes()),
        DType::F64 => bytes[offset..offset + 8].copy_from_slice(&value.to_ne_bytes()),
        DType::I8 => bytes[offset] = value as i8 as u8,
        DType::I16 => bytes[offset..offset + 2].copy_from_slice(&(value as i16).to_ne_bytes()),
        DType::I32 => bytes[offset..offset + 4].copy_from_slice(&(value as i32).to_ne_bytes()),
        DType::I64 => bytes[offset..offset + 8].copy_from_slice(&(value as i64).to_ne_bytes()),
        DType::U8 => bytes[offset] = value as u8,
        DType::U16 => bytes[offset..offset + 2].copy_from_slice(&(value as u16).to_ne_bytes()),
        DType::U32 => bytes[offset..offset + 4].copy_from_slice(&(value as u32).to_ne_bytes()),
        DType::U64 => bytes[offset..offset + 8].copy_from_slice(&(value as u64).to_ne_bytes()),
        DType::Bit => unreachable!(),
    }
}

fn decode_value(dtype: DType, bytes: &[u8], index: usize) -> f64 {
    if dtype == DType::Bit {
        return if bytes[index / 8] & (1 << (index % 8)) != 0 {
            1.0
        } else {
            0.0
        };
    }
    let offset = index * dtype.byte_size();
    match dtype {
        DType::Binary => f64::from((bytes[offset] != 0) as u8),
        DType::F16 => {
            f16::from_bits(u16::from_ne_bytes([bytes[offset], bytes[offset + 1]])).to_f64()
        }
        DType::F32 => f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f64,
        DType::F64 => f64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap()),
        DType::I8 => bytes[offset] as i8 as f64,
        DType::I16 => i16::from_ne_bytes(bytes[offset..offset + 2].try_into().unwrap()) as f64,
        DType::I32 => i32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f64,
        DType::I64 => i64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap()) as f64,
        DType::U8 => bytes[offset] as f64,
        DType::U16 => u16::from_ne_bytes(bytes[offset..offset + 2].try_into().unwrap()) as f64,
        DType::U32 => u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f64,
        DType::U64 => u64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap()) as f64,
        DType::Bit => unreachable!(),
    }
}

fn add_encoded(dtype: DType, lhs: &[u8], rhs: &[u8], elements: usize) -> Vec<u8> {
    let mut output = vec![0; dtype.storage_size(elements)];
    for index in 0..elements {
        match dtype {
            DType::I8 => {
                output[index] = i8::from_ne_bytes([lhs[index]])
                    .wrapping_add(i8::from_ne_bytes([rhs[index]]))
                    as u8;
                continue;
            }
            DType::I16 => {
                write_bytes(
                    &mut output,
                    index,
                    2,
                    read_i16(lhs, index)
                        .wrapping_add(read_i16(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            DType::I32 => {
                write_bytes(
                    &mut output,
                    index,
                    4,
                    read_i32(lhs, index)
                        .wrapping_add(read_i32(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            DType::I64 => {
                write_bytes(
                    &mut output,
                    index,
                    8,
                    read_i64(lhs, index)
                        .wrapping_add(read_i64(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            DType::U8 => {
                output[index] = lhs[index].wrapping_add(rhs[index]);
                continue;
            }
            DType::U16 => {
                write_bytes(
                    &mut output,
                    index,
                    2,
                    read_u16(lhs, index)
                        .wrapping_add(read_u16(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            DType::U32 => {
                write_bytes(
                    &mut output,
                    index,
                    4,
                    read_u32(lhs, index)
                        .wrapping_add(read_u32(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            DType::U64 => {
                write_bytes(
                    &mut output,
                    index,
                    8,
                    read_u64(lhs, index)
                        .wrapping_add(read_u64(rhs, index))
                        .to_ne_bytes(),
                );
                continue;
            }
            _ => {}
        }
        let value = match dtype {
            _ => decode_value(dtype, lhs, index) + decode_value(dtype, rhs, index),
        };
        encode_value(dtype, &mut output, index, value);
    }
    output
}

fn write_bytes<const N: usize>(output: &mut [u8], index: usize, width: usize, bytes: [u8; N]) {
    output[index * width..index * width + width].copy_from_slice(&bytes);
}

fn read_i16(bytes: &[u8], index: usize) -> i16 {
    i16::from_ne_bytes(bytes[index * 2..index * 2 + 2].try_into().unwrap())
}

fn read_i32(bytes: &[u8], index: usize) -> i32 {
    i32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

fn read_i64(bytes: &[u8], index: usize) -> i64 {
    i64::from_ne_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
}

fn read_u16(bytes: &[u8], index: usize) -> u16 {
    u16::from_ne_bytes(bytes[index * 2..index * 2 + 2].try_into().unwrap())
}

fn read_u32(bytes: &[u8], index: usize) -> u32 {
    u32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], index: usize) -> u64 {
    u64::from_ne_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BinaryBrain4 FrameBuffer operators, on the host and the device (the
    /// device result must also leave the neighbouring allocations intact).
    #[test]
    fn frame_buffer_arithmetic_matches_binarybrain4() {
        let (frames, shape) = (37usize, vec![3usize, 2]);
        let a: Vec<f64> = (0..frames * 6).map(|i| i as f64 * 0.25 - 7.0).collect();
        let b: Vec<f64> = (0..frames * 6).map(|i| (i % 5) as f64 + 1.0).collect();
        let mut sides = vec![true];
        if FrameBuffer::new(1, vec![1], DType::F32, false)
            .unwrap()
            .is_device_available()
        {
            sides.push(false);
        }
        for host_only in sides {
            let x =
                FrameBuffer::from_values(frames, shape.clone(), DType::F32, a.clone(), host_only)
                    .unwrap();
            let y =
                FrameBuffer::from_values(frames, shape.clone(), DType::F32, b.clone(), host_only)
                    .unwrap();
            let guard =
                FrameBuffer::from_values(frames, shape.clone(), DType::F32, b.clone(), host_only)
                    .unwrap();
            for (op, f) in [
                (ArithOp::Add, (|p, q| p + q) as fn(f32, f32) -> f32),
                (ArithOp::Sub, |p, q| p - q),
                (ArithOp::Mul, |p, q| p * q),
                (ArithOp::Div, |p, q| p / q),
            ] {
                let buffer = x
                    .arith(ArithOperand::Buffer(&y), op, false)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let scalar = x
                    .arith(ArithOperand::Scalar(0.5), op, false)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let reversed = y
                    .arith(ArithOperand::Scalar(2.0), op, true)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                for i in 0..a.len() {
                    let (p, q) = (a[i] as f32, b[i] as f32);
                    assert_eq!(buffer[i], f64::from(f(p, q)), "{op:?} {host_only}");
                    assert_eq!(scalar[i], f64::from(f(p, 0.5)), "{op:?} {host_only}");
                    assert_eq!(reversed[i], f64::from(f(2.0, q)), "{op:?} {host_only}");
                }
            }
            assert_eq!(guard.to_vec().unwrap(), b);
        }
    }

    #[test]
    fn all_scalar_types_round_trip() {
        for dtype in [
            DType::Bit,
            DType::Binary,
            DType::F16,
            DType::F32,
            DType::F64,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::U16,
            DType::U32,
            DType::U64,
        ] {
            let tensor = Tensor::from_values(vec![3], dtype, vec![-2.0, 0.0, 3.0], true).unwrap();
            let values = tensor.to_vec().unwrap();
            if dtype == DType::Bit || dtype == DType::Binary {
                assert_eq!(values, vec![0.0, 0.0, 1.0]);
            } else {
                assert_eq!(values[1], 0.0);
                assert!((values[2] - 3.0).abs() < 0.01);
            }
        }
    }

    #[test]
    fn framebuffer_bit_values_are_packed() {
        let buffer = FrameBuffer::from_values(
            10,
            vec![1],
            DType::Bit,
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            true,
        )
        .unwrap();
        assert_eq!(buffer.frame_stride(), 32);
        assert_eq!(buffer.to_bytes().unwrap()[0], 0b0101_0101);
    }

    #[test]
    fn frame_buffer_fill_get_and_set() {
        for dtype in [DType::F32, DType::Bit] {
            // 11 frames: a partial BIT byte.
            let buffer = FrameBuffer::new(11, vec![3, 2], dtype, true).unwrap();
            buffer.fill(1.0).unwrap();
            assert!(buffer.to_vec().unwrap().iter().all(|&v| v == 1.0));
            buffer.set(4, 5, 0.0).unwrap();
            buffer.set(10, 0, 0.0).unwrap();
            assert_eq!(buffer.get(4, 5).unwrap(), 0.0);
            assert_eq!(buffer.get(10, 0).unwrap(), 0.0);
            assert_eq!(buffer.get(3, 5).unwrap(), 1.0);
            let ones = buffer
                .to_vec()
                .unwrap()
                .iter()
                .filter(|&&v| v == 1.0)
                .count();
            assert_eq!(ones, 11 * 6 - 2);
            buffer.fill(0.0).unwrap();
            assert!(buffer.to_vec().unwrap().iter().all(|&v| v == 0.0));
            assert!(buffer.set(11, 0, 1.0).is_err());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn frame_buffer_set_on_device_data() {
        if !crate::memory::is_device_available() {
            return;
        }
        let buffer =
            FrameBuffer::from_values(2, vec![2], DType::F32, vec![1.0, 2.0, 3.0, 4.0], false)
                .unwrap();
        let doubled = buffer.add(&buffer).unwrap(); // computed on the device
        doubled.set(1, 0, 9.0).unwrap();
        assert_eq!(doubled.to_vec().unwrap(), vec![2.0, 4.0, 9.0, 8.0]);
    }

    #[test]
    fn tensor_uses_row_major_strides() {
        let tensor = Tensor::new(vec![2, 3], true).unwrap();
        assert_eq!(tensor.strides(), &[3, 1]);
        tensor.set(&[1, 2], 7.0).unwrap();
        assert_eq!(tensor.get(&[1, 2]).unwrap(), 7.0);
    }

    #[test]
    fn tensor_reshape_and_transpose_preserve_logical_values() {
        let tensor = Tensor::from_values(
            vec![2, 3],
            DType::F32,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            true,
        )
        .unwrap();
        let reshaped = tensor.clone().reshape(vec![3, 2]).unwrap();
        assert_eq!(reshaped.get(&[2, 1]).unwrap(), 6.0);

        let transposed = tensor.transpose(vec![1, 0]).unwrap();
        assert_eq!(transposed.shape(), &[3, 2]);
        assert_eq!(
            transposed.to_vec().unwrap(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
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
    fn integer_addition_preserves_u64_storage() {
        let lhs = Tensor::from_bytes(
            vec![1],
            DType::U64,
            (18_446_744_073_709_551_000u64).to_ne_bytes().to_vec(),
            true,
        )
        .unwrap();
        let rhs = Tensor::from_values(vec![1], DType::U64, vec![7.0], true).unwrap();
        let result = lhs.add(&rhs).unwrap();
        assert_eq!(
            result.to_bytes().unwrap(),
            (18_446_744_073_709_551_007u64).to_ne_bytes()
        );
    }

    #[test]
    fn framebuffer_ranges_concatenate_and_clone() {
        let buffer = FrameBuffer::from_values(
            3,
            vec![2],
            DType::I32,
            vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            true,
        )
        .unwrap();
        assert_eq!(
            buffer.frame_range(1, 2).unwrap().to_vec().unwrap(),
            vec![10.0, 11.0, 20.0, 21.0]
        );
        assert_eq!(
            buffer.node_range(1, 1).unwrap().to_vec().unwrap(),
            vec![1.0, 11.0, 21.0]
        );

        let left = buffer.node_range(0, 1).unwrap();
        let right = buffer.node_range(1, 1).unwrap();
        let joined = left.concatenate(&right).unwrap();
        assert_eq!(joined.node_shape(), &[2]);
        assert_eq!(joined.to_vec().unwrap(), buffer.to_vec().unwrap());

        let cloned = buffer.deep_clone().unwrap();
        buffer.set(0, 0, 99.0).unwrap();
        assert_eq!(cloned.get(0, 0).unwrap(), 0.0);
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
        assert_eq!(lhs.add(&rhs).unwrap().to_vec().unwrap(), vec![5.0; 8]);
    }
}
