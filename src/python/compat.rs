// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible helpers of the Python `Tensor` / `FrameBuffer`
//! classes: data type codes, the object format of both and the arithmetic of
//! `Tensor`.

use crate::layers::{LayerError, ObjectReader, ObjectWriter};
use crate::tensor::{DType, FrameBuffer, Tensor};

/// BinaryBrain4 `DType` code of `dtype`.
pub(super) fn dtype_code(dtype: DType) -> u32 {
    match dtype {
        DType::Bit => 0x0001,
        DType::Binary => 0x0002,
        DType::F16 => 0x0110,
        DType::F32 => 0x0120,
        DType::F64 => 0x0140,
        DType::I8 => 0x0208,
        DType::I16 => 0x0210,
        DType::I32 => 0x0220,
        DType::I64 => 0x0240,
        DType::U8 => 0x0308,
        DType::U16 => 0x0310,
        DType::U32 => 0x0320,
        DType::U64 => 0x0340,
    }
}

/// The data type of a BinaryBrain4 `DType` code.
pub(super) fn dtype_from_code(code: u32) -> Option<DType> {
    [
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
    ]
    .into_iter()
    .find(|&dtype| dtype_code(dtype) == code)
}

/// BinaryBrain4 `FrameBuffer::CalcFrameStride`: bytes per node, a multiple
/// of 32 bytes.
pub(super) fn frame_stride_bytes(dtype: DType, frame_size: usize) -> usize {
    (frame_size * dtype.bit_size()).div_ceil(256) * 32
}

fn format_error(message: impl Into<String>) -> LayerError {
    LayerError::InvalidParameter(message.into())
}

/// Little-endian bytes of `values` as `dtype` (not BIT; BINARY is a byte).
fn encode(dtype: DType, values: &[f64]) -> Result<Vec<u8>, LayerError> {
    let mut bytes = Vec::with_capacity(values.len() * dtype.byte_size());
    for &v in values {
        match dtype {
            DType::F32 => bytes.extend_from_slice(&(v as f32).to_le_bytes()),
            DType::F64 => bytes.extend_from_slice(&v.to_le_bytes()),
            DType::I8 => bytes.extend_from_slice(&(v as i8).to_le_bytes()),
            DType::I16 => bytes.extend_from_slice(&(v as i16).to_le_bytes()),
            DType::I32 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
            DType::I64 => bytes.extend_from_slice(&(v as i64).to_le_bytes()),
            DType::U8 | DType::Binary => bytes.push(v as u8),
            DType::U16 => bytes.extend_from_slice(&(v as u16).to_le_bytes()),
            DType::U32 => bytes.extend_from_slice(&(v as u32).to_le_bytes()),
            DType::U64 => bytes.extend_from_slice(&(v as u64).to_le_bytes()),
            DType::Bit | DType::F16 => {
                return Err(format_error(format!("cannot save {} data", dtype.name())));
            }
        }
    }
    Ok(bytes)
}

/// The values of little-endian `bytes` of `dtype` (inverse of [`encode`]).
fn decode(dtype: DType, bytes: &[u8]) -> Result<Vec<f64>, LayerError> {
    let size = dtype.byte_size();
    let chunks = bytes.chunks_exact(size);
    let value = |c: &[u8]| -> Result<f64, LayerError> {
        Ok(match dtype {
            DType::F32 => f32::from_le_bytes(c.try_into().expect("4 bytes")) as f64,
            DType::F64 => f64::from_le_bytes(c.try_into().expect("8 bytes")),
            DType::I8 => c[0] as i8 as f64,
            DType::I16 => i16::from_le_bytes(c.try_into().expect("2 bytes")) as f64,
            DType::I32 => i32::from_le_bytes(c.try_into().expect("4 bytes")) as f64,
            DType::I64 => i64::from_le_bytes(c.try_into().expect("8 bytes")) as f64,
            DType::U8 | DType::Binary => c[0] as f64,
            DType::U16 => u16::from_le_bytes(c.try_into().expect("2 bytes")) as f64,
            DType::U32 => u32::from_le_bytes(c.try_into().expect("4 bytes")) as f64,
            DType::U64 => u64::from_le_bytes(c.try_into().expect("8 bytes")) as f64,
            DType::Bit | DType::F16 => {
                return Err(format_error(format!("cannot load {} data", dtype.name())));
            }
        })
    };
    chunks.map(value).collect()
}

/// Row-major strides (in elements) of `shape`.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// BinaryBrain4 `Tensor::DumpObject` of row-major data.
fn write_tensor(writer: &mut ObjectWriter, dtype: DType, shape: &[usize], data: &[u8]) {
    let size = shape.iter().product::<usize>();
    writer.header("Tensor");
    writer.i64(1); // version
    writer.i64(0); // Object
    writer.i32(dtype_code(dtype) as i32);
    writer.i64(1); // Tensor_<T> version
    writer.i64(0); // Object
    writer.index(0); // offset
    writer.index(size);
    writer.indices(shape);
    writer.indices(&row_major_strides(shape));
    writer.bytes(data);
}

/// Reads a `Tensor` object: its data type, shape and row-major bytes.
fn read_tensor(reader: &mut ObjectReader<'_>) -> Result<(DType, Vec<usize>, Vec<u8>), LayerError> {
    reader.expect_header(&["Tensor"])?;
    reader.version(&[1])?;
    reader.version(&[0])?;
    let code = reader.i32()? as u32;
    let dtype =
        dtype_from_code(code).ok_or_else(|| format_error(format!("unknown dtype {code:#x}")))?;
    reader.version(&[1])?;
    reader.version(&[0])?;
    let offset = reader.index()?;
    let size = reader.index()?;
    let shape = reader.indices()?;
    let strides = reader.indices()?;
    if offset != 0
        || shape.iter().product::<usize>() != size
        || strides != row_major_strides(&shape)
    {
        return Err(format_error("unsupported Tensor layout"));
    }
    let data = reader.bytes(size * dtype.byte_size())?.to_vec();
    Ok((dtype, shape, data))
}

/// `tensor` in BinaryBrain4's object format.
pub(super) fn dump_tensor(tensor: &Tensor) -> Result<Vec<u8>, LayerError> {
    let data = encode(tensor.dtype(), &tensor.to_vec()?)?;
    let mut writer = ObjectWriter::new();
    write_tensor(&mut writer, tensor.dtype(), tensor.shape(), &data);
    Ok(writer.into_bytes())
}

/// A tensor saved by [`dump_tensor`] (or BinaryBrain4) and the bytes used.
pub(super) fn load_tensor(data: &[u8], host_only: bool) -> Result<(Tensor, usize), LayerError> {
    let mut reader = ObjectReader::new(data);
    let (dtype, shape, bytes) = read_tensor(&mut reader)?;
    let tensor = Tensor::from_values(shape, dtype, decode(dtype, &bytes)?, host_only)?;
    Ok((tensor, reader.position()))
}

/// `buffer` in BinaryBrain4's object format: node-major rows of
/// [`frame_stride_bytes`] (BIT packed little-endian, padding zero).
pub(super) fn dump_frame_buffer(buffer: &FrameBuffer) -> Result<Vec<u8>, LayerError> {
    let dtype = buffer.dtype();
    let frames = buffer.frame_size();
    let nodes = buffer.node_size();
    let stride = frame_stride_bytes(dtype, frames);
    let values = buffer.to_vec()?; // frame-major
    let mut data = vec![0u8; nodes * stride];
    for node in 0..nodes {
        let row = &mut data[node * stride..(node + 1) * stride];
        let column = (0..frames).map(|frame| values[frame * nodes + node]);
        if dtype == DType::Bit {
            for (frame, v) in column.enumerate() {
                if v != 0.0 {
                    row[frame / 8] |= 1 << (frame % 8);
                }
            }
        } else {
            let bytes = encode(dtype, &column.collect::<Vec<_>>())?;
            row[..bytes.len()].copy_from_slice(&bytes);
        }
    }
    // BIT / BINARY are kept as UINT8 rows.
    let (tensor_dtype, elements) = match dtype {
        DType::Bit | DType::Binary => (DType::U8, stride),
        _ => (dtype, stride / dtype.byte_size()),
    };
    let mut shape = buffer.node_shape().to_vec();
    shape.push(elements);

    let mut writer = ObjectWriter::new();
    writer.header("FrameBuffer");
    writer.i64(1); // version
    writer.i64(0); // Object
    writer.i32(dtype_code(dtype) as i32);
    writer.index(frames);
    writer.index(stride);
    writer.indices(buffer.node_shape());
    write_tensor(&mut writer, tensor_dtype, &shape, &data);
    Ok(writer.into_bytes())
}

/// A frame buffer saved by [`dump_frame_buffer`] (or BinaryBrain4) and the
/// bytes used.
pub(super) fn load_frame_buffer(
    data: &[u8],
    host_only: bool,
) -> Result<(FrameBuffer, usize), LayerError> {
    let mut reader = ObjectReader::new(data);
    reader.expect_header(&["FrameBuffer"])?;
    reader.version(&[1])?;
    reader.version(&[0])?;
    let code = reader.i32()? as u32;
    let dtype =
        dtype_from_code(code).ok_or_else(|| format_error(format!("unknown dtype {code:#x}")))?;
    let frames = reader.index()?;
    let stride = reader.index()?;
    let node_shape = reader.indices()?;
    let (_, _, bytes) = read_tensor(&mut reader)?;
    let nodes = node_shape.iter().product::<usize>();
    if stride < dtype.storage_size(frames) || bytes.len() != nodes * stride {
        return Err(format_error("FrameBuffer data size mismatch"));
    }
    let mut values = vec![0.0; frames * nodes];
    for node in 0..nodes {
        let row = &bytes[node * stride..(node + 1) * stride];
        let column = if dtype == DType::Bit {
            (0..frames)
                .map(|f| ((row[f / 8] >> (f % 8)) & 1) as f64)
                .collect()
        } else {
            decode(dtype, &row[..frames * dtype.byte_size()])?
        };
        for (frame, v) in column.into_iter().enumerate() {
            values[frame * nodes + node] = v;
        }
    }
    let buffer = FrameBuffer::from_values(frames, node_shape, dtype, values, host_only)?;
    Ok((buffer, reader.position()))
}

/// BinaryBrain4 `quantize`: clamps to the `bits`-bit signed range shifted by
/// `offset` and rounds to multiples of `scale` (default `1 / 2^(bits-1)`).
/// `single` computes in `f32` as BinaryBrain4 does for FP32 data.
pub(super) fn quantize(values: &mut [f64], bits: i32, scale: f64, offset: i32, single: bool) {
    let int_lo = -(1i64 << (bits - 1)) - offset as i64;
    let int_hi = (1i64 << (bits - 1)) - 1 - offset as i64;
    if single {
        let scale = if scale <= 0.0 {
            1.0 / (1i64 << (bits - 1)) as f32
        } else {
            scale as f32
        };
        let (lo, hi) = (int_lo as f32 * scale, int_hi as f32 * scale);
        for v in values {
            let clamped = (*v as f32).max(lo).min(hi);
            *v = ((clamped / scale + 0.5).floor() as i32 as f32 * scale) as f64;
        }
    } else {
        let scale = if scale <= 0.0 {
            1.0 / (1i64 << (bits - 1)) as f64
        } else {
            scale
        };
        let (lo, hi) = (int_lo as f64 * scale, int_hi as f64 * scale);
        for v in values {
            let clamped = v.max(lo).min(hi);
            *v = (clamped / scale + 0.5).floor() * scale;
        }
    }
}
