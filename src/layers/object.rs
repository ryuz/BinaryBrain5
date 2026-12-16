// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible object serialization (`Object::DumpObject` /
//! `LoadObject`, the `.bb_net` format).
//!
//! An object is a header (`"BB_OBJ"`, version `1` as i64, the object name as
//! a u64 length and UTF-8 bytes) followed by the object data. All integers
//! are little endian; `index_t` is i64, `bool` is one byte, `RealType` is
//! f32. Shapes (`indices_t`) are a u64 count and i64 elements.

use super::LayerError;

const TAG: &[u8; 6] = b"BB_OBJ";

pub(crate) const TYPE_FP32: i32 = 0x0120;

fn format_error(message: impl Into<String>) -> LayerError {
    LayerError::InvalidParameter(format!("object data: {}", message.into()))
}

/// Instance name of an object being written or read: the name and the
/// number of object headers seen since it was pushed. The name belongs to
/// the first object (its `Model` base comes before any nested object).
#[derive(Default)]
struct NameSlot {
    name: Option<String>,
    headers: u32,
}

/// The `Binarize` part of BinaryBrain4's activation objects.
#[derive(Clone, Debug)]
pub struct BinarizeBase {
    pub shape: Vec<usize>,
    pub th: f32,
    pub min: f32,
    pub max: f32,
    /// `(binary_low, binary_high)`; `None` in version 1 data.
    pub levels: Option<(f64, f64)>,
}

/// Writes BinaryBrain4 object data.
#[derive(Default)]
pub struct ObjectWriter {
    data: Vec<u8>,
    names: Vec<NameSlot>,
}

impl ObjectWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    pub fn bytes(&mut self, value: &[u8]) {
        self.data.extend_from_slice(value);
    }

    pub fn i64(&mut self, value: i64) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn i32(&mut self, value: i32) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn f32(&mut self, value: f32) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn f64(&mut self, value: f64) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn bool(&mut self, value: bool) {
        self.data.push(value as u8);
    }

    pub fn index(&mut self, value: usize) {
        self.i64(value as i64);
    }

    pub fn string(&mut self, value: &str) {
        self.i64(value.len() as i64);
        self.bytes(value.as_bytes());
    }

    pub fn indices(&mut self, values: &[usize]) {
        self.index(values.len());
        for &value in values {
            self.index(value);
        }
    }

    /// Object header (`Object::WriteHeader`).
    pub fn header(&mut self, name: &str) {
        if let Some(slot) = self.names.last_mut() {
            slot.headers += 1;
        }
        self.bytes(TAG);
        self.i64(1);
        self.string(name);
    }

    /// Sets the instance name of the next object (`Shared` does it): its
    /// `model_base("")` writes it. [`Self::pop_name`] ends it.
    pub fn push_name(&mut self, name: String) {
        self.names.push(NameSlot {
            name: Some(name),
            headers: 0,
        });
    }

    pub fn pop_name(&mut self) {
        self.names.pop();
    }

    /// The instance name pushed for the object being written (once).
    pub fn take_name(&mut self) -> Option<String> {
        match self.names.last_mut() {
            Some(slot) if slot.headers == 1 => slot.name.take(),
            _ => None,
        }
    }

    /// `Model::DumpObjectData`: version 1 and the model name (the pushed
    /// instance name when `name` is empty).
    pub fn model_base(&mut self, name: &str) {
        self.i64(1);
        let name = if name.is_empty() {
            self.take_name().unwrap_or_default()
        } else {
            name.to_string()
        };
        self.string(&name);
    }

    /// `Activation::DumpObjectData` (model base and the node shape).
    pub fn activation_base(&mut self, shape: &[usize]) {
        self.i64(1);
        self.model_base("");
        self.indices(shape);
    }

    /// `Binarize::DumpObjectData` (the base of BinaryBrain4's activations),
    /// version 2: the hard-tanh range and then the output levels
    /// `(binary_low, binary_high)`.
    pub fn binarize_base(
        &mut self,
        shape: &[usize],
        th: f32,
        min: f32,
        max: f32,
        levels: (f64, f64),
    ) {
        self.i64(2);
        self.activation_base(shape);
        self.bool(false); // host_only
        self.f32(th);
        self.f32(min);
        self.f32(max);
        self.f64(levels.0);
        self.f64(levels.1);
    }

    fn tensor_body(&mut self, shape: &[usize], element_size: usize, data: &[u8]) {
        let size: usize = shape.iter().product();
        debug_assert_eq!(size * element_size, data.len());
        self.i64(1); // Tensor_ version
        self.i64(0); // Object version
        self.index(0); // offset
        self.index(size);
        self.indices(shape);
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        self.indices(&strides);
        self.bytes(data);
    }

    /// `Tensor_<float>::DumpObject`.
    pub fn tensor_f32(&mut self, shape: &[usize], values: &[f32]) {
        self.header("Tensor_fp32");
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor_body(shape, 4, &data);
    }

    /// `Tensor_<int32_t>::DumpObject`.
    pub fn tensor_i32(&mut self, shape: &[usize], values: &[i32]) {
        self.header("Tensor_int32");
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor_body(shape, 4, &data);
    }

    /// `Tensor_<int8_t>::DumpObject`.
    pub fn tensor_i8(&mut self, shape: &[usize], values: &[i8]) {
        self.header("Tensor_int8");
        let data: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        self.tensor_body(shape, 1, &data);
    }

    /// `Tensor::DumpObject` of an FP32 tensor (the typed tensor without its
    /// own header follows the type code).
    /// An empty tensor (a layer before `SetInputShape`) has no type and no
    /// body, as BinaryBrain4 writes it.
    pub fn tensor_any_f32(&mut self, shape: &[usize], values: &[f32]) {
        self.header("Tensor");
        self.i64(1);
        self.i64(0);
        if values.is_empty() {
            self.i32(0);
            return;
        }
        self.i32(TYPE_FP32);
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor_body(shape, 4, &data);
    }
}

/// Reads BinaryBrain4 object data.
pub struct ObjectReader<'a> {
    data: &'a [u8],
    position: usize,
    names: Vec<NameSlot>,
}

impl<'a> ObjectReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            position: 0,
            names: Vec::new(),
        }
    }

    /// Collects the instance name of the next object (`Shared` does it);
    /// [`Self::pop_name`] returns it.
    pub fn push_name(&mut self) {
        self.names.push(NameSlot::default());
    }

    pub fn pop_name(&mut self) -> Option<String> {
        self.names.pop().and_then(|slot| slot.name)
    }

    /// Records the name read for the object being loaded.
    pub fn record_name(&mut self, name: &str) {
        if let Some(slot) = self.names.last_mut()
            && slot.headers == 1
            && slot.name.is_none()
        {
            slot.name = Some(name.to_string());
        }
    }

    /// Bytes consumed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn remaining(&self) -> &'a [u8] {
        &self.data[self.position..]
    }

    pub fn bytes(&mut self, len: usize) -> Result<&'a [u8], LayerError> {
        if self.data.len() - self.position < len {
            return Err(format_error("unexpected end of data"));
        }
        let value = &self.data[self.position..self.position + len];
        self.position += len;
        Ok(value)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], LayerError> {
        Ok(self.bytes(N)?.try_into().expect("length checked"))
    }

    pub fn i64(&mut self) -> Result<i64, LayerError> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    pub fn i32(&mut self) -> Result<i32, LayerError> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    pub fn f32(&mut self) -> Result<f32, LayerError> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    pub fn f64(&mut self) -> Result<f64, LayerError> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    pub fn bool(&mut self) -> Result<bool, LayerError> {
        Ok(self.array::<1>()?[0] != 0)
    }

    pub fn index(&mut self) -> Result<usize, LayerError> {
        let value = self.i64()?;
        usize::try_from(value).map_err(|_| format_error(format!("negative index {value}")))
    }

    pub fn string(&mut self) -> Result<String, LayerError> {
        let len = self.index()?;
        String::from_utf8(self.bytes(len)?.to_vec()).map_err(|_| format_error("invalid UTF-8"))
    }

    pub fn indices(&mut self) -> Result<Vec<usize>, LayerError> {
        let len = self.index()?;
        if len > self.data.len() {
            return Err(format_error("invalid shape length"));
        }
        (0..len).map(|_| self.index()).collect()
    }

    /// Expects a version number in `allowed`.
    pub fn version(&mut self, allowed: &[i64]) -> Result<i64, LayerError> {
        let version = self.i64()?;
        if allowed.contains(&version) {
            Ok(version)
        } else {
            Err(format_error(format!("unsupported version {version}")))
        }
    }

    /// Reads an object header and returns the object name.
    pub fn header(&mut self) -> Result<String, LayerError> {
        if let Some(slot) = self.names.last_mut() {
            slot.headers += 1;
        }
        if self.bytes(TAG.len())? != TAG {
            return Err(format_error("missing BB_OBJ tag"));
        }
        self.i64()?;
        self.string()
    }

    /// Reads the object name without consuming anything.
    pub fn peek_header(&self) -> Result<String, LayerError> {
        ObjectReader::new(self.remaining()).header()
    }

    /// Reads a header whose name must be one of `names`.
    pub fn expect_header(&mut self, names: &[&str]) -> Result<String, LayerError> {
        let name = self.header()?;
        if names.iter().any(|expected| *expected == name) {
            Ok(name)
        } else {
            Err(format_error(format!("expected {names:?}, found {name}")))
        }
    }

    /// `Model::LoadObjectData`; returns the model name.
    pub fn model_base(&mut self) -> Result<String, LayerError> {
        let name = match self.version(&[0, 1])? {
            0 => String::new(),
            _ => self.string()?,
        };
        self.record_name(&name);
        Ok(name)
    }

    /// `Activation::LoadObjectData`; returns the node shape.
    pub fn activation_base(&mut self) -> Result<Vec<usize>, LayerError> {
        self.version(&[1])?;
        self.model_base()?;
        self.indices()
    }

    /// `Binarize::LoadObjectData` (version 1, or 2 with the output levels).
    pub fn binarize_base(&mut self) -> Result<BinarizeBase, LayerError> {
        let version = self.version(&[1, 2])?;
        let shape = self.activation_base()?;
        self.bool()?; // host_only
        let (th, min, max) = (self.f32()?, self.f32()?, self.f32()?);
        let levels = if version >= 2 {
            Some((self.f64()?, self.f64()?))
        } else {
            None
        };
        Ok(BinarizeBase {
            shape,
            th,
            min,
            max,
            levels,
        })
    }

    fn tensor_body(&mut self, element_size: usize) -> Result<(Vec<usize>, &'a [u8]), LayerError> {
        self.version(&[1])?;
        self.version(&[0])?;
        let offset = self.index()?;
        let size = self.index()?;
        let shape = self.indices()?;
        let strides = self.indices()?;
        if shape.iter().product::<usize>() != size || offset != 0 || strides.len() != shape.len() {
            return Err(format_error("unsupported tensor layout"));
        }
        let len = size
            .checked_mul(element_size)
            .ok_or_else(|| format_error("tensor too large"))?;
        Ok((shape, self.bytes(len)?))
    }

    /// `Tensor_<float>::LoadObject`.
    pub fn tensor_f32(&mut self) -> Result<(Vec<usize>, Vec<f32>), LayerError> {
        self.expect_header(&["Tensor_fp32"])?;
        let (shape, data) = self.tensor_body(4)?;
        Ok((shape, decode_f32(data)))
    }

    /// `Tensor_<int32_t>::LoadObject`.
    pub fn tensor_i32(&mut self) -> Result<(Vec<usize>, Vec<i32>), LayerError> {
        self.expect_header(&["Tensor_int32"])?;
        let (shape, data) = self.tensor_body(4)?;
        Ok((
            shape,
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect(),
        ))
    }

    /// `Tensor_<int8_t>::LoadObject`.
    pub fn tensor_i8(&mut self) -> Result<(Vec<usize>, Vec<i8>), LayerError> {
        self.expect_header(&["Tensor_int8"])?;
        let (shape, data) = self.tensor_body(1)?;
        Ok((shape, data.iter().map(|&b| b as i8).collect()))
    }

    /// `Tensor::LoadObject` holding FP32 values.
    pub fn tensor_any_f32(&mut self) -> Result<(Vec<usize>, Vec<f32>), LayerError> {
        self.expect_header(&["Tensor"])?;
        self.version(&[1])?;
        self.version(&[0])?;
        let dtype = self.i32()?;
        if dtype == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if dtype != TYPE_FP32 {
            return Err(format_error(format!(
                "expected an FP32 tensor, found type {dtype:#x}"
            )));
        }
        let (shape, data) = self.tensor_body(4)?;
        Ok((shape, decode_f32(data)))
    }
}

fn decode_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// BinaryBrain4's type name of a binary signal (`bit` or `fp32`).
pub(crate) fn binary_type_name(bit: bool) -> &'static str {
    if bit { "bit" } else { "fp32" }
}

/// Parses `<prefix><bin>_fp32` and returns whether `<bin>` is `bit`.
pub(crate) fn parse_binary_name(name: &str, prefix: &str) -> Result<bool, LayerError> {
    match name.strip_prefix(prefix) {
        Some("bit_fp32") => Ok(true),
        Some("fp32_fp32") => Ok(false),
        _ => Err(format_error(format!(
            "unsupported object {name} (expected {prefix}bit_fp32 or {prefix}fp32_fp32)"
        ))),
    }
}

pub(crate) fn check_shape(
    what: &str,
    expected: &[usize],
    actual: &[usize],
) -> Result<(), LayerError> {
    if !expected.is_empty() && expected != actual {
        return Err(format_error(format!(
            "{what}: shape {actual:?} does not match the layer ({expected:?})"
        )));
    }
    Ok(())
}

pub(crate) fn unsupported(layer: &str) -> LayerError {
    LayerError::InvalidParameter(format!(
        "{layer} does not support BinaryBrain4 object serialization"
    ))
}
