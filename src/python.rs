// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

use crate::data::MnistDataset;
use crate::loss::{
    LossBinaryCrossEntropy, LossCrossEntropy, LossMeanSquaredError, LossSigmoidCrossEntropy,
    LossSoftmaxCrossEntropy,
};
use crate::metrics::{
    MetricsBinaryCategoricalAccuracy, MetricsCategoricalAccuracy, MetricsMeanSquaredError,
};
use crate::tensor::{DType, FrameBuffer, Tensor};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

mod compat;
mod layers;

fn convert_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn dtype_from_numpy(array: &Bound<'_, PyAny>, requested: Option<String>) -> PyResult<DType> {
    let name = requested.unwrap_or(
        array
            .getattr("dtype")?
            .getattr("name")?
            .extract::<String>()?,
    );
    DType::from_name(&name).map_err(convert_error)
}

fn numpy_values(array: &Bound<'_, PyAny>, dtype: DType) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
    let size = shape.iter().product::<usize>();
    let converted = array.call_method1("astype", ("float64",))?;
    let flat = converted.call_method1("reshape", (size,))?;
    let values = flat.call_method0("tolist")?.extract::<Vec<f64>>()?;
    if values.len() != size {
        return Err(PyValueError::new_err(format!(
            "NumPy data length {} does not match shape {:?} for {}",
            values.len(),
            shape,
            dtype.name()
        )));
    }
    Ok((shape, values))
}

fn values_to_numpy<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    shape: &[usize],
    dtype: DType,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let array = numpy.getattr("array")?.call1((values,))?;
    let array = array.call_method1("astype", (dtype.numpy_name(),))?;
    Ok(array.call_method1("reshape", (shape,))?)
}

#[pyclass(module = "binarybrain5", name = "Tensor")]
pub struct PyTensor {
    inner: Tensor,
}

#[pyclass(module = "binarybrain5", name = "MnistDataset")]
pub struct PyMnistDataset {
    inner: MnistDataset,
}

#[pymethods]
impl PyMnistDataset {
    #[new]
    fn new(images_path: &str, labels_path: &str) -> PyResult<Self> {
        let compressed = images_path.ends_with(".gz") || labels_path.ends_with(".gz");
        let inner = if compressed {
            MnistDataset::from_gzip_idx(images_path, labels_path)
        } else {
            MnistDataset::from_idx(images_path, labels_path)
        }
        .map_err(convert_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    #[getter]
    fn columns(&self) -> usize {
        self.inner.columns()
    }

    fn image<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        values_to_numpy(
            py,
            self.inner
                .image(index)
                .map_err(convert_error)?
                .iter()
                .map(|value| f64::from(*value))
                .collect(),
            &[self.inner.rows(), self.inner.columns()],
            DType::F32,
        )
    }

    fn label(&self, index: usize) -> PyResult<u8> {
        self.inner.label(index).map_err(convert_error)
    }

    fn batch(&self, indices: Vec<usize>) -> PyResult<(PyFrameBuffer, Vec<u32>)> {
        let (inner, labels) = self.inner.batch(&indices).map_err(convert_error)?;
        Ok((
            PyFrameBuffer { inner },
            labels.into_iter().map(u32::from).collect(),
        ))
    }
}

#[pymethods]
impl PyTensor {
    /// `Tensor(shape, dtype=DType.FP32, host_only=False)`; `dtype` is a
    /// BinaryBrain4 `DType` or a name (`"f32"`, ...).
    #[new]
    #[pyo3(signature = (shape, dtype=None, host_only=false))]
    fn new(shape: Vec<usize>, dtype: Option<&Bound<'_, PyAny>>, host_only: bool) -> PyResult<Self> {
        Ok(Self {
            inner: Tensor::with_dtype(shape, dtype_arg(dtype)?, host_only)
                .map_err(convert_error)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (array, dtype=None, host_only=false))]
    fn from_numpy(
        array: &Bound<'_, PyAny>,
        dtype: Option<String>,
        host_only: bool,
    ) -> PyResult<Self> {
        let dtype = dtype_from_numpy(array, dtype)?;
        let (shape, values) = numpy_values(array, dtype)?;
        Ok(Self {
            inner: Tensor::from_values(shape, dtype, values, host_only).map_err(convert_error)?,
        })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    #[getter]
    fn strides(&self) -> Vec<usize> {
        self.inner.strides().to_vec()
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.size()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    #[getter]
    fn device_available(&self) -> bool {
        self.inner.is_device_available()
    }

    fn fill(&self, value: f64) -> PyResult<()> {
        self.inner.fill(value).map_err(convert_error)
    }

    fn get(&self, indices: Vec<usize>) -> PyResult<f64> {
        self.inner.get(&indices).map_err(convert_error)
    }

    fn set(&self, indices: Vec<usize>, value: f64) -> PyResult<()> {
        self.inner.set(&indices, value).map_err(convert_error)
    }

    fn add(&self, rhs: &PyTensor) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add(&rhs.inner).map_err(convert_error)?,
        })
    }

    fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.clone().reshape(shape).map_err(convert_error)?,
        })
    }

    fn transpose(&self, axes: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.transpose(axes).map_err(convert_error)?,
        })
    }

    // BinaryBrain4 operators: a Tensor of the same size or a number.
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, |a, b| a + b, false)
    }
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, |a, b| a - b, false)
    }
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, |a, b| a * b, false)
    }
    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, |a, b| a / b, false)
    }
    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, |a, b| a + b, true)
    }
    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, |a, b| a - b, true)
    }
    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, |a, b| a * b, true)
    }
    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, |a, b| a / b, true)
    }
    fn __iadd__(&mut self, rhs: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner = self.arith(rhs, |a, b| a + b, false)?.inner;
        Ok(())
    }
    fn __isub__(&mut self, rhs: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner = self.arith(rhs, |a, b| a - b, false)?.inner;
        Ok(())
    }
    fn __imul__(&mut self, rhs: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner = self.arith(rhs, |a, b| a * b, false)?.inner;
        Ok(())
    }
    fn __itruediv__(&mut self, rhs: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner = self.arith(rhs, |a, b| a / b, false)?.inner;
        Ok(())
    }

    // ---- BinaryBrain4 compatible methods ----

    /// The BinaryBrain4 `DType` code.
    fn get_type(&self) -> u32 {
        compat::dtype_code(self.inner.dtype())
    }

    fn is_host_only(&self) -> PyResult<bool> {
        self.inner.is_host_only().map_err(convert_error)
    }

    /// The values as a NumPy array of the tensor's shape.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)
    }

    /// Copies `array` (same shape) into the tensor.
    fn set_numpy(&mut self, array: &Bound<'_, PyAny>) -> PyResult<()> {
        let (shape, values) = numpy_values(array, self.inner.dtype())?;
        if shape != self.inner.shape() {
            return Err(PyValueError::new_err(format!(
                "NumPy shape {shape:?} does not match Tensor shape {:?}",
                self.inner.shape()
            )));
        }
        self.store(values)
    }

    fn fill_zero(&self) -> PyResult<()> {
        self.fill(0.0)
    }

    /// `True` when a value is NaN.
    fn isnan(&self) -> PyResult<bool> {
        Ok(self.values()?.iter().any(|v| v.is_nan()))
    }

    fn min(&self) -> PyResult<f64> {
        Ok(self.values()?.into_iter().fold(f64::INFINITY, f64::min))
    }

    fn max(&self) -> PyResult<f64> {
        Ok(self.values()?.into_iter().fold(f64::NEG_INFINITY, f64::max))
    }

    fn sum(&self) -> PyResult<f64> {
        Ok(self.values()?.iter().sum())
    }

    fn mean(&self) -> PyResult<f64> {
        Ok(self.sum()? / self.inner.size() as f64)
    }

    /// The variance (BinaryBrain4 returns the mean of squares; issue 37).
    fn var(&self) -> PyResult<f64> {
        let mean = self.mean()?;
        let values = self.values()?;
        Ok(values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64)
    }

    fn std(&self) -> PyResult<f64> {
        Ok(self.var()?.sqrt())
    }

    /// BinaryBrain4 `quantize`: a new tensor of `bits`-bit signed steps of
    /// `scale` (default `1 / 2^(bits-1)`).
    #[pyo3(signature = (bits, scale=0.0, offset=0))]
    fn quantize(&self, bits: i32, scale: f64, offset: i32) -> PyResult<Self> {
        let mut values = self.values()?;
        compat::quantize(
            &mut values,
            bits,
            scale,
            offset,
            self.inner.dtype() == DType::F32,
        );
        self.with_values(values)
    }

    fn clamp_inplace(&mut self, a: f64, b: f64) -> PyResult<()> {
        let values = self
            .values()?
            .into_iter()
            .map(|v| v.max(a).min(b))
            .collect();
        self.store(values)
    }

    fn sqrt_inplace(&mut self) -> PyResult<()> {
        let values = self.values()?.into_iter().map(f64::sqrt).collect();
        self.store(values)
    }

    fn exp_inplace(&mut self) -> PyResult<()> {
        let values = self.values()?.into_iter().map(f64::exp).collect();
        self.store(values)
    }

    /// Serializes the tensor in BinaryBrain4's object format.
    fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let data = compat::dump_tensor(&self.inner).map_err(convert_error)?;
        Ok(pyo3::types::PyBytes::new(py, &data))
    }

    /// Replaces the tensor by data written by `dumps` and returns the bytes
    /// that follow it.
    fn loads<'py>(
        &mut self,
        py: Python<'py>,
        data: &[u8],
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let host_only = self.inner.is_host_only().map_err(convert_error)?;
        let (tensor, used) = compat::load_tensor(data, host_only).map_err(convert_error)?;
        self.inner = tensor;
        Ok(pyo3::types::PyBytes::new(py, &data[used..]))
    }

    fn dump(&self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
        write_file(&filename, self.dumps(py)?.as_bytes())
    }

    fn load(&mut self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
        let data = read_file(&filename)?;
        warn_trailing(&self.loads(py, &data)?);
        Ok(())
    }

    fn get_object_name(&self) -> &'static str {
        "Tensor"
    }

    fn to_list(&self) -> PyResult<Vec<f64>> {
        self.inner.to_vec().map_err(convert_error)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        values_to_numpy(
            py,
            self.inner.to_vec().map_err(convert_error)?,
            self.inner.shape(),
            self.inner.dtype(),
        )
    }

    fn synchronize(&self) -> PyResult<()> {
        self.inner.device_sync().map_err(convert_error)
    }

    fn prefetch_device(&self) -> PyResult<()> {
        self.inner.prefetch_device().map_err(convert_error)
    }
}

impl PyTensor {
    fn values(&self) -> PyResult<Vec<f64>> {
        self.inner.to_vec().map_err(convert_error)
    }

    /// A tensor of this shape, type and memory kind holding `values`.
    fn with_values(&self, values: Vec<f64>) -> PyResult<Self> {
        let host_only = self.inner.is_host_only().map_err(convert_error)?;
        Ok(Self {
            inner: Tensor::from_values(
                self.inner.shape().to_vec(),
                self.inner.dtype(),
                values,
                host_only,
            )
            .map_err(convert_error)?,
        })
    }

    fn store(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner = self.with_values(values)?.inner;
        Ok(())
    }

    /// `self op other` (`other op self` when `reversed`) element by element;
    /// `other` is a tensor of the same size or a number.
    fn arith(
        &self,
        other: &Bound<'_, PyAny>,
        op: impl Fn(f64, f64) -> f64,
        reversed: bool,
    ) -> PyResult<Self> {
        let lhs = self.values()?;
        let rhs = if let Ok(tensor) = other.extract::<PyRef<'_, PyTensor>>() {
            let rhs = tensor.values()?;
            if rhs.len() != lhs.len() {
                return Err(PyValueError::new_err("Tensor sizes differ"));
            }
            rhs
        } else {
            vec![other.extract::<f64>()?; lhs.len()]
        };
        let rounded = |v: f64| {
            if self.inner.dtype() == DType::F32 {
                v as f32 as f64
            } else {
                v
            }
        };
        let values = lhs
            .into_iter()
            .zip(rhs)
            .map(|(a, b)| rounded(if reversed { op(b, a) } else { op(a, b) }))
            .collect();
        self.with_values(values)
    }
}

/// A loss function / metrics object: its name and an empty `Object`.
fn stateless_dump(name: &str) -> Vec<u8> {
    let mut writer = crate::layers::ObjectWriter::new();
    writer.header(name);
    writer.i64(0);
    writer.into_bytes()
}

fn stateless_load(name: &str, data: &[u8]) -> PyResult<usize> {
    let mut reader = crate::layers::ObjectReader::new(data);
    reader.expect_header(&[name]).map_err(convert_error)?;
    reader.version(&[0]).map_err(convert_error)?;
    Ok(reader.position())
}

fn write_file(filename: &std::path::Path, data: &[u8]) -> PyResult<()> {
    std::fs::write(filename, data)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("{}: {e}", filename.display())))
}

fn read_file(filename: &std::path::Path) -> PyResult<Vec<u8>> {
    std::fs::read(filename)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("{}: {e}", filename.display())))
}

/// BinaryBrain4's warning when a file holds more than one object.
fn warn_trailing(rest: &Bound<'_, pyo3::types::PyBytes>) {
    if !rest.as_bytes().is_empty() {
        println!("[Model.loads] warrning: data is too long");
    }
}

#[pyclass(module = "binarybrain5", name = "FrameBuffer")]
pub struct PyFrameBuffer {
    inner: FrameBuffer,
}

/// A data type given as a BinaryBrain4 `DType` (or its code) or a name.
fn dtype_arg(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<DType> {
    let Some(dtype) = dtype.filter(|d| !d.is_none()) else {
        return Ok(DType::F32);
    };
    if let Ok(code) = dtype.extract::<u32>() {
        let name = match code {
            0x0001 => "bit",
            0x0002 => "binary",
            0x0110 => "f16",
            0x0120 => "f32",
            0x0140 => "f64",
            0x0208 => "i8",
            0x0210 => "i16",
            0x0220 => "i32",
            0x0240 => "i64",
            0x0308 => "u8",
            0x0310 => "u16",
            0x0320 => "u32",
            0x0340 => "u64",
            _ => return Err(PyValueError::new_err(format!("unknown dtype {code:#x}"))),
        };
        return DType::from_name(name).map_err(convert_error);
    }
    DType::from_name(&dtype.extract::<String>()?).map_err(convert_error)
}

#[pymethods]
impl PyFrameBuffer {
    /// `FrameBuffer(frame_size, shape, dtype=DType.FP32, host_only=False)` as
    /// BinaryBrain4; `dtype` may also be a name (`"f32"`, `"bit"`, ...) and
    /// `node_shape` is an alias of `shape`. Empty buffers (BinaryBrain4's
    /// `FrameBuffer()`) are not supported.
    #[new]
    #[pyo3(signature = (frame_size, shape=None, dtype=None, host_only=false, *, node_shape=None))]
    fn new(
        frame_size: usize,
        shape: Option<Vec<usize>>,
        dtype: Option<&Bound<'_, PyAny>>,
        host_only: bool,
        node_shape: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let shape = match (shape, node_shape) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("give either shape or node_shape"));
            }
            (shape, node_shape) => shape
                .or(node_shape)
                .ok_or_else(|| PyValueError::new_err("FrameBuffer needs a shape"))?,
        };
        Ok(Self {
            inner: FrameBuffer::new(frame_size, shape, dtype_arg(dtype)?, host_only)
                .map_err(convert_error)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (array, dtype=None, host_only=false))]
    fn from_numpy(
        array: &Bound<'_, PyAny>,
        dtype: Option<String>,
        host_only: bool,
    ) -> PyResult<Self> {
        let dtype = dtype_from_numpy(array, dtype)?;
        let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
        if shape.len() < 2 {
            return Err(PyValueError::new_err(
                "FrameBuffer NumPy input must have shape (frames, nodes...)",
            ));
        }
        let frame_size = shape[0];
        let node_shape = shape[1..].to_vec();
        if dtype == DType::F32 {
            let converted = array.call_method1("astype", ("float32",))?;
            let bytes = converted.call_method0("tobytes")?.extract::<Vec<u8>>()?;
            return Ok(Self {
                inner: FrameBuffer::from_f32_bytes(frame_size, node_shape, bytes, host_only)
                    .map_err(convert_error)?,
            });
        }
        let (_, values) = numpy_values(array, dtype)?;
        Ok(Self {
            inner: FrameBuffer::from_values(frame_size, node_shape, dtype, values, host_only)
                .map_err(convert_error)?,
        })
    }

    #[getter]
    fn frame_size(&self) -> usize {
        self.inner.frame_size()
    }

    #[getter]
    fn frame_stride(&self) -> usize {
        self.inner.frame_stride()
    }

    #[getter]
    fn node_shape(&self) -> Vec<usize> {
        self.inner.node_shape().to_vec()
    }

    #[getter]
    fn node_size(&self) -> usize {
        self.inner.node_size()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    #[getter]
    fn device_available(&self) -> bool {
        self.inner.is_device_available()
    }

    fn fill(&self, value: f64) -> PyResult<()> {
        self.inner.fill(value).map_err(convert_error)
    }

    fn get(&self, frame: usize, node: usize) -> PyResult<f64> {
        self.inner.get(frame, node).map_err(convert_error)
    }

    fn set(&self, frame: usize, node: usize, value: f64) -> PyResult<()> {
        self.inner.set(frame, node, value).map_err(convert_error)
    }

    fn add(&self, rhs: &PyFrameBuffer) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add(&rhs.inner).map_err(convert_error)?,
        })
    }

    fn clone_buffer(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.deep_clone().map_err(convert_error)?,
        })
    }

    fn frame_range(&self, offset: usize, size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .frame_range(offset, size)
                .map_err(convert_error)?,
        })
    }

    fn node_range(&self, offset: usize, size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.node_range(offset, size).map_err(convert_error)?,
        })
    }

    fn concatenate(&self, rhs: &PyFrameBuffer) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.concatenate(&rhs.inner).map_err(convert_error)?,
        })
    }

    // BinaryBrain4 operators: a FrameBuffer of the same shape or a number.
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, crate::tensor::ArithOp::Add, false)
    }
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, crate::tensor::ArithOp::Sub, false)
    }
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, crate::tensor::ArithOp::Mul, false)
    }
    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(rhs, crate::tensor::ArithOp::Div, false)
    }
    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, crate::tensor::ArithOp::Add, true)
    }
    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, crate::tensor::ArithOp::Sub, true)
    }
    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, crate::tensor::ArithOp::Mul, true)
    }
    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.arith(lhs, crate::tensor::ArithOp::Div, true)
    }

    fn to_list(&self) -> PyResult<Vec<f64>> {
        self.inner.to_vec().map_err(convert_error)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut shape = vec![self.inner.frame_size()];
        shape.extend_from_slice(self.inner.node_shape());
        if self.inner.dtype() == DType::F32 {
            // Fast path: transpose the node-major storage to frame-major bytes.
            let frames = self.inner.frame_size();
            let nodes = self.inner.node_size();
            let bytes = self
                .inner
                .with_f32_host(|values, stride| {
                    let mut bytes = Vec::with_capacity(frames * nodes * 4);
                    for frame in 0..frames {
                        for node in 0..nodes {
                            bytes.extend_from_slice(&values[node * stride + frame].to_ne_bytes());
                        }
                    }
                    bytes
                })
                .map_err(convert_error)?;
            let numpy = PyModule::import(py, "numpy")?;
            let array = numpy
                .getattr("frombuffer")?
                .call1((pyo3::types::PyBytes::new(py, &bytes), "float32"))?;
            return array.call_method1("reshape", (shape,));
        }
        values_to_numpy(
            py,
            self.inner.to_vec().map_err(convert_error)?,
            &shape,
            self.inner.dtype(),
        )
    }

    fn synchronize(&self) -> PyResult<()> {
        self.inner.device_sync().map_err(convert_error)
    }

    fn prefetch_device(&self) -> PyResult<()> {
        self.inner.prefetch_device().map_err(convert_error)
    }

    // ---- BinaryBrain4 compatible methods ----

    /// `FrameBuffer.zeros(frame_size, node_shape, dtype=DType.FP32,
    /// host_only=False)`.
    #[staticmethod]
    #[pyo3(signature = (frame_size, node_shape, dtype=None, host_only=false))]
    fn zeros(
        frame_size: usize,
        node_shape: Vec<usize>,
        dtype: Option<&Bound<'_, PyAny>>,
        host_only: bool,
    ) -> PyResult<Self> {
        let buffer = Self::new(frame_size, Some(node_shape), dtype, host_only, None)?;
        buffer.fill(0.0)?;
        Ok(buffer)
    }

    /// A zero buffer like `buf`, with the given properties replaced.
    #[staticmethod]
    #[pyo3(signature = (buf, *, frame_size=None, node_shape=None, dtype=None, host_only=None))]
    fn zeros_like(
        buf: &PyFrameBuffer,
        frame_size: Option<usize>,
        node_shape: Option<Vec<usize>>,
        dtype: Option<&Bound<'_, PyAny>>,
        host_only: Option<bool>,
    ) -> PyResult<Self> {
        let dtype = match dtype.filter(|d| !d.is_none()) {
            Some(dtype) => dtype_arg(Some(dtype))?,
            None => buf.inner.dtype(),
        };
        let buffer = FrameBuffer::new(
            frame_size.unwrap_or(buf.inner.frame_size()),
            node_shape.unwrap_or_else(|| buf.inner.node_shape().to_vec()),
            dtype,
            host_only.unwrap_or(!buf.inner.is_device_available()),
        )
        .map_err(convert_error)?;
        buffer.fill(0.0).map_err(convert_error)?;
        Ok(Self { inner: buffer })
    }

    fn is_host_only(&self) -> bool {
        !self.inner.is_device_available()
    }

    /// A copy converted to `dtype`.
    fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dtype = dtype_arg(Some(dtype))?;
        let inner = self.inner.convert_dtype(dtype).map_err(convert_error)?;
        // convert_dtype shares the storage when the type already matches.
        let inner = if dtype == self.inner.dtype() {
            inner.deep_clone().map_err(convert_error)?
        } else {
            inner
        };
        Ok(Self { inner })
    }

    /// The BinaryBrain4 `DType` code.
    fn get_type(&self) -> u32 {
        compat::dtype_code(self.inner.dtype())
    }

    /// BinaryBrain4 `numpy`: `(frames, *node_shape)`; BIT data is packed
    /// little-endian along the frames as `(get_frame_stride(), *node_shape)`
    /// `uint8` (`np.unpackbits(a, axis=0, bitorder="little")`).
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let array = self.to_numpy(py)?;
        if self.inner.dtype() != DType::Bit {
            return Ok(array);
        }
        let numpy = PyModule::import(py, "numpy")?;
        let mut pad = vec![(0usize, 0usize); 1 + self.inner.node_shape().len()];
        pad[0].1 = compat::frame_stride_bytes(DType::Bit, self.inner.frame_size()) * 8
            - self.inner.frame_size();
        let padded = numpy
            .getattr("pad")?
            .call1((array.call_method1("astype", ("uint8",))?, pad))?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("axis", 0)?;
        kwargs.set_item("bitorder", "little")?;
        numpy.getattr("packbits")?.call((padded,), Some(&kwargs))
    }

    fn fill_zero(&self) -> PyResult<()> {
        self.fill(0.0)
    }

    /// `True` when a value is NaN.
    fn isnan(&self) -> PyResult<bool> {
        Ok(self.to_list()?.iter().any(|v| v.is_nan()))
    }

    fn min(&self) -> PyResult<f64> {
        Ok(self.to_list()?.into_iter().fold(f64::INFINITY, f64::min))
    }

    fn max(&self) -> PyResult<f64> {
        Ok(self
            .to_list()?
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max))
    }

    /// BinaryBrain4 `quantize`: a new buffer of `bits`-bit signed steps of
    /// `scale` (default `1 / 2^(bits-1)`).
    #[pyo3(signature = (bits, scale=0.0, offset=0))]
    fn quantize(&self, bits: i32, scale: f64, offset: i32) -> PyResult<Self> {
        let mut values = self.to_list()?;
        compat::quantize(
            &mut values,
            bits,
            scale,
            offset,
            self.inner.dtype() == DType::F32,
        );
        Ok(Self {
            inner: FrameBuffer::from_values(
                self.inner.frame_size(),
                self.inner.node_shape().to_vec(),
                self.inner.dtype(),
                values,
                !self.inner.is_device_available(),
            )
            .map_err(convert_error)?,
        })
    }

    /// Serializes the buffer in BinaryBrain4's object format.
    fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let data = compat::dump_frame_buffer(&self.inner).map_err(convert_error)?;
        Ok(pyo3::types::PyBytes::new(py, &data))
    }

    /// Replaces the buffer by data written by `dumps` and returns the bytes
    /// that follow it.
    fn loads<'py>(
        &mut self,
        py: Python<'py>,
        data: &[u8],
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let host_only = !self.inner.is_device_available();
        let (buffer, used) = compat::load_frame_buffer(data, host_only).map_err(convert_error)?;
        self.inner = buffer;
        Ok(pyo3::types::PyBytes::new(py, &data[used..]))
    }

    fn dump(&self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
        write_file(&filename, self.dumps(py)?.as_bytes())
    }

    fn load(&mut self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
        let data = read_file(&filename)?;
        warn_trailing(&self.loads(py, &data)?);
        Ok(())
    }

    fn get_object_name(&self) -> &'static str {
        "FrameBuffer"
    }

    fn copy_from_numpy(&self, array: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
        if shape.len() < 2 {
            return Err(PyValueError::new_err(
                "FrameBuffer NumPy input must have shape (frames, nodes...)",
            ));
        }
        let mut expected_shape = vec![self.inner.frame_size()];
        expected_shape.extend_from_slice(self.inner.node_shape());
        if shape != expected_shape {
            return Err(PyValueError::new_err(format!(
                "NumPy shape {:?} does not match FrameBuffer shape {:?}",
                shape, expected_shape
            )));
        }
        if self.inner.dtype() != DType::F32 {
            return Err(PyValueError::new_err(
                "copy_from_numpy currently supports only f32 FrameBuffers",
            ));
        }
        let converted = array.call_method1("astype", ("float32",))?;
        let bytes = converted.call_method0("tobytes")?.extract::<Vec<u8>>()?;
        self.inner.copy_f32_bytes(&bytes).map_err(convert_error)
    }
}

/// Base class of the loss functions (BinaryBrain4 `LossFunction`), for
/// `isinstance`.
#[pyclass(module = "binarybrain5", name = "LossFunction", subclass)]
pub struct PyLossFunction;

/// Base class of the metrics (BinaryBrain4 `Metrics`), for `isinstance`.
#[pyclass(module = "binarybrain5", name = "Metrics", subclass)]
pub struct PyMetrics;

/// BinaryBrain4 loss classes: `clear()`, `get()` and
/// `calculate(y, t, mini_batch_size=None) -> dy`.
macro_rules! py_loss {
    ($py:ident, $name:literal, $ty:ty, |$args:ident| $new:expr, ($($sig:tt)*), ($($param:ident: $pty:ty),*)) => {
        #[pyclass(module = "binarybrain5", name = $name, extends = PyLossFunction)]
        pub struct $py {
            inner: $ty,
        }
        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = ($($sig)*))]
            #[allow(unused_variables)]
            fn new($($param: $pty),*) -> PyResult<PyClassInitializer<Self>> {
                let $args = ($($param),*);
                Ok(PyClassInitializer::from(PyLossFunction).add_subclass(Self { inner: $new }))
            }
            /// BinaryBrain4 object format (no data besides the name).
            fn dumps<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
                pyo3::types::PyBytes::new(py, &stateless_dump(&self.get_object_name()))
            }

            fn loads<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
                let used = stateless_load(&self.get_object_name(), data)?;
                Ok(pyo3::types::PyBytes::new(py, &data[used..]))
            }

            fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
                write_file(&filename, &stateless_dump(&self.get_object_name()))
            }

            fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
                let data = read_file(&filename)?;
                if stateless_load(&self.get_object_name(), &data)? != data.len() {
                    println!("[Model.loads] warrning: data is too long");
                }
                Ok(())
            }

            fn get_object_name(&self) -> String {
                format!("{}_fp32", $name)
            }

            fn clear(&mut self) {
                self.inner.clear();
            }
            fn get(&self) -> f64 {
                self.inner.get()
            }
            #[pyo3(signature = (y, target, mini_batch_size=None))]
            fn calculate(
                &mut self,
                y: &PyFrameBuffer,
                target: &PyFrameBuffer,
                mini_batch_size: Option<usize>,
            ) -> PyResult<PyFrameBuffer> {
                Ok(PyFrameBuffer {
                    inner: self
                        .inner
                        .calculate_optional(&y.inner, &target.inner, mini_batch_size)
                        .map_err(convert_error)?,
                })
            }
        }
    };
}

/// BinaryBrain4 metrics classes: `clear()`, `get()`, `calculate(y, t)` and
/// `get_metrics_string()`.
macro_rules! py_metrics {
    ($py:ident, $name:literal, $ty:ty, $string:literal) => {
        #[pyclass(module = "binarybrain5", name = $name, extends = PyMetrics)]
        pub struct $py {
            inner: $ty,
        }
        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = (dtype=None))]
            #[allow(unused_variables)]
            fn new(dtype: Option<&Bound<'_, PyAny>>) -> PyClassInitializer<Self> {
                PyClassInitializer::from(PyMetrics).add_subclass(Self {
                    inner: <$ty>::new(),
                })
            }
            /// BinaryBrain4 object format (no data besides the name).
            fn dumps<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
                pyo3::types::PyBytes::new(py, &stateless_dump(&self.get_object_name()))
            }

            fn loads<'py>(
                &self,
                py: Python<'py>,
                data: &[u8],
            ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
                let used = stateless_load(&self.get_object_name(), data)?;
                Ok(pyo3::types::PyBytes::new(py, &data[used..]))
            }

            fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
                write_file(&filename, &stateless_dump(&self.get_object_name()))
            }

            fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
                let data = read_file(&filename)?;
                if stateless_load(&self.get_object_name(), &data)? != data.len() {
                    println!("[Model.loads] warrning: data is too long");
                }
                Ok(())
            }

            fn get_object_name(&self) -> String {
                format!("{}_fp32", $name)
            }

            fn clear(&mut self) {
                self.inner.clear();
            }
            fn get(&self) -> f64 {
                self.inner.get()
            }
            fn calculate(&mut self, y: &PyFrameBuffer, target: &PyFrameBuffer) -> PyResult<()> {
                self.inner
                    .calculate(&y.inner, &target.inner)
                    .map_err(convert_error)
            }
            fn get_metrics_string(&self) -> &'static str {
                $string
            }
        }
    };
}

py_loss!(
    PyLossSoftmaxCrossEntropy,
    "LossSoftmaxCrossEntropy",
    LossSoftmaxCrossEntropy,
    |_a| LossSoftmaxCrossEntropy::new(),
    (dtype = None),
    (dtype: Option<&Bound<'_, PyAny>>)
);
py_loss!(
    PyLossMeanSquaredError,
    "LossMeanSquaredError",
    LossMeanSquaredError,
    |a| LossMeanSquaredError::with_reduction(a.0),
    (reduction = "mean", dtype = None),
    (reduction: &str, dtype: Option<&Bound<'_, PyAny>>)
);
py_loss!(
    PyLossSigmoidCrossEntropy,
    "LossSigmoidCrossEntropy",
    LossSigmoidCrossEntropy,
    |_a| LossSigmoidCrossEntropy::new(),
    (dtype = None),
    (dtype: Option<&Bound<'_, PyAny>>)
);
py_loss!(
    PyLossCrossEntropy,
    "LossCrossEntropy",
    LossCrossEntropy,
    |_a| LossCrossEntropy::new(),
    (dtype = None),
    (dtype: Option<&Bound<'_, PyAny>>)
);
py_loss!(
    PyLossBinaryCrossEntropy,
    "LossBinaryCrossEntropy",
    LossBinaryCrossEntropy,
    |_a| LossBinaryCrossEntropy::new(),
    (dtype = None),
    (dtype: Option<&Bound<'_, PyAny>>)
);
py_metrics!(
    PyMetricsCategoricalAccuracy,
    "MetricsCategoricalAccuracy",
    MetricsCategoricalAccuracy,
    "accuracy"
);
py_metrics!(
    PyMetricsBinaryCategoricalAccuracy,
    "MetricsBinaryCategoricalAccuracy",
    MetricsBinaryCategoricalAccuracy,
    "accuracy"
);
py_metrics!(
    PyMetricsMeanSquaredError,
    "MetricsMeanSquaredError",
    MetricsMeanSquaredError,
    "MSE"
);

impl PyFrameBuffer {
    fn arith(
        &self,
        other: &Bound<'_, PyAny>,
        op: crate::tensor::ArithOp,
        reversed: bool,
    ) -> PyResult<Self> {
        use crate::tensor::ArithOperand;
        let inner = if let Ok(buffer) = other.extract::<PyRef<'_, PyFrameBuffer>>() {
            self.inner
                .arith(ArithOperand::Buffer(&buffer.inner), op, reversed)
        } else {
            let value: f64 = other.extract()?;
            self.inner.arith(ArithOperand::Scalar(value), op, reversed)
        }
        .map_err(convert_error)?;
        Ok(Self { inner })
    }
}

/// Adds the library directory of the pip `nvidia-cublas` package (installed
/// by `pip install binarybrain5[cuda]`) to the cuBLAS search path. The
/// `nvidia` namespace package is located without importing anything.
#[cfg(feature = "cuda")]
fn register_pip_cublas(py: Python<'_>) {
    let locations = || -> PyResult<Vec<String>> {
        let spec = py
            .import("importlib.util")?
            .call_method1("find_spec", ("nvidia",))?;
        if spec.is_none() {
            return Ok(Vec::new());
        }
        spec.getattr("submodule_search_locations")?
            .try_iter()?
            .map(|l| l?.extract())
            .collect()
    };
    for location in locations().unwrap_or_default() {
        // nvidia-cublas 13.x: nvidia/cu13/lib; 12.x: nvidia/cublas/lib
        for sub in ["cu13/lib", "cublas/lib"] {
            let dir = std::path::Path::new(&location).join(sub);
            if dir.join("libcublas.so.13").exists() {
                crate::cuda::runtime::add_cublas_search_dir(&dir);
            }
        }
    }
}

#[pymodule]
fn binarybrain5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyMnistDataset>()?;
    m.add_class::<PyFrameBuffer>()?;
    m.add_class::<PyLossFunction>()?;
    m.add_class::<PyMetrics>()?;
    m.add_class::<PyLossSoftmaxCrossEntropy>()?;
    m.add_class::<PyLossCrossEntropy>()?;
    m.add_class::<PyLossBinaryCrossEntropy>()?;
    m.add_class::<PyLossMeanSquaredError>()?;
    m.add_class::<PyLossSigmoidCrossEntropy>()?;
    m.add_class::<PyMetricsCategoricalAccuracy>()?;
    m.add_class::<PyMetricsBinaryCategoricalAccuracy>()?;
    m.add_class::<PyMetricsMeanSquaredError>()?;
    layers::register(m)?;
    #[cfg(feature = "cuda")]
    register_pip_cublas(m.py());
    Ok(())
}
