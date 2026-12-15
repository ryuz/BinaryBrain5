use crate::data::MnistDataset;
use crate::loss::LossSoftmaxCrossEntropy;
use crate::metrics::MetricsCategoricalAccuracy;
use crate::tensor::{DType, FrameBuffer, Tensor};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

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

#[pyclass(name = "Tensor")]
pub struct PyTensor {
    inner: Tensor,
}

#[pyclass(name = "MnistDataset")]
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
    #[new]
    #[pyo3(signature = (shape, dtype="f32", host_only=false))]
    fn new(shape: Vec<usize>, dtype: &str, host_only: bool) -> PyResult<Self> {
        Ok(Self {
            inner: Tensor::with_dtype(
                shape,
                DType::from_name(dtype).map_err(convert_error)?,
                host_only,
            )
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

    fn __add__(&self, rhs: &PyTensor) -> PyResult<Self> {
        self.add(rhs)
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

#[pyclass(name = "FrameBuffer")]
pub struct PyFrameBuffer {
    inner: FrameBuffer,
}

#[pymethods]
impl PyFrameBuffer {
    #[new]
    #[pyo3(signature = (frame_size, node_shape, dtype="f32", host_only=false))]
    fn new(
        frame_size: usize,
        node_shape: Vec<usize>,
        dtype: &str,
        host_only: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: FrameBuffer::new(
                frame_size,
                node_shape,
                DType::from_name(dtype).map_err(convert_error)?,
                host_only,
            )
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

    fn __add__(&self, rhs: &PyFrameBuffer) -> PyResult<Self> {
        self.add(rhs)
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

#[pyclass(name = "LossSoftmaxCrossEntropy")]
pub struct PyLossSoftmaxCrossEntropy {
    inner: LossSoftmaxCrossEntropy,
}
#[pyclass(name = "MetricsCategoricalAccuracy")]
pub struct PyMetricsCategoricalAccuracy {
    inner: MetricsCategoricalAccuracy,
}
#[pymethods]
impl PyLossSoftmaxCrossEntropy {
    #[new]
    fn new() -> Self {
        Self {
            inner: LossSoftmaxCrossEntropy::new(),
        }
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
        let mini_batch_size = mini_batch_size.unwrap_or_else(|| y.inner.frame_size());
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .calculate_with_mini_batch_size(&y.inner, &target.inner, mini_batch_size)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyMetricsCategoricalAccuracy {
    #[new]
    fn new() -> Self {
        Self {
            inner: MetricsCategoricalAccuracy::new(),
        }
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
}

#[pymodule]
fn binarybrain5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyMnistDataset>()?;
    m.add_class::<PyFrameBuffer>()?;
    m.add_class::<PyLossSoftmaxCrossEntropy>()?;
    m.add_class::<PyMetricsCategoricalAccuracy>()?;
    layers::register(m)?;
    Ok(())
}
