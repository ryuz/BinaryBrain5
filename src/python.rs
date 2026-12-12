use crate::operators::{BinaryToReal, DifferentiableLut, FrameBufferOperator, RealToBinary};
use crate::tensor::{DType, FrameBuffer, Tensor};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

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
        let (shape, values) = numpy_values(array, dtype)?;
        if shape.len() < 2 {
            return Err(PyValueError::new_err(
                "FrameBuffer NumPy input must have shape (frames, nodes...)",
            ));
        }
        let frame_size = shape[0];
        let node_shape = shape[1..].to_vec();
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

    fn __add__(&self, rhs: &PyFrameBuffer) -> PyResult<Self> {
        self.add(rhs)
    }

    fn to_list(&self) -> PyResult<Vec<f64>> {
        self.inner.to_vec().map_err(convert_error)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut shape = vec![self.inner.frame_size()];
        shape.extend_from_slice(self.inner.node_shape());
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
}

#[pyclass(name = "RealToBinary")]
pub struct PyRealToBinary {
    inner: RealToBinary,
}

#[pymethods]
impl PyRealToBinary {
    #[new]
    #[pyo3(signature = (threshold=0.0))]
    fn new(threshold: f64) -> Self {
        Self {
            inner: RealToBinary::new(threshold),
        }
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    fn forward(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }
}

#[pyclass(name = "BinaryToReal")]
pub struct PyBinaryToReal {
    inner: BinaryToReal,
}

#[pymethods]
impl PyBinaryToReal {
    #[new]
    #[pyo3(signature = (negative=0.0, positive=1.0))]
    fn new(negative: f64, positive: f64) -> Self {
        Self {
            inner: BinaryToReal::new(negative, positive),
        }
    }

    #[getter]
    fn negative(&self) -> f64 {
        self.inner.negative()
    }

    #[getter]
    fn positive(&self) -> f64 {
        self.inner.positive()
    }

    fn forward(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }
}

#[pyclass(name = "DifferentiableLut")]
pub struct PyDifferentiableLut {
    inner: DifferentiableLut,
}

#[pymethods]
impl PyDifferentiableLut {
    #[new]
    #[pyo3(signature = (output_node_size, lut_input_size=4, input_threshold=0.5))]
    fn new(output_node_size: usize, lut_input_size: usize, input_threshold: f64) -> PyResult<Self> {
        Ok(Self {
            inner: DifferentiableLut::with_threshold(
                output_node_size,
                lut_input_size,
                input_threshold,
            )
            .map_err(convert_error)?,
        })
    }

    #[getter]
    fn output_node_size(&self) -> usize {
        self.inner.output_node_size()
    }

    #[getter]
    fn lut_input_size(&self) -> usize {
        self.inner.lut_input_size()
    }

    #[getter]
    fn input_threshold(&self) -> f64 {
        self.inner.input_threshold()
    }

    fn set_table_value(&mut self, output_node: usize, index: usize, value: f32) -> PyResult<()> {
        self.inner
            .set_table_value(output_node, index, value)
            .map_err(convert_error)
    }

    fn table(&self) -> Vec<f32> {
        self.inner.table().to_vec()
    }

    fn gradients(&self) -> Vec<f32> {
        self.inner.gradients().to_vec()
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) {
        self.inner.step(learning_rate);
    }

    fn forward(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(
        &mut self,
        input: &PyFrameBuffer,
        grad_output: &PyFrameBuffer,
    ) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&input.inner, &grad_output.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymodule]
fn binarybrain5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyFrameBuffer>()?;
    m.add_class::<PyRealToBinary>()?;
    m.add_class::<PyDifferentiableLut>()?;
    m.add_class::<PyBinaryToReal>()?;
    Ok(())
}
