use crate::loss::LossSoftmaxCrossEntropy;
use crate::metrics::MetricsCategoricalAccuracy;
use crate::models::{
    AveragePooling2d, Convolution2d, DenseAffine, MaxPooling2d, ReLU, Reshape, Sigmoid, Softmax,
    UpSampling2d,
};
use crate::operators::{BinaryToReal, DifferentiableLut, FrameBufferOperator, RealToBinary};
use crate::optimizer::OptimizerAdam;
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
    #[pyo3(signature = (threshold=0.0, frame_modulation_size=1))]
    fn new(threshold: f64, frame_modulation_size: usize) -> Self {
        Self {
            inner: RealToBinary::with_frame_modulation(threshold, frame_modulation_size),
        }
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }
    #[getter]
    fn frame_modulation_size(&self) -> usize {
        self.inner.frame_modulation_size()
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

#[pyclass(name = "BinaryToReal")]
pub struct PyBinaryToReal {
    inner: BinaryToReal,
}

#[pymethods]
impl PyBinaryToReal {
    #[new]
    #[pyo3(signature = (negative=0.0, positive=1.0, frame_integration_size=1))]
    fn new(negative: f64, positive: f64, frame_integration_size: usize) -> Self {
        Self {
            inner: BinaryToReal::with_frame_integration(negative, positive, frame_integration_size),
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
    #[getter]
    fn frame_integration_size(&self) -> usize {
        self.inner.frame_integration_size()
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

#[pyclass(name = "DifferentiableLut")]
pub struct PyDifferentiableLut {
    inner: DifferentiableLut,
}

#[pyclass(name = "LossSoftmaxCrossEntropy")]
pub struct PyLossSoftmaxCrossEntropy {
    inner: LossSoftmaxCrossEntropy,
}
#[pyclass(name = "MetricsCategoricalAccuracy")]
pub struct PyMetricsCategoricalAccuracy {
    inner: MetricsCategoricalAccuracy,
}
#[pyclass(name = "OptimizerAdam")]
pub struct PyOptimizerAdam {
    inner: OptimizerAdam,
}
#[pyclass(name = "DenseAffine")]
pub struct PyDenseAffine {
    inner: DenseAffine,
}
#[pyclass(name = "ReLU")]
pub struct PyReLU {
    inner: ReLU,
}
#[pyclass(name = "Sigmoid")]
pub struct PySigmoid {
    inner: Sigmoid,
}
#[pyclass(name = "Softmax")]
pub struct PySoftmax {
    inner: Softmax,
}
#[pyclass(name = "MaxPooling")]
pub struct PyMaxPooling {
    inner: MaxPooling2d,
}
#[pyclass(name = "AveragePooling")]
pub struct PyAveragePooling {
    inner: AveragePooling2d,
}
#[pyclass(name = "Reshape")]
pub struct PyReshape {
    inner: Reshape,
}
#[pyclass(name = "UpSampling")]
pub struct PyUpSampling {
    inner: UpSampling2d,
}
#[pyclass(name = "Convolution2d")]
pub struct PyConvolution2d {
    inner: Convolution2d,
}

#[pymethods]
impl PyDifferentiableLut {
    #[new]
    #[pyo3(signature = (output_node_size, lut_input_size=4, input_threshold=0.5, connection="random", seed=1, binarize=true))]
    fn new(
        output_node_size: usize,
        lut_input_size: usize,
        input_threshold: f64,
        connection: &str,
        seed: u64,
        binarize: bool,
    ) -> PyResult<Self> {
        if connection != "random" && connection != "serial" {
            return Err(PyValueError::new_err(
                "connection must be 'random' or 'serial'",
            ));
        }
        let mut inner =
            DifferentiableLut::with_threshold(output_node_size, lut_input_size, input_threshold)
                .map_err(convert_error)?;
        inner.set_connection(connection == "random", seed);
        inner.set_binarize_output(binarize);
        Ok(Self { inner })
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
    fn calculate(&mut self, y: &PyFrameBuffer, target: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .calculate(&y.inner, &target.inner)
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

#[pymethods]
impl PyOptimizerAdam {
    #[new]
    #[pyo3(signature = (learning_rate=0.001, beta1=0.9, beta2=0.999))]
    fn new(learning_rate: f32, beta1: f32, beta2: f32) -> Self {
        Self {
            inner: OptimizerAdam::new(learning_rate, beta1, beta2),
        }
    }
    #[getter]
    fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }
    fn set_learning_rate(&mut self, value: f32) {
        self.inner.set_learning_rate(value);
    }
    fn update(&mut self, lut: &mut PyDifferentiableLut) {
        self.inner.update_lut(&mut lut.inner);
    }
    fn step(&mut self, lut: &mut PyDifferentiableLut) {
        self.update(lut);
    }
    fn set_variables(&mut self, _parameters: &Bound<'_, PyAny>, _gradients: &Bound<'_, PyAny>) {}
}

#[pymethods]
impl PyDenseAffine {
    #[new]
    #[pyo3(signature = (input_size, output_size, seed=None))]
    fn new(input_size: usize, output_size: usize, seed: Option<u64>) -> PyResult<Self> {
        let inner = match seed {
            Some(seed) => DenseAffine::with_seed(input_size, output_size, seed),
            None => DenseAffine::new(input_size, output_size),
        }
        .map_err(convert_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn input_size(&self) -> usize {
        self.inner.input_size()
    }

    #[getter]
    fn output_size(&self) -> usize {
        self.inner.output_size()
    }

    fn weights(&self) -> Vec<f32> {
        self.inner.weights().to_vec()
    }

    fn bias(&self) -> Vec<f32> {
        self.inner.bias().to_vec()
    }

    fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> PyResult<()> {
        self.inner
            .set_parameters(weights, bias)
            .map_err(convert_error)
    }

    fn gradients(&self) -> (Vec<f32>, Vec<f32>) {
        let (weights, bias) = self.inner.gradients();
        (weights.to_vec(), bias.to_vec())
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) {
        self.inner.step(learning_rate);
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&mut self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyReLU {
    #[new]
    fn new() -> Self {
        Self { inner: ReLU::new() }
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PySigmoid {
    #[new]
    fn new() -> Self {
        Self {
            inner: Sigmoid::new(),
        }
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PySoftmax {
    #[new]
    fn new() -> Self {
        Self {
            inner: Softmax::new(),
        }
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyMaxPooling {
    #[new]
    fn new(filter_height: usize, filter_width: usize) -> PyResult<Self> {
        Ok(Self {
            inner: MaxPooling2d::new(filter_height, filter_width).map_err(convert_error)?,
        })
    }

    fn output_shape(&self) -> Option<Vec<usize>> {
        self.inner.output_shape()
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyAveragePooling {
    #[new]
    fn new(filter_height: usize, filter_width: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AveragePooling2d::new(filter_height, filter_width).map_err(convert_error)?,
        })
    }

    fn output_shape(&self) -> Option<Vec<usize>> {
        self.inner.output_shape()
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyReshape {
    #[new]
    fn new(target_shape: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: Reshape::new(target_shape).map_err(convert_error)?,
        })
    }

    #[getter]
    fn target_shape(&self) -> Vec<usize> {
        self.inner.target_shape().to_vec()
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyUpSampling {
    #[new]
    fn new(scale_height: usize, scale_width: usize) -> PyResult<Self> {
        Ok(Self {
            inner: UpSampling2d::new(scale_height, scale_width).map_err(convert_error)?,
        })
    }

    fn output_shape(&self) -> Option<Vec<usize>> {
        self.inner.output_shape()
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
                .map_err(convert_error)?,
        })
    }
}

#[pymethods]
impl PyConvolution2d {
    #[new]
    #[pyo3(signature = (input_channels, output_channels, filter_height, filter_width, stride_height=1, stride_width=1, padding="valid"))]
    fn new(
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Convolution2d::with_stride(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
            )
            .map_err(convert_error)?,
        })
    }

    fn output_shape(&self) -> Option<Vec<usize>> {
        self.inner.output_shape()
    }

    fn weights(&self) -> Vec<f32> {
        self.inner.weights().to_vec()
    }

    fn bias(&self) -> Vec<f32> {
        self.inner.bias().to_vec()
    }

    fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> PyResult<()> {
        self.inner
            .set_parameters(weights, bias)
            .map_err(convert_error)
    }

    fn gradients(&self) -> (Vec<f32>, Vec<f32>) {
        let (weights, bias) = self.inner.gradients();
        (weights.to_vec(), bias.to_vec())
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) {
        self.inner.step(learning_rate);
    }

    fn forward(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self.inner.forward(&input.inner).map_err(convert_error)?,
        })
    }

    fn __call__(&mut self, input: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        self.forward(input)
    }

    fn backward(&mut self, gradient: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        Ok(PyFrameBuffer {
            inner: self
                .inner
                .backward(&gradient.inner)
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
    m.add_class::<PyLossSoftmaxCrossEntropy>()?;
    m.add_class::<PyMetricsCategoricalAccuracy>()?;
    m.add_class::<PyOptimizerAdam>()?;
    m.add_class::<PyDenseAffine>()?;
    m.add_class::<PyReLU>()?;
    m.add_class::<PySigmoid>()?;
    m.add_class::<PySoftmax>()?;
    m.add_class::<PyMaxPooling>()?;
    m.add_class::<PyAveragePooling>()?;
    m.add_class::<PyReshape>()?;
    m.add_class::<PyUpSampling>()?;
    m.add_class::<PyConvolution2d>()?;
    Ok(())
}
