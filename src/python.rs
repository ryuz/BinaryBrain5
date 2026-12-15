use crate::data::MnistDataset;
use crate::loss::LossSoftmaxCrossEntropy;
use crate::metrics::MetricsCategoricalAccuracy;
use crate::models::{
    AveragePooling2d, Convolution2d, DenseAffine, MaxPooling2d, ReLU, Reshape, Sequential, Sigmoid,
    Softmax, UpSampling2d,
};
use crate::operators::{
    AverageLut, BinaryToReal, DifferentiableLut, FrameBufferOperator, RealToBinary,
};
use crate::optimizer::OptimizerAdam;
use crate::tensor::{DType, FrameBuffer, Tensor};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

mod lut;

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

#[pyclass(name = "RealToBinary")]
pub struct PyRealToBinary {
    inner: RealToBinary,
}

#[pymethods]
impl PyRealToBinary {
    #[new]
    #[pyo3(signature = (threshold=0.0, frame_modulation_size=1, packed=false))]
    fn new(threshold: f64, frame_modulation_size: usize, packed: bool) -> Self {
        let mut inner = RealToBinary::with_frame_modulation(threshold, frame_modulation_size);
        inner.set_packed_output(packed);
        Self { inner }
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }
    #[getter]
    fn frame_modulation_size(&self) -> usize {
        self.inner.frame_modulation_size()
    }

    #[getter]
    fn packed(&self) -> bool {
        self.inner.packed_output()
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
#[pyclass(name = "AverageLut")]
pub struct PyAverageLut {
    inner: AverageLut,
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

#[pymethods]
impl PyAverageLut {
    #[new]
    fn new(output_node_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AverageLut::new(output_node_size).map_err(convert_error)?,
        })
    }

    #[getter]
    fn output_node_size(&self) -> usize {
        self.inner.output_node_size()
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
#[pyclass(name = "Sequential")]
pub struct PySequential {
    inner: Sequential,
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

    fn table(&mut self) -> PyResult<Vec<f32>> {
        self.inner.sync_host_state().map_err(convert_error)?;
        Ok(self.inner.table().to_vec())
    }

    fn gradients(&mut self) -> PyResult<Vec<f32>> {
        self.inner.sync_host_state().map_err(convert_error)?;
        Ok(self.inner.gradients().to_vec())
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) -> PyResult<()> {
        self.inner.step(learning_rate).map_err(convert_error)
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
    fn update(&mut self, lut: &mut PyDifferentiableLut) -> PyResult<()> {
        self.inner.update_lut(&mut lut.inner).map_err(convert_error)
    }
    fn step(&mut self, lut: &mut PyDifferentiableLut) -> PyResult<()> {
        self.update(lut)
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

    fn weights(&self) -> PyResult<Vec<f32>> {
        self.inner.weights().map_err(convert_error)
    }

    fn bias(&self) -> PyResult<Vec<f32>> {
        self.inner.bias().map_err(convert_error)
    }

    fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> PyResult<()> {
        self.inner
            .set_parameters(weights, bias)
            .map_err(convert_error)
    }

    fn gradients(&self) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.inner.gradients().map_err(convert_error)
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) -> PyResult<()> {
        self.inner.step(learning_rate).map_err(convert_error)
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
    #[pyo3(signature = (input_channels, output_channels, filter_height, filter_width, stride_height=1, stride_width=1, padding="valid", seed=None))]
    fn new(
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let inner = match seed {
            Some(seed) => Convolution2d::with_seed(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
                seed,
            ),
            None => Convolution2d::with_stride(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
            ),
        }
        .map_err(convert_error)?;
        Ok(Self { inner })
    }

    fn output_shape(&self) -> Option<Vec<usize>> {
        self.inner.output_shape()
    }

    fn weights(&self) -> PyResult<Vec<f32>> {
        self.inner.weights().map_err(convert_error)
    }

    fn bias(&self) -> PyResult<Vec<f32>> {
        self.inner.bias().map_err(convert_error)
    }

    fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> PyResult<()> {
        self.inner
            .set_parameters(weights, bias)
            .map_err(convert_error)
    }

    fn gradients(&self) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.inner.gradients().map_err(convert_error)
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) -> PyResult<()> {
        self.inner.step(learning_rate).map_err(convert_error)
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
impl PySequential {
    #[new]
    fn new() -> Self {
        Self {
            inner: Sequential::new(),
        }
    }

    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn add_dense(
        &mut self,
        input_size: usize,
        output_size: usize,
        seed: Option<u64>,
    ) -> PyResult<()> {
        self.inner
            .add_dense(input_size, output_size, seed)
            .map_err(convert_error)
    }

    #[pyo3(signature = (input_channels, output_channels, filter_height, filter_width, stride_height=1, stride_width=1, padding="valid", seed=None))]
    fn add_convolution(
        &mut self,
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
        seed: Option<u64>,
    ) -> PyResult<()> {
        self.inner
            .add_convolution(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
                seed,
            )
            .map_err(convert_error)
    }

    fn add_relu(&mut self) {
        self.inner.add_relu();
    }

    fn add_sigmoid(&mut self) {
        self.inner.add_sigmoid();
    }

    fn add_softmax(&mut self) {
        self.inner.add_softmax();
    }

    fn add_max_pooling(&mut self, filter_height: usize, filter_width: usize) -> PyResult<()> {
        self.inner
            .add_max_pooling(filter_height, filter_width)
            .map_err(convert_error)
    }

    fn add_average_pooling(&mut self, filter_height: usize, filter_width: usize) -> PyResult<()> {
        self.inner
            .add_average_pooling(filter_height, filter_width)
            .map_err(convert_error)
    }

    fn add_reshape(&mut self, target_shape: Vec<usize>) -> PyResult<()> {
        self.inner.add_reshape(target_shape).map_err(convert_error)
    }

    fn add_upsampling(&mut self, scale_height: usize, scale_width: usize) -> PyResult<()> {
        self.inner
            .add_upsampling(scale_height, scale_width)
            .map_err(convert_error)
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

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, learning_rate: f32) -> PyResult<()> {
        self.inner.step(learning_rate).map_err(convert_error)
    }

    #[pyo3(signature = (learning_rate, beta1=0.9, beta2=0.999))]
    fn step_adam(&mut self, learning_rate: f32, beta1: f32, beta2: f32) -> PyResult<()> {
        self.inner
            .step_adam(learning_rate, beta1, beta2)
            .map_err(convert_error)
    }
}

#[pymodule]
fn binarybrain5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyMnistDataset>()?;
    m.add_class::<PyFrameBuffer>()?;
    m.add_class::<PyRealToBinary>()?;
    m.add_class::<PyDifferentiableLut>()?;
    m.add_class::<PyBinaryToReal>()?;
    m.add_class::<PyAverageLut>()?;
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
    m.add_class::<PySequential>()?;
    lut::register(m)?;
    Ok(())
}
