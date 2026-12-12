use crate::tensor::{FrameBuffer, Tensor};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn convert_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(name = "Tensor")]
pub struct PyTensor {
    inner: Tensor,
}

#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (shape, host_only=false))]
    fn new(shape: Vec<usize>, host_only: bool) -> PyResult<Self> {
        Ok(Self {
            inner: Tensor::new(shape, host_only).map_err(convert_error)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (array, host_only=false))]
    fn from_numpy(array: PyReadonlyArrayDyn<'_, f32>, host_only: bool) -> PyResult<Self> {
        let shape = array.shape().to_vec();
        let values = array.as_array().iter().copied().collect();
        Ok(Self {
            inner: Tensor::from_values(shape, values, host_only).map_err(convert_error)?,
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
    fn device_available(&self) -> bool {
        self.inner.is_device_available()
    }

    fn fill(&self, value: f32) -> PyResult<()> {
        self.inner.fill(value).map_err(convert_error)
    }

    fn get(&self, indices: Vec<usize>) -> PyResult<f32> {
        self.inner.get(&indices).map_err(convert_error)
    }

    fn set(&self, indices: Vec<usize>, value: f32) -> PyResult<()> {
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

    fn to_list(&self) -> PyResult<Vec<f32>> {
        self.inner.to_vec().map_err(convert_error)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let values = self.inner.to_vec().map_err(convert_error)?;
        Ok(values
            .into_pyarray(py)
            .reshape(self.inner.shape())
            .map_err(convert_error)?)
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
    #[pyo3(signature = (frame_size, node_shape, host_only=false))]
    fn new(frame_size: usize, node_shape: Vec<usize>, host_only: bool) -> PyResult<Self> {
        Ok(Self {
            inner: FrameBuffer::new(frame_size, node_shape, host_only).map_err(convert_error)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (array, host_only=false))]
    fn from_numpy(array: PyReadonlyArrayDyn<'_, f32>, host_only: bool) -> PyResult<Self> {
        let shape = array.shape();
        if shape.len() < 2 {
            return Err(PyValueError::new_err(
                "FrameBuffer NumPy input must have shape (frames, nodes...)",
            ));
        }
        let frame_size = shape[0];
        let node_shape = shape[1..].to_vec();
        let values = array.as_array().iter().copied().collect();
        Ok(Self {
            inner: FrameBuffer::from_values(frame_size, node_shape, values, host_only)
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
    fn device_available(&self) -> bool {
        self.inner.is_device_available()
    }

    fn fill(&self, value: f32) -> PyResult<()> {
        self.inner.fill(value).map_err(convert_error)
    }

    fn get(&self, frame: usize, node: usize) -> PyResult<f32> {
        self.inner.get(frame, node).map_err(convert_error)
    }

    fn set(&self, frame: usize, node: usize, value: f32) -> PyResult<()> {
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

    fn to_list(&self) -> PyResult<Vec<f32>> {
        self.inner.to_vec().map_err(convert_error)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let values = self.inner.to_vec().map_err(convert_error)?;
        let mut shape = vec![self.inner.frame_size()];
        shape.extend_from_slice(self.inner.node_shape());
        Ok(values
            .into_pyarray(py)
            .reshape(shape)
            .map_err(convert_error)?)
    }

    fn synchronize(&self) -> PyResult<()> {
        self.inner.device_sync().map_err(convert_error)
    }
}

#[pymodule]
fn binarybrain5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyFrameBuffer>()?;
    Ok(())
}
