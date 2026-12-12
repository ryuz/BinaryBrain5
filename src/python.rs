use crate::tensor::{FrameBuffer, Tensor};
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

    fn to_list(&self) -> PyResult<Vec<f32>> {
        self.inner.to_vec().map_err(convert_error)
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

    fn to_list(&self) -> PyResult<Vec<f32>> {
        self.inner.to_vec().map_err(convert_error)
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
