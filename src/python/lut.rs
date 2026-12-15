//! Python bindings of the BinaryBrain4 compatible LUT network
//! (`binarybrain5.lut`).

use super::{PyFrameBuffer, convert_error};
use crate::FrameBuffer;
use crate::lut::{
    AverageLut, BinaryToReal, Connection, Convolution2d, DifferentiableLut, Layer, MaxPooling,
    OptimizerAdam, RealToBinary, Sequential, Shared,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList};

/// A layer handle that can be put into containers while staying usable.
trait LayerHandle {
    fn boxed(&self) -> Box<dyn Layer>;
}

fn extract_layer(object: &Bound<'_, PyAny>) -> PyResult<Box<dyn Layer>> {
    macro_rules! try_handle {
        ($($ty:ty),*) => {
            $(if let Ok(layer) = object.cast::<$ty>() {
                return Ok(layer.borrow().boxed());
            })*
        };
    }
    try_handle!(
        PyLutDifferentiableLut,
        PyLutAverageLut,
        PyLutMaxPooling,
        PyLutRealToBinary,
        PyLutBinaryToReal,
        PyLutConvolution2d,
        PyLutSequential
    );
    Err(PyValueError::new_err(format!(
        "not a binarybrain5.lut layer: {}",
        object.get_type().name()?
    )))
}

fn run_forward(
    py: Python<'_>,
    layer: &mut dyn Layer,
    x: &PyFrameBuffer,
    train: bool,
) -> PyResult<PyFrameBuffer> {
    let input = x.inner.clone();
    let output = py
        .detach(|| layer.forward(&input, train))
        .map_err(convert_error)?;
    Ok(PyFrameBuffer { inner: output })
}

fn run_backward(
    py: Python<'_>,
    layer: &mut dyn Layer,
    dy: &PyFrameBuffer,
) -> PyResult<PyFrameBuffer> {
    let grad: FrameBuffer = dy.inner.clone();
    let output = py.detach(|| layer.backward(&grad)).map_err(convert_error)?;
    Ok(PyFrameBuffer { inner: output })
}

fn shape_arg(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(size) = shape.extract::<usize>() {
        return Ok(vec![size]);
    }
    shape.extract::<Vec<usize>>()
}

fn to_numpy_2d<'py>(
    py: Python<'py>,
    values: &[f32],
    columns: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let array = numpy
        .getattr("array")?
        .call1((values.to_vec(), "float32"))?;
    array.call_method1("reshape", ((values.len() / columns.max(1), columns),))
}

fn from_numpy_f32(array: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let numpy = PyModule::import(array.py(), "numpy")?;
    let converted = numpy
        .getattr("ascontiguousarray")?
        .call1((array, "float32"))?;
    converted
        .call_method1("reshape", (-1,))?
        .call_method0("tolist")?
        .extract::<Vec<f32>>()
}

macro_rules! layer_methods {
    ($ty:ty { $($extra:tt)* }) => {
        impl LayerHandle for $ty {
            fn boxed(&self) -> Box<dyn Layer> {
                Box::new(self.inner.clone())
            }
        }

        #[pymethods]
        impl $ty {
            /// Fixes the input node shape and returns the output node shape.
            fn set_input_shape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
                let shape = shape_arg(shape)?;
                self.inner.lock().set_input_shape(&shape).map_err(convert_error)
            }

            #[pyo3(signature = (x, train=true))]
            fn forward(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
                let mut layer = self.inner.clone();
                run_forward(py, &mut layer, x, train)
            }

            fn backward(&self, py: Python<'_>, dy: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
                let mut layer = self.inner.clone();
                run_backward(py, &mut layer, dy)
            }

            #[pyo3(signature = (x, train=true))]
            fn __call__(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
                self.forward(py, x, train)
            }

            $($extra)*
        }
    };
}

#[pyclass(name = "DifferentiableLut", module = "binarybrain5.lut")]
pub struct PyLutDifferentiableLut {
    inner: Shared<DifferentiableLut>,
}

layer_methods!(PyLutDifferentiableLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        connection="random",
        batch_norm=true,
        binarize=true,
        momentum=0.0,
        gamma=0.3,
        beta=0.5,
        N=6,
        seed=1,
        input_shape=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        connection: &str,
        batch_norm: bool,
        binarize: bool,
        momentum: f32,
        gamma: f32,
        beta: f32,
        N: usize,
        seed: u64,
        input_shape: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let mut layer = DifferentiableLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_batch_norm(batch_norm)
            .with_binarize(binarize)
            .with_momentum(momentum)
            .with_gamma(gamma)
            .with_beta(beta)
            .with_seed(seed);
        if let Some(shape) = input_shape {
            layer.set_input_shape(&shape).map_err(convert_error)?;
        }
        Ok(Self {
            inner: Shared::new(layer),
        })
    }

    /// LUT tables as a `(output_nodes, 2**N)` array.
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        to_numpy_2d(py, layer.w(), 1 << layer.n())
    }

    #[allow(non_snake_case)]
    fn set_W(&self, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = from_numpy_f32(values)?;
        self.inner.lock().set_w(&values).map_err(convert_error)
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        to_numpy_2d(py, layer.dw(), 1 << layer.n())
    }

    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    fn set_node_connection_index(
        &self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> PyResult<()> {
        self.inner
            .lock()
            .set_connection_index(output_node, input_index, input_node)
            .map_err(convert_error)
    }

    fn get_running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.running_mean();
        to_numpy_2d(py, values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    fn get_running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.running_var();
        to_numpy_2d(py, values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    fn set_running_stats(
        &self,
        mean: &Bound<'_, PyAny>,
        var: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mean = from_numpy_f32(mean)?;
        let var = from_numpy_f32(var)?;
        self.inner
            .lock()
            .set_running_stats(&mean, &var)
            .map_err(convert_error)
    }

    #[getter]
    fn output_shape(&self) -> Vec<usize> {
        self.inner.lock().output_shape().to_vec()
    }

    #[getter]
    fn input_shape(&self) -> Vec<usize> {
        self.inner.lock().input_shape().to_vec()
    }
});

#[pyclass(name = "AverageLut", module = "binarybrain5.lut")]
pub struct PyLutAverageLut {
    inner: Shared<AverageLut>,
}

layer_methods!(PyLutAverageLut {
    #[new]
    #[pyo3(signature = (output_shape, *, connection="serial", binarize=true, N=6, seed=1))]
    #[allow(non_snake_case)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        connection: &str,
        binarize: bool,
        N: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let layer = AverageLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_binarize(binarize)
            .with_seed(seed);
        Ok(Self {
            inner: Shared::new(layer),
        })
    }

    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }
});

#[pyclass(name = "MaxPooling", module = "binarybrain5.lut")]
pub struct PyLutMaxPooling {
    inner: Shared<MaxPooling>,
}

layer_methods!(PyLutMaxPooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2)))]
    fn new(filter_size: (usize, usize)) -> PyResult<Self> {
        Ok(Self {
            inner: Shared::new(MaxPooling::new(filter_size.0, filter_size.1).map_err(convert_error)?),
        })
    }
});

#[pyclass(name = "RealToBinary", module = "binarybrain5.lut")]
pub struct PyLutRealToBinary {
    inner: Shared<RealToBinary>,
}

layer_methods!(PyLutRealToBinary {
    #[new]
    #[pyo3(signature = (frame_modulation_size=1))]
    fn new(frame_modulation_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Shared::new(RealToBinary::new(frame_modulation_size).map_err(convert_error)?),
        })
    }
});

#[pyclass(name = "BinaryToReal", module = "binarybrain5.lut")]
pub struct PyLutBinaryToReal {
    inner: Shared<BinaryToReal>,
}

layer_methods!(PyLutBinaryToReal {
    #[new]
    #[pyo3(signature = (frame_integration_size=1))]
    fn new(frame_integration_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Shared::new(BinaryToReal::new(frame_integration_size).map_err(convert_error)?),
        })
    }
});

#[pyclass(name = "Convolution2d", module = "binarybrain5.lut")]
pub struct PyLutConvolution2d {
    inner: Shared<Convolution2d>,
}

layer_methods!(PyLutConvolution2d {
    /// `layer` is applied to every `filter_size` window (only `"valid"`
    /// padding). A list of layers is wrapped in a `Sequential`.
    #[new]
    #[pyo3(signature = (layer, filter_size=(3, 3), stride=(1, 1), padding="valid"))]
    fn new(
        layer: &Bound<'_, PyAny>,
        filter_size: (usize, usize),
        stride: (usize, usize),
        padding: &str,
    ) -> PyResult<Self> {
        if padding != "valid" {
            return Err(PyValueError::new_err("only padding=\"valid\" is supported"));
        }
        let sub = if let Ok(list) = layer.cast::<PyList>() {
            let mut sequential = Sequential::new();
            for item in list.iter() {
                sequential.push(extract_layer(&item)?);
            }
            Box::new(sequential) as Box<dyn Layer>
        } else {
            extract_layer(layer)?
        };
        let conv = Convolution2d::with_stride(sub, filter_size.0, filter_size.1, stride.0, stride.1)
            .map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(conv),
        })
    }
});

#[pyclass(name = "Sequential", module = "binarybrain5.lut")]
pub struct PyLutSequential {
    inner: Shared<Sequential>,
}

layer_methods!(PyLutSequential {
    #[new]
    #[pyo3(signature = (layers=None))]
    fn new(layers: Option<&Bound<'_, PyList>>) -> PyResult<Self> {
        let mut sequential = Sequential::new();
        if let Some(layers) = layers {
            for item in layers.iter() {
                sequential.push(extract_layer(&item)?);
            }
        }
        Ok(Self {
            inner: Shared::new(sequential),
        })
    }

    fn append(&self, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let layer = extract_layer(layer)?;
        self.inner.lock().push(layer);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.lock().len()
    }
});

#[pyclass(name = "OptimizerAdam", module = "binarybrain5.lut")]
pub struct PyLutOptimizerAdam {
    inner: OptimizerAdam,
    model: Option<std::sync::Mutex<Box<dyn Layer>>>,
}

#[pymethods]
impl PyLutOptimizerAdam {
    #[new]
    #[pyo3(signature = (learning_rate=0.001, beta1=0.9, beta2=0.999))]
    fn new(learning_rate: f32, beta1: f32, beta2: f32) -> Self {
        Self {
            inner: OptimizerAdam::new(learning_rate, beta1, beta2),
            model: None,
        }
    }

    /// Registers the model whose parameters are updated by [`update`].
    fn set_model(&mut self, model: &Bound<'_, PyAny>) -> PyResult<()> {
        self.model = Some(std::sync::Mutex::new(extract_layer(model)?));
        Ok(())
    }

    /// Applies one Adam step to the registered model and clears its gradients.
    fn update(&mut self, py: Python<'_>) -> PyResult<()> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("call set_model() before update()"))?;
        let model = model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let optimizer = &mut self.inner;
        py.detach(|| optimizer.update(model.as_mut()));
        Ok(())
    }

    #[getter]
    fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }

    #[setter]
    fn set_learning_rate(&mut self, learning_rate: f32) {
        self.inner.set_learning_rate(learning_rate);
    }
}

pub(super) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let module = PyModule::new(py, "lut")?;
    module.add_class::<PyLutDifferentiableLut>()?;
    module.add_class::<PyLutAverageLut>()?;
    module.add_class::<PyLutMaxPooling>()?;
    module.add_class::<PyLutRealToBinary>()?;
    module.add_class::<PyLutBinaryToReal>()?;
    module.add_class::<PyLutConvolution2d>()?;
    module.add_class::<PyLutSequential>()?;
    module.add_class::<PyLutOptimizerAdam>()?;
    parent.add_submodule(&module)?;
    // Make `import binarybrain5.lut` work.
    py.import("sys")?
        .getattr("modules")?
        .set_item("binarybrain5.lut", &module)?;
    Ok(())
}
