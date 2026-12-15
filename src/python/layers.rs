//! Python bindings of the layers (BinaryBrain4 compatible model classes).
//!
//! Constructors take the same arguments as BinaryBrain4's Python classes.
//! `bin_dtype` / `fw_dtype` are accepted for source compatibility: binary
//! values are always `0.0` / `1.0` in F32 frame buffers (BinaryBrain4's `BIT`
//! semantics). The only layer whose behavior depends on it is `MaxPooling`
//! (`fw_dtype=DType.BIT` selects the binary backward).

use super::{PyFrameBuffer, convert_error};
use crate::FrameBuffer;
use crate::layers::{
    AverageLut, BatchNormalization, Binarize, BinaryToReal, Connection, Convolution2d,
    DifferentiableLut, HardTanh, Layer, MaxPooling, OptimizerAdam, RealToBinary, Sequential,
    Shared,
};
use crate::models::{AveragePooling2d, DenseAffine, ReLU, Reshape, Sigmoid, Softmax, UpSampling2d};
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
        PyDifferentiableLut,
        PyAverageLut,
        PyMaxPooling,
        PyRealToBinary,
        PyBinaryToReal,
        PyConvolution2d,
        PySequential,
        PyDenseAffine,
        PyReLU,
        PySigmoid,
        PySoftmax,
        PyAveragePooling,
        PyUpSampling,
        PyReshape,
        PyBatchNormalization,
        PyBinarize,
        PyHardTanh
    );
    Err(PyValueError::new_err(format!(
        "not a binarybrain5 layer: {}",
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

            /// BinaryBrain4 compatible: pass the result to
            /// `OptimizerAdam.set_variables`.
            fn get_parameters(&self) -> PyVariables {
                PyVariables { model: std::sync::Mutex::new(Some(self.boxed())) }
            }

            /// BinaryBrain4 compatible counterpart of `get_parameters`.
            fn get_gradients(&self) -> PyVariables {
                self.get_parameters()
            }

            #[pyo3(signature = (x, train=true))]
            fn __call__(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
                self.forward(py, x, train)
            }

            $($extra)*
        }
    };
}

#[pyclass(name = "DifferentiableLut")]
pub struct PyDifferentiableLut {
    inner: Shared<DifferentiableLut>,
}

layer_methods!(PyDifferentiableLut {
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
        bin_dtype=None,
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
        bin_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        binary_dtype_arg(bin_dtype)?;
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
        to_numpy_2d(py, &layer.w().map_err(convert_error)?, 1 << layer.n())
    }

    #[allow(non_snake_case)]
    fn set_W(&self, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = from_numpy_f32(values)?;
        self.inner.lock().set_w(&values).map_err(convert_error)
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        to_numpy_2d(py, &layer.dw().map_err(convert_error)?, 1 << layer.n())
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
        let values = layer.running_mean().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    fn get_running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.running_var().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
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

#[pyclass(name = "AverageLut")]
pub struct PyAverageLut {
    inner: Shared<AverageLut>,
}

layer_methods!(PyAverageLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        connection="serial",
        binarize=true,
        N=6,
        seed=1,
        bin_dtype=None,
    ))]
    #[allow(non_snake_case)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        connection: &str,
        binarize: bool,
        N: usize,
        seed: u64,
        bin_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        binary_dtype_arg(bin_dtype)?;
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

#[pyclass(name = "MaxPooling")]
pub struct PyMaxPooling {
    inner: Shared<MaxPooling>,
}

layer_methods!(PyMaxPooling {
    /// `fw_dtype=DType.BIT` selects BinaryBrain4's binary backward (the
    /// gradient goes to the first `1` of the window and is dropped for an
    /// all-zero window); the default FP32 gives it to the first maximum.
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, fw_dtype=None, bw_dtype=None))]
    fn new(
        filter_size: (usize, usize),
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let binary = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = MaxPooling::new(filter_size.0, filter_size.1)
            .map_err(convert_error)?
            .with_binary(binary);
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "RealToBinary")]
pub struct PyRealToBinary {
    inner: Shared<RealToBinary>,
}

layer_methods!(PyRealToBinary {
    #[new]
    #[pyo3(signature = (
        frame_modulation_size=1,
        *,
        input_range_lo=0.0,
        input_range_hi=1.0,
        bin_dtype=None,
    ))]
    fn new(
        frame_modulation_size: usize,
        input_range_lo: f32,
        input_range_hi: f32,
        bin_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        binary_dtype_arg(bin_dtype)?;
        let layer = RealToBinary::new(frame_modulation_size)
            .and_then(|layer| layer.with_input_range(input_range_lo, input_range_hi))
            .map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "BinaryToReal")]
pub struct PyBinaryToReal {
    inner: Shared<BinaryToReal>,
}

layer_methods!(PyBinaryToReal {
    #[new]
    #[pyo3(signature = (frame_integration_size=1, *, bin_dtype=None))]
    fn new(frame_integration_size: usize, bin_dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        binary_dtype_arg(bin_dtype)?;
        Ok(Self {
            inner: Shared::new(BinaryToReal::new(frame_integration_size).map_err(convert_error)?),
        })
    }
});

#[pyclass(name = "Convolution2d")]
pub struct PyConvolution2d {
    inner: Shared<Convolution2d>,
}

layer_methods!(PyConvolution2d {
    /// `layer` is applied to every `filter_size` window (only `"valid"`
    /// padding). A list of layers is wrapped in a `Sequential`.
    #[new]
    #[pyo3(signature = (
        layer,
        filter_size=(3, 3),
        stride=(1, 1),
        padding="valid",
        *,
        fw_dtype=None,
    ))]
    fn new(
        layer: &Bound<'_, PyAny>,
        filter_size: (usize, usize),
        stride: (usize, usize),
        padding: &str,
        fw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        binary_dtype_arg(fw_dtype)?;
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

#[pyclass(name = "Sequential")]
pub struct PySequential {
    inner: Shared<Sequential>,
}

layer_methods!(PySequential {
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

// ---------------------------------------------------------------------------
// FP32 layers
// ---------------------------------------------------------------------------

#[pyclass(name = "DenseAffine")]
pub struct PyDenseAffine {
    inner: Shared<DenseAffine>,
}

layer_methods!(PyDenseAffine {
    /// Fully connected layer `y = W x + b` (BinaryBrain4 `DenseAffine`).
    /// The input size is fixed by `set_input_shape` or the first forward.
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        initialize_std=0.01,
        initializer="",
        seed=1,
    ))]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let mut layer = DenseAffine::with_output_shape(shape_arg(output_shape)?)
            .map_err(convert_error)?
            .with_initializer(initializer, initialize_std, seed);
        if let Some(shape) = input_shape {
            Layer::set_input_shape(&mut layer, &shape).map_err(convert_error)?;
        }
        Ok(Self {
            inner: Shared::new(layer),
        })
    }

    /// Weights as an `(output_nodes, input_nodes)` array.
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().bias().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (values, _) = layer.gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (_, values) = self.inner.lock().gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// Replaces the weights and bias.
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().set_parameters(w, b).map_err(convert_error)
    }
});

macro_rules! simple_layer {
    ($py:ident, $name:literal, $rust:ident, $doc:literal) => {
        #[pyclass(name = $name)]
        pub struct $py {
            inner: Shared<$rust>,
        }

        layer_methods!($py {
            #[doc = $doc]
            #[new]
            fn new() -> Self {
                Self {
                    inner: Shared::new($rust::new()),
                }
            }
        });
    };
}

simple_layer!(PyReLU, "ReLU", ReLU, "Rectified linear unit.");
simple_layer!(PySigmoid, "Sigmoid", Sigmoid, "Element-wise sigmoid.");
simple_layer!(
    PySoftmax,
    "Softmax",
    Softmax,
    "Softmax over the nodes of each frame."
);

#[pyclass(name = "AveragePooling")]
pub struct PyAveragePooling {
    inner: Shared<AveragePooling2d>,
}

layer_methods!(PyAveragePooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2)))]
    fn new(filter_size: (usize, usize)) -> PyResult<Self> {
        let layer = AveragePooling2d::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "UpSampling")]
pub struct PyUpSampling {
    inner: Shared<UpSampling2d>,
}

layer_methods!(PyUpSampling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2)))]
    fn new(filter_size: (usize, usize)) -> PyResult<Self> {
        let layer = UpSampling2d::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "Reshape")]
pub struct PyReshape {
    inner: Shared<Reshape>,
}

layer_methods!(PyReshape {
    #[new]
    fn new(shape: &Bound<'_, PyAny>) -> PyResult<Self> {
        let layer = Reshape::new(shape_arg(shape)?).map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "BatchNormalization")]
pub struct PyBatchNormalization {
    inner: Shared<BatchNormalization>,
}

fn to_numpy_1d<'py>(py: Python<'py>, values: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    to_numpy_2d(py, values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
}

layer_methods!(PyBatchNormalization {
    /// BinaryBrain4 `BatchNormalization` (same arguments and defaults).
    #[new]
    #[pyo3(signature = (
        *,
        momentum=0.9,
        gamma=1.0,
        beta=0.0,
        fix_gamma=false,
        fix_beta=false,
        input_shape=None,
        dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        momentum: f32,
        gamma: f32,
        beta: f32,
        fix_gamma: bool,
        fix_beta: bool,
        input_shape: Option<Vec<usize>>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let mut layer = BatchNormalization::new()
            .with_momentum(momentum)
            .with_initial(gamma, beta)
            .with_fixed(fix_gamma, fix_beta);
        if let Some(shape) = input_shape {
            layer.set_input_shape(&shape).map_err(convert_error)?;
        }
        Ok(Self {
            inner: Shared::new(layer),
        })
    }

    fn gamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().gamma().map_err(convert_error)?)
    }

    fn beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().beta().map_err(convert_error)?)
    }

    fn dgamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().dgamma().map_err(convert_error)?)
    }

    fn dbeta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().dbeta().map_err(convert_error)?)
    }

    fn running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().running_mean().map_err(convert_error)?)
    }

    fn running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().running_var().map_err(convert_error)?)
    }

    fn set_gamma_beta(&self, gamma: &Bound<'_, PyAny>, beta: &Bound<'_, PyAny>) -> PyResult<()> {
        let (gamma, beta) = (from_numpy_f32(gamma)?, from_numpy_f32(beta)?);
        self.inner
            .lock()
            .set_gamma_beta(&gamma, &beta)
            .map_err(convert_error)
    }

    fn set_running_stats(&self, mean: &Bound<'_, PyAny>, var: &Bound<'_, PyAny>) -> PyResult<()> {
        let (mean, var) = (from_numpy_f32(mean)?, from_numpy_f32(var)?);
        self.inner
            .lock()
            .set_running_stats(&mean, &var)
            .map_err(convert_error)
    }
});

#[pyclass(name = "Binarize")]
pub struct PyBinarize {
    inner: Shared<Binarize>,
}

layer_methods!(PyBinarize {
    /// BinaryBrain4 `Binarize`: `y = x > binary_th ? binary_high : binary_low`
    /// with a hard-tanh backward. `bin_dtype=DType.BIT` outputs `0` / `1`
    /// (the LUT layers' representation) regardless of the levels, as
    /// BinaryBrain4's BIT output does.
    #[new]
    #[pyo3(signature = (
        *,
        binary_th=0.0,
        binary_low=-1.0,
        binary_high=1.0,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        bin_dtype=None,
        real_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        binary_th: f32,
        binary_low: f32,
        binary_high: f32,
        hardtanh_min: f32,
        hardtanh_max: f32,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let mut layer = Binarize::new()
            .with_threshold(binary_th)
            .with_levels(binary_low, binary_high)
            .with_hardtanh_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        if bit {
            layer = layer.with_bit_output();
        }
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

#[pyclass(name = "HardTanh")]
pub struct PyHardTanh {
    inner: Shared<HardTanh>,
}

layer_methods!(PyHardTanh {
    /// BinaryBrain4 `HardTanh`: `y = clamp(x, hardtanh_min, hardtanh_max)`.
    #[new]
    #[pyo3(signature = (*, hardtanh_min=-1.0, hardtanh_max=1.0))]
    fn new(hardtanh_min: f32, hardtanh_max: f32) -> PyResult<Self> {
        let layer = HardTanh::new()
            .with_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        Ok(Self {
            inner: Shared::new(layer),
        })
    }
});

// ---------------------------------------------------------------------------
// Data types, variables and optimizer
// ---------------------------------------------------------------------------

/// BinaryBrain4 `DType` constants (same values as `binarybrain.DType`).
#[pyclass(name = "DType")]
pub struct PyDType;

#[pymethods]
impl PyDType {
    #[classattr]
    const BIT: u32 = 0x0001;
    #[classattr]
    const BINARY: u32 = 0x0002;
    #[classattr]
    const FP16: u32 = 0x0110;
    #[classattr]
    const FP32: u32 = 0x0120;
    #[classattr]
    const FP64: u32 = 0x0140;
    #[classattr]
    const INT8: u32 = 0x0208;
    #[classattr]
    const INT16: u32 = 0x0210;
    #[classattr]
    const INT32: u32 = 0x0220;
    #[classattr]
    const INT64: u32 = 0x0240;
    #[classattr]
    const UINT8: u32 = 0x0308;
    #[classattr]
    const UINT16: u32 = 0x0310;
    #[classattr]
    const UINT32: u32 = 0x0320;
    #[classattr]
    const UINT64: u32 = 0x0340;
}

/// Parses a `bin_dtype` / `fw_dtype` argument: `Some(true)` for BIT,
/// `Some(false)` for FP32, `None` when omitted.
fn binary_dtype_arg(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Option<bool>> {
    let Some(dtype) = dtype else {
        return Ok(None);
    };
    if dtype.is_none() {
        return Ok(None);
    }
    if let Ok(value) = dtype.extract::<u32>() {
        return match value {
            PyDType::BIT => Ok(Some(true)),
            PyDType::FP32 => Ok(Some(false)),
            _ => Err(PyValueError::new_err(format!(
                "unsupported dtype {value:#x}: use DType.BIT or DType.FP32"
            ))),
        };
    }
    let name = dtype.extract::<String>()?;
    match name.to_ascii_lowercase().as_str() {
        "bit" | "bool" | "binary" => Ok(Some(true)),
        "fp32" | "f32" | "float32" => Ok(Some(false)),
        _ => Err(PyValueError::new_err(format!(
            "unsupported dtype {name:?}: use DType.BIT or DType.FP32"
        ))),
    }
}

fn real_dtype_arg(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if binary_dtype_arg(dtype)? == Some(true) {
        return Err(PyValueError::new_err("bw_dtype must be DType.FP32"));
    }
    Ok(())
}

/// The parameters of a model (`get_parameters()` / `get_gradients()`).
#[pyclass(name = "Variables")]
pub struct PyVariables {
    model: std::sync::Mutex<Option<Box<dyn Layer>>>,
}

#[pyclass(name = "OptimizerAdam")]
pub struct PyOptimizerAdam {
    inner: OptimizerAdam,
    model: Option<std::sync::Mutex<Box<dyn Layer>>>,
}

#[pymethods]
impl PyOptimizerAdam {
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

    /// BinaryBrain4 compatible:
    /// `set_variables(net.get_parameters(), net.get_gradients())`.
    fn set_variables(&mut self, params: &PyVariables, grads: &PyVariables) -> PyResult<()> {
        let _ = grads;
        let model = params
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .ok_or_else(|| PyValueError::new_err("variables were already used"))?;
        self.model = Some(std::sync::Mutex::new(model));
        Ok(())
    }

    /// Applies one Adam step to the registered model and clears its gradients.
    fn update(&mut self, py: Python<'_>) -> PyResult<()> {
        let model = self.model.as_mut().ok_or_else(|| {
            PyValueError::new_err("call set_model() or set_variables() before update()")
        })?;
        let model = model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let optimizer = &mut self.inner;
        py.detach(|| optimizer.update(model.as_mut()))
            .map_err(convert_error)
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

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDType>()?;
    module.add_class::<PyVariables>()?;
    module.add_class::<PyDifferentiableLut>()?;
    module.add_class::<PyAverageLut>()?;
    module.add_class::<PyMaxPooling>()?;
    module.add_class::<PyRealToBinary>()?;
    module.add_class::<PyBinaryToReal>()?;
    module.add_class::<PyConvolution2d>()?;
    module.add_class::<PySequential>()?;
    module.add_class::<PyDenseAffine>()?;
    module.add_class::<PyReLU>()?;
    module.add_class::<PySigmoid>()?;
    module.add_class::<PySoftmax>()?;
    module.add_class::<PyAveragePooling>()?;
    module.add_class::<PyUpSampling>()?;
    module.add_class::<PyReshape>()?;
    module.add_class::<PyBatchNormalization>()?;
    module.add_class::<PyBinarize>()?;
    module.add_class::<PyHardTanh>()?;
    module.add_class::<PyOptimizerAdam>()?;
    Ok(())
}
