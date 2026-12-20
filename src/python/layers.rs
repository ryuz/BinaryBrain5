// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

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
    AverageLut, BatchNormalization, Binarize, BinaryDenseAffine, BinaryLut, BinaryToReal,
    BitEncode, BorderMode, Concatenate, Connection, Convolution2d, ConvolutionCol2Im,
    ConvolutionIm2Col, DepthwiseDenseAffineQuantize, DepthwiseDenseAffineQuantizeConfig,
    DifferentiableLut, Dropout, HardTanh, InsertBitError, Layer, MaxLut, MaxPooling,
    OptimizerAdaGrad, OptimizerAdam, OptimizerSgd, RealToBinary, Reduce, Sequential, Shared,
    Shuffle, StochasticMaxPooling, Switcher, UpSampling, dump_layer, load_layer,
};
use crate::models::{
    AveragePooling2d, DenseAffine, DenseQuantize, ReLU, Reshape, Sigmoid, Softmax,
};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple};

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
        PySwitcher,
        PyStochasticMaxPooling,
        PyReduce,
        PyDepthwiseDenseAffineQuantize,
        PyDenseAffine,
        PyReLU,
        PySigmoid,
        PySoftmax,
        PyAveragePooling,
        PyUpSampling,
        PyReshape,
        PyBatchNormalization,
        PyBinarize,
        PyHardTanh,
        PyBinaryLut,
        PyDropout,
        PyShuffle,
        PyBitEncode,
        PyInsertBitError,
        PyConcatenate,
        PyMaxLut,
        PyConvolutionIm2Col,
        PyConvolutionCol2Im,
        PyDepthwiseDenseAffine,
        PyDenseAffineQuantize,
        PyBinaryDenseAffine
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

/// The layer as binary LUTs (`Layer::lut_table`).
fn lut_info(layer: &dyn Layer) -> PyResult<crate::layers::LutTable> {
    layer
        .lut_table()
        .map_err(convert_error)?
        .ok_or_else(|| PyValueError::new_err("not a LUT layer"))
}

/// BinaryBrain4 `get_connection_list`: the inputs of every output node.
fn connection_list(layer: &dyn Layer) -> PyResult<Vec<Vec<usize>>> {
    let lut = lut_info(layer)?;
    Ok(lut
        .connections
        .chunks(lut.n.max(1))
        .map(<[usize]>::to_vec)
        .collect())
}

/// BinaryBrain4 `get_lut_table_list`: the binary table of every output node.
fn lut_table_list(layer: &dyn Layer) -> PyResult<Vec<Vec<bool>>> {
    let lut = lut_info(layer)?;
    Ok(lut
        .table
        .chunks(lut.table_size().max(1))
        .map(<[bool]>::to_vec)
        .collect())
}

/// Sets the instance name (BinaryBrain4 `name=`).
/// Sets the input shape through the `Shared` wrapper, which records the
/// shapes for `get_input_shape` / `get_output_shape`.
fn with_input_shape<T: Layer>(
    mut layer: Shared<T>,
    input_shape: Option<Vec<usize>>,
) -> PyResult<Shared<T>> {
    if let Some(shape) = input_shape {
        Layer::set_input_shape(&mut layer, &shape).map_err(convert_error)?;
    }
    Ok(layer)
}

fn named<T: Layer>(layer: Shared<T>, name: Option<&str>) -> Shared<T> {
    if let Some(name) = name {
        layer.set_name(name);
    }
    layer
}

macro_rules! layer_methods {
    ($ty:ty { $($extra:tt)* }) => {
        layer_methods!(@base $ty {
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

            /// BinaryBrain4 `forward_multi` of a single-input layer.
            #[pyo3(signature = (xs, train=true))]
            fn forward_multi(&self, py: Python<'_>, xs: Vec<PyRef<'_, PyFrameBuffer>>, train: bool) -> PyResult<Vec<PyFrameBuffer>> {
                let x = single_item(xs, "forward_multi")?;
                Ok(vec![self.forward(py, &x, train)?])
            }

            /// BinaryBrain4 `backward_multi` of a single-input layer.
            fn backward_multi(&self, py: Python<'_>, dys: Vec<PyRef<'_, PyFrameBuffer>>) -> PyResult<Vec<PyFrameBuffer>> {
                let dy = single_item(dys, "backward_multi")?;
                Ok(vec![self.backward(py, &dy)?])
            }

            /// BinaryBrain4 `set_input_shape_multi` of a single-input layer.
            fn set_input_shape_multi(&self, shapes: Vec<Vec<usize>>) -> PyResult<Vec<Vec<usize>>> {
                let shape = single_item(shapes, "set_input_shape_multi")?;
                Ok(vec![Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?])
            }

            $($extra)*
        });
    };
    // Everything but forward / backward / __call__.
    (@base $ty:ty { $($extra:tt)* }) => {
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
                Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)
            }

            /// The input node shape of the last `set_input_shape` / `forward`.
            fn get_input_shape(&self) -> Vec<usize> {
                Layer::input_shape(&self.inner)
            }

            /// The output node shape of the last `set_input_shape` / `forward`.
            fn get_output_shape(&self) -> Vec<usize> {
                Layer::output_shape(&self.inner)
            }

            /// BinaryBrain4 `get_info`: the layer structure and shapes as text.
            #[pyo3(signature = (depth=0, *, columns=70, nest=0))]
            fn get_info(&self, depth: usize, columns: usize, nest: usize) -> String {
                crate::layers::info_string(&self.inner, depth, columns, nest)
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

            /// BinaryBrain4 `send_command`: e.g. `"parameter_lock true"`,
            /// `"switch_model lut"`, `"binary false"`. Containers pass the
            /// command on to their layers; `send_to` limits it to layers of
            /// that layer name or instance name.
            #[pyo3(signature = (command, send_to="all"))]
            fn send_command(&self, command: &str, send_to: &str) {
                let mut layer = self.inner.clone();
                crate::layers::send_command(&mut layer, command, send_to);
            }

            fn set_name(&self, name: &str) {
                self.inner.set_name(name);
            }

            /// The instance name, or the layer name when not named.
            fn get_name(&self) -> String {
                let name = self.inner.get_name();
                if name.is_empty() { self.get_model_name() } else { name }
            }

            fn get_model_name(&self) -> String {
                self.inner.lock().name().to_string()
            }

            /// Serializes the layer in BinaryBrain4's object format.
            fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
                let data = dump_layer(self.boxed().as_ref()).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data))
            }

            /// Loads data written by `dumps` (or by BinaryBrain4) and returns
            /// the bytes that follow the object.
            fn loads<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
                let mut layer = self.boxed();
                let used = load_layer(layer.as_mut(), data).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data[used..]))
            }

            /// BinaryBrain4 `dump`: writes `dumps()` to a file.
            fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
                dump_file(self.boxed().as_ref(), &filename)
            }

            /// BinaryBrain4 `load`: reads a file written by `dump`.
            fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
                load_file(self.boxed().as_mut(), &filename)
            }

            /// The object name of the saved data (e.g. `DenseAffine_fp32`).
            fn get_object_name(&self) -> PyResult<String> {
                object_name(self.boxed().as_ref())
            }

            /// `True` when the layer has an instance name.
            fn is_named(&self) -> bool {
                !self.inner.get_name().is_empty()
            }

            /// Drops the data kept from `forward` for `backward`.
            fn clear(&self) {
                Layer::clear(&mut self.inner.clone());
            }

            #[pyo3(signature = (depth=0))]
            fn print_info(&self, depth: usize) {
                println!("{}", crate::layers::info_string(&self.inner, depth, 70, 0));
            }

            fn get_input_node_size(&self) -> usize {
                Layer::input_shape(&self.inner).iter().product()
            }

            fn get_output_node_size(&self) -> usize {
                Layer::output_shape(&self.inner).iter().product()
            }

            fn __str__(&self) -> String {
                crate::layers::info_string(&self.inner, 1, 70, 0)
            }

            fn __repr__(&self) -> String {
                self.__str__()
            }

            $($extra)*
        }
    };
}

/// `layer.dumps()` written to `filename`.
fn dump_file(layer: &dyn Layer, filename: &std::path::Path) -> PyResult<()> {
    let data = dump_layer(layer).map_err(convert_error)?;
    std::fs::write(filename, data)
        .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))
}

/// Loads `filename` into `layer` (BinaryBrain4 warns about trailing data).
fn load_file(layer: &mut dyn Layer, filename: &std::path::Path) -> PyResult<()> {
    let data = std::fs::read(filename)
        .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))?;
    let used = load_layer(layer, &data).map_err(convert_error)?;
    if used != data.len() {
        println!("[Model.loads] warrning: data is too long");
    }
    Ok(())
}

/// The object name in the header of the saved data.
fn object_name(layer: &dyn Layer) -> PyResult<String> {
    let data = dump_layer(layer).map_err(convert_error)?;
    crate::layers::ObjectReader::new(&data)
        .header()
        .map_err(convert_error)
}

/// BinaryBrain4 `forward_multi` / `backward_multi` / `set_input_shape_multi`
/// of a single-input layer: a list of one item.
fn single_item<T>(items: Vec<T>, what: &str) -> PyResult<T> {
    let count = items.len();
    let mut items = items.into_iter();
    match (items.next(), items.next()) {
        (Some(item), None) => Ok(item),
        _ => Err(PyValueError::new_err(format!(
            "{what}: expected a list of one item, got {count}"
        ))),
    }
}

#[pyclass(module = "binarybrain5", name = "DifferentiableLut")]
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
        momentum=0.9,
        gamma=0.3,
        beta=0.5,
        N=6,
        seed=1,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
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
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = DifferentiableLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_batch_norm(batch_norm)
            .with_binarize(binarize)
            .with_momentum(momentum)
            .with_gamma(gamma)
            .with_beta(beta)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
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

    /// BinaryBrain4 `get_connection_list`: `[output node][input]` connections
    /// (input and output nodes flattened).
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `get_lut_table_list`: `[output node][pattern]` binary LUT
    /// tables.
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `set_connection_list`.
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let rows = self.get_output_node_size();
        let inputs = self.get_input_node_size();
        if connection_list.len() != rows {
            return Err(PyValueError::new_err("connection list: wrong number of output nodes"));
        }
        for (node, row) in connection_list.iter().enumerate() {
            if row.len() != self.get_node_connection_size(node)? {
                return Err(PyValueError::new_err("connection list: wrong number of inputs"));
            }
            if let Some(&bad) = row.iter().find(|&&index| index >= inputs) {
                return Err(PyValueError::new_err(format!(
                    "connection list: input node {bad} out of range"
                )));
            }
        }
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                self.set_node_connection_index(node, i, index)?;
            }
        }
        Ok(())
    }


    /// BinaryBrain4 `get_node_connection_size`: LUT inputs of a node.
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(self.inner.lock().n())
    }

    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// BinaryBrain4 `get_lut_table`: the binary LUT output for input pattern
    /// `bitpos` (computed from the current parameters on each call).
    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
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

    /// BinaryBrain4 `get_mean`: the running mean.
    fn get_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_running_mean(py)
    }

    /// BinaryBrain4 `get_var`: the running variance.
    fn get_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_running_var(py)
    }

    /// BinaryBrain4 `get_gamma`: the batch normalization scale.
    fn get_gamma(&self) -> f32 {
        self.inner.lock().gamma()
    }

    /// BinaryBrain4 `get_beta`: the batch normalization shift.
    fn get_beta(&self) -> f32 {
        self.inner.lock().beta()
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

    #[getter(output_shape)]
    fn output_shape_property(&self) -> Vec<usize> {
        self.inner.lock().output_shape().to_vec()
    }

    #[getter(input_shape)]
    fn input_shape_property(&self) -> Vec<usize> {
        self.inner.lock().input_shape().to_vec()
    }
});

#[pyclass(module = "binarybrain5", name = "AverageLut")]
pub struct PyAverageLut {
    inner: Shared<AverageLut>,
}

layer_methods!(PyAverageLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        connection="serial",
        binarize=true,
        binarize_input=false,
        N=6,
        seed=1,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        connection: &str,
        binarize: bool,
        binarize_input: bool,
        N: usize,
        seed: u64,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = AverageLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_binarize(binarize)
            .with_binarize_input(binarize_input)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// BinaryBrain4 `set_node_connection_index`.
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

    /// BinaryBrain4 `set_connection_list`: `[output node][input]`.
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let n = lut_info(self.boxed().as_ref())?.n;
        if connection_list.len() != self.get_output_node_size()
            || connection_list.iter().any(|row| row.len() != n)
        {
            return Err(PyValueError::new_err("connection list: wrong size"));
        }
        let mut layer = self.inner.lock();
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                layer.set_connection_index(node, i, index).map_err(convert_error)?;
            }
        }
        Ok(())
    }

    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// BinaryBrain4 `get_connection_list`: `[output node][input]` connections
    /// (input and output nodes flattened).
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `get_lut_table_list`: `[output node][pattern]` binary LUT
    /// tables.
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }


    /// BinaryBrain4 `get_node_connection_size`: LUT inputs of a node.
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(lut_info(self.boxed().as_ref())?.n)
    }

    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// BinaryBrain4 `get_lut_table`: the binary LUT output for input pattern
    /// `bitpos` (computed from the current parameters on each call).
    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
    }
});

#[pyclass(module = "binarybrain5", name = "MaxLut")]
pub struct PyMaxLut {
    inner: Shared<MaxLut>,
}

layer_methods!(PyMaxLut {
    /// BinaryBrain4 `MaxLut`: the maximum of `N` connected inputs (the OR of
    /// binary inputs). Unlike BinaryBrain4, `binarize` and `binarize_input`
    /// take effect (binarybrain4-issues.md).
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        name=None,
        N=6,
        connection="serial",
        binarize=true,
        binarize_input=false,
        seed=1,
        bin_dtype=None,
        real_dtype=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        N: usize,
        connection: &str,
        binarize: bool,
        binarize_input: bool,
        seed: u64,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = MaxLut::new(output_shape)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_binarize(binarize)
            .with_binarize_input(binarize_input)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// BinaryBrain4 `set_node_connection_index`.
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

    /// BinaryBrain4 `set_connection_list`: `[output node][input]`.
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let n = lut_info(self.boxed().as_ref())?.n;
        if connection_list.len() != self.get_output_node_size()
            || connection_list.iter().any(|row| row.len() != n)
        {
            return Err(PyValueError::new_err("connection list: wrong size"));
        }
        let mut layer = self.inner.lock();
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                layer.set_connection_index(node, i, index).map_err(convert_error)?;
            }
        }
        Ok(())
    }

    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// BinaryBrain4 `get_connection_list`.
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `get_lut_table_list` (the OR of the inputs).
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(lut_info(self.boxed().as_ref())?.n)
    }

    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
    }
});

#[pyclass(module = "binarybrain5", name = "ConvolutionIm2Col")]
pub struct PyConvolutionIm2Col {
    inner: Shared<ConvolutionIm2Col>,
}

layer_methods!(PyConvolutionIm2Col {
    /// BinaryBrain4 `ConvolutionIm2Col`: `[c, h, w]` frames to `[c, fh, fw]`
    /// columns, one frame per output pixel. Unlike BinaryBrain4,
    /// `border_value` takes effect.
    #[new]
    #[pyo3(signature = (
        filter_size=(1, 1),
        stride=(1, 1),
        *,
        padding="valid",
        border_mode="reflect_101",
        border_value=0.0,
        input_shape=None,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        filter_size: (usize, usize),
        stride: (usize, usize),
        padding: &str,
        border_mode: &str,
        border_value: f32,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = ConvolutionIm2Col::new(filter_size.0, filter_size.1, stride.0, stride.1)
            .and_then(|layer| {
                layer.with_padding(padding, BorderMode::from_name(border_mode), border_value)
            })
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    fn get_filter_size(&self) -> Vec<usize> {
        let (h, w) = self.inner.lock().filter_size();
        vec![h, w]
    }

    fn get_stride(&self) -> Vec<usize> {
        let (y, x) = self.inner.lock().stride();
        vec![y, x]
    }

    fn get_padding(&self) -> &'static str {
        self.inner.lock().padding()
    }

    fn get_border_mode(&self) -> &'static str {
        self.inner.lock().border_mode().name()
    }

    fn get_border_value(&self) -> f32 {
        self.inner.lock().border_value()
    }
});

#[pyclass(module = "binarybrain5", name = "ConvolutionCol2Im")]
pub struct PyConvolutionCol2Im {
    inner: Shared<ConvolutionCol2Im>,
}

layer_methods!(PyConvolutionCol2Im {
    /// BinaryBrain4 `ConvolutionCol2Im`: one frame per pixel of an
    /// `output_size` image back to `[c, h, w]` frames.
    #[new]
    #[pyo3(signature = (output_size=(1, 1), *, input_shape=None, name=None, fw_dtype=None, bw_dtype=None))]
    fn new(
        output_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = ConvolutionCol2Im::new(output_size.0, output_size.1)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    fn set_output_size(&self, output_size: (usize, usize)) -> PyResult<()> {
        self.inner
            .lock()
            .set_output_size(output_size.0, output_size.1)
            .map_err(convert_error)
    }
});

#[pyclass(module = "binarybrain5", name = "MaxPooling")]
pub struct PyMaxPooling {
    inner: Shared<MaxPooling>,
}

layer_methods!(PyMaxPooling {
    /// `fw_dtype=DType.BIT` selects BinaryBrain4's binary backward (the
    /// gradient goes to the first `1` of the window and is dropped for an
    /// all-zero window); the default FP32 gives it to the first maximum.
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, input_shape=None, fw_dtype=None, bw_dtype=None, name=None))]
    fn new(
        filter_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let binary = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = MaxPooling::new(filter_size.0, filter_size.1)
            .map_err(convert_error)?
            .with_binary(binary);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "StochasticMaxPooling")]
pub struct PyStochasticMaxPooling {
    inner: Shared<StochasticMaxPooling>,
}

layer_methods!(PyStochasticMaxPooling {
    /// BinaryBrain4 `StochasticMaxPooling`: OR of probabilities over the
    /// window, `y = 1 - prod(1 - x)`. FP32 only (as BinaryBrain4).
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, input_shape=None, name=None, fw_dtype=None, bw_dtype=None))]
    fn new(
        filter_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if binary_dtype_arg(fw_dtype)? == Some(true) {
            return Err(PyValueError::new_err("StochasticMaxPooling supports fw_dtype=DType.FP32 only"));
        }
        real_dtype_arg(bw_dtype)?;
        let layer =
            StochasticMaxPooling::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "Reduce")]
pub struct PyReduce {
    inner: Shared<Reduce>,
}

layer_methods!(PyReduce {
    /// BinaryBrain4 `Reduce`: `y[o] = mean_i x[o + i * outputs]`. Takes F32
    /// or BIT input (`bin_dtype`) and gives F32.
    #[new]
    #[pyo3(signature = (output_shape=None, integration_size=0, *, input_shape=None, name=None, bin_dtype=None, real_dtype=None))]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        integration_size: usize,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = Reduce::new(output_shape, integration_size).with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "DepthwiseDenseAffineQuantize")]
pub struct PyDepthwiseDenseAffineQuantize {
    inner: Shared<DepthwiseDenseAffineQuantize>,
}

/// `values` as a numpy array of `shape` (the shape of an uninitialized
/// layer is replaced by a flat one).
fn to_numpy_shaped<'py>(
    py: Python<'py>,
    values: &[f32],
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let array = to_numpy_2d(py, values, values.len().max(1))?;
    if shape.iter().product::<usize>() == values.len() && !values.is_empty() {
        array.call_method1("reshape", (shape,))
    } else {
        array.call_method1("reshape", (-1,))
    }
}

layer_methods!(PyDepthwiseDenseAffineQuantize {
    /// BinaryBrain4 `DepthwiseDenseAffineQuantize`: per group of nodes an
    /// affine map with weights quantized to `weight_bits` (step
    /// `weight_scale`) and the input quantized to `input_bits`.
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        input_point_size=0,
        depth_size=0,
        quantize=true,
        weight_bits=8,
        output_bits=16,
        input_bits=0,
        weight_scale=1.0 / 256.0,
        output_scale=1.0 / 256.0,
        input_scale=1.0 / 256.0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        input_point_size: usize,
        depth_size: usize,
        quantize: bool,
        weight_bits: i32,
        output_bits: i32,
        input_bits: i32,
        weight_scale: f32,
        output_scale: f32,
        input_scale: f32,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = DepthwiseDenseAffineQuantize::new(DepthwiseDenseAffineQuantizeConfig {
            output_shape,
            input_point_size,
            depth_size,
            quantize,
            weight_bits,
            output_bits,
            input_bits,
            weight_scale,
            output_scale,
            input_scale,
            initialize_std,
            initializer: initializer.to_string(),
            seed,
        })
        .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// Weights as a `(depth, output_point, input_point)` array.
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// Bias as a `(depth, output_point)` array.
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.bias().map_err(convert_error)?, vec![d, o])
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.0, vec![d, o, i])
    }

    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.1, vec![d, o])
    }

    /// Quantized weights (the weights themselves when quantization is off).
    #[allow(non_snake_case)]
    fn WQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.quantized_weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// Quantized bias (with the weight bits).
    #[allow(non_snake_case)]
    fn bQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.quantized_bias().map_err(convert_error)?, vec![d, o])
    }

    /// Sets the weights and bias (BinaryBrain5 extension).
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let w = from_numpy_f32(W)?;
        let b = from_numpy_f32(b)?;
        self.inner.lock().set_parameters(&w, &b).map_err(convert_error)
    }
});

#[pyclass(module = "binarybrain5", name = "DepthwiseDenseAffine")]
pub struct PyDepthwiseDenseAffine {
    inner: Shared<DepthwiseDenseAffineQuantize>,
}

layer_methods!(PyDepthwiseDenseAffine {
    /// BinaryBrain4 `DepthwiseDenseAffine`: per group of nodes an affine map
    /// (`DepthwiseDenseAffineQuantize` without quantization).
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        input_point_size=0,
        depth_size=0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        input_point_size: usize,
        depth_size: usize,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer =
            DepthwiseDenseAffineQuantize::new_plain(DepthwiseDenseAffineQuantizeConfig {
                output_shape,
                input_point_size,
                depth_size,
                initialize_std,
                initializer: initializer.to_string(),
                seed,
                ..DepthwiseDenseAffineQuantizeConfig::default()
            })
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// Weights as a `(depth, output_point, input_point)` array.
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// Bias as a `(depth, output_point)` array.
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.bias().map_err(convert_error)?, vec![d, o])
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.0, vec![d, o, i])
    }

    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.1, vec![d, o])
    }

    /// Sets the weights and bias (BinaryBrain5 extension).
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let w = from_numpy_f32(W)?;
        let b = from_numpy_f32(b)?;
        self.inner.lock().set_parameters(&w, &b).map_err(convert_error)
    }
});

#[pyclass(module = "binarybrain5", name = "RealToBinary")]
pub struct PyRealToBinary {
    inner: Shared<RealToBinary>,
}

layer_methods!(PyRealToBinary {
    #[new]
    #[pyo3(signature = (
        frame_modulation_size=1,
        *,
        depth_modulation_size=1,
        value_generator=None,
        framewise=false,
        input_range_lo=0.0,
        input_range_hi=1.0,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        frame_modulation_size: usize,
        depth_modulation_size: usize,
        value_generator: Option<&Bound<'_, PyAny>>,
        framewise: bool,
        input_range_lo: f32,
        input_range_hi: f32,
        input_shape: Option<Vec<usize>>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        if value_generator.is_some_and(|v| !v.is_none()) || framewise {
            return Err(PyValueError::new_err(
                "RealToBinary: value_generator and framewise are not supported \
                 (BinaryBrain5 uses the BinaryBrain4 default thresholds)",
            ));
        }
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = RealToBinary::new(frame_modulation_size)
            .and_then(|layer| layer.with_depth_modulation_size(depth_modulation_size))
            .and_then(|layer| layer.with_input_range(input_range_lo, input_range_hi))
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "BinaryToReal")]
pub struct PyBinaryToReal {
    inner: Shared<BinaryToReal>,
}

layer_methods!(PyBinaryToReal {
    #[new]
    /// `frame_integration_size` frames and `depth_integration_size` channel
    /// groups (or the channels down to `output_shape`) are averaged into one
    /// value, as BinaryBrain4.
    #[pyo3(signature = (
        frame_integration_size=1,
        *,
        depth_integration_size=1,
        output_shape=None,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        frame_integration_size: usize,
        depth_integration_size: usize,
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = BinaryToReal::new(frame_integration_size)
            .map_err(convert_error)?
            .with_depth_integration(depth_integration_size, output_shape)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "Convolution2d")]
pub struct PyConvolution2d {
    inner: Shared<Convolution2d>,
    /// The Python sub-layer object (`get_sub_layer`).
    sub_layer: Py<PyAny>,
}

layer_methods!(PyConvolution2d {
    /// `sub_layer` is applied to every `filter_size` window. A list of layers is
    /// wrapped in a `Sequential`. `padding="same"` keeps the image size;
    /// outside pixels follow `border_mode` (`reflect_101`, `reflect`,
    /// `replicate`, `wrap` or `constant` with `border_value`), as BinaryBrain4.
    #[new]
    #[pyo3(signature = (
        sub_layer,
        filter_size=(1, 1),
        stride=(1, 1),
        *,
        input_shape=None,
        padding="valid",
        border_mode="reflect_101",
        border_value=0.0,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sub_layer: &Bound<'_, PyAny>,
        filter_size: (usize, usize),
        stride: (usize, usize),
        input_shape: Option<Vec<usize>>,
        padding: &str,
        border_mode: &str,
        border_value: f32,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        // A list becomes a `Sequential` (as BinaryBrain4).
        let sub_layer = if sub_layer.cast::<PyList>().is_ok() {
            Bound::new(sub_layer.py(), PySequential::new_filled(Some(sub_layer))?)?.into_any()
        } else {
            sub_layer.clone()
        };
        let sub = extract_layer(&sub_layer)?;
        let conv =
            Convolution2d::with_stride(sub, filter_size.0, filter_size.1, stride.0, stride.1)
                .map_err(convert_error)?
                .with_bit_dtype(bit)
                .with_padding(padding, BorderMode::from_name(border_mode), border_value)
                .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(conv), name.as_deref()), input_shape)?,
            sub_layer: sub_layer.unbind(),
        })
    }

    /// The layer applied to each window (BinaryBrain4 `get_sub_layer`).
    fn get_sub_layer(&self, py: Python<'_>) -> Py<PyAny> {
        self.sub_layer.clone_ref(py)
    }

    /// `[sub_layer]` (BinaryBrain4 also lists its internal im2col / col2im
    /// layers; BinaryBrain5 keeps them inside `Convolution2d`).
    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        vec![self.sub_layer.clone_ref(py)]
    }
});

#[pyclass(module = "binarybrain5", name = "Sequential", subclass)]
pub struct PySequential {
    inner: Shared<Sequential>,
    /// The Python layer objects, for indexing (`net[1]`).
    children: std::sync::Mutex<Vec<Py<PyAny>>>,
}

impl PySequential {
    /// A `Sequential` of `layers`.
    fn new_filled(layers: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let sequential = Self {
            inner: Shared::new(Sequential::new()),
            children: std::sync::Mutex::new(Vec::new()),
        };
        sequential.fill(layers, None)?;
        Ok(sequential)
    }

    fn fill(&self, layers: Option<&Bound<'_, PyAny>>, name: Option<&str>) -> PyResult<()> {
        let mut sequential = Sequential::new();
        let mut children = Vec::new();
        if let Some(layers) = layers.filter(|layers| !layers.is_none()) {
            for item in layers.try_iter()? {
                let item = item?;
                sequential.push(extract_layer(&item)?);
                children.push(item.unbind());
            }
        }
        *self.inner.lock() = sequential;
        *self.children.lock().unwrap_or_else(|e| e.into_inner()) = children;
        if let Some(name) = name {
            self.inner.set_name(name);
        }
        Ok(())
    }
}

// Written out (not `layer_methods!`): PyO3 cannot generate the `__init__`
// slot inside a `macro_rules!` expansion.
impl LayerHandle for PySequential {
    fn boxed(&self) -> Box<dyn Layer> {
        Box::new(self.inner.clone())
    }
}

#[pymethods]
impl PySequential {
    /// Fixes the input node shape and returns the output node shape.
    fn set_input_shape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let shape = shape_arg(shape)?;
        Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)
    }

    /// The input node shape of the last `set_input_shape` / `forward`.
    fn get_input_shape(&self) -> Vec<usize> {
        Layer::input_shape(&self.inner)
    }

    /// The output node shape of the last `set_input_shape` / `forward`.
    fn get_output_shape(&self) -> Vec<usize> {
        Layer::output_shape(&self.inner)
    }

    /// BinaryBrain4 `get_info`: the layer structure and shapes as text.
    #[pyo3(signature = (depth=0, *, columns=70, nest=0))]
    fn get_info(&self, depth: usize, columns: usize, nest: usize) -> String {
        crate::layers::info_string(&self.inner, depth, columns, nest)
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
        PyVariables {
            model: std::sync::Mutex::new(Some(self.boxed())),
        }
    }

    /// BinaryBrain4 compatible counterpart of `get_parameters`.
    fn get_gradients(&self) -> PyVariables {
        self.get_parameters()
    }

    #[pyo3(signature = (x, train=true))]
    fn __call__(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
        self.forward(py, x, train)
    }

    /// BinaryBrain4 `send_command`: e.g. `"parameter_lock true"`,
    /// `"switch_model lut"`, `"binary false"`. Containers pass the
    /// command on to their layers; `send_to` limits it to layers of
    /// that layer name or instance name.
    #[pyo3(signature = (command, send_to="all"))]
    fn send_command(&self, command: &str, send_to: &str) {
        let mut layer = self.inner.clone();
        crate::layers::send_command(&mut layer, command, send_to);
    }

    fn set_name(&self, name: &str) {
        self.inner.set_name(name);
    }

    /// The instance name, or the layer name when not named.
    fn get_name(&self) -> String {
        let name = self.inner.get_name();
        if name.is_empty() {
            self.get_model_name()
        } else {
            name
        }
    }

    fn get_model_name(&self) -> String {
        self.inner.lock().name().to_string()
    }

    /// Serializes the layer in BinaryBrain4's object format.
    fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = dump_layer(self.boxed().as_ref()).map_err(convert_error)?;
        Ok(PyBytes::new(py, &data))
    }

    /// Loads data written by `dumps` (or by BinaryBrain4) and returns
    /// the bytes that follow the object.
    fn loads<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let mut layer = self.boxed();
        let used = load_layer(layer.as_mut(), data).map_err(convert_error)?;
        Ok(PyBytes::new(py, &data[used..]))
    }

    /// `Sequential(model_list=None, *, input_shape=None, name=None)`.
    /// Python subclasses call `super().__init__(model_list)`.
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let _ = (args, kwargs);
        Ok(Self {
            inner: Shared::new(Sequential::new()),
            children: std::sync::Mutex::new(Vec::new()),
        })
    }

    #[pyo3(signature = (model_list=None, *, input_shape=None, name=None))]
    fn __init__(
        &self,
        model_list: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> Result<(), PyErr> {
        self.fill(model_list, name.as_deref())?;
        if let Some(shape) = input_shape {
            Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?;
        }
        Ok(())
    }

    fn append(&self, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let boxed = extract_layer(layer)?;
        self.inner.lock().push(boxed);
        self.children
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(layer.clone().unbind());
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.lock().len()
    }

    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<Py<PyAny>> {
        let children = self.children.lock().unwrap_or_else(|e| e.into_inner());
        let len = children.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if !(0..len).contains(&i) {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "index out of range",
            ));
        }
        Ok(children[i as usize].clone_ref(py))
    }

    /// The layers (BinaryBrain4 `get_model_list`).
    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        let children = self.children.lock().unwrap_or_else(|e| e.into_inner());
        children.iter().map(|c| c.clone_ref(py)).collect()
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::new(py, self.get_model_list(py))?;
        Ok(list.call_method0("__iter__")?.unbind())
    }

    /// Replaces the layers (BinaryBrain4 `set_model_list`).
    fn set_model_list(&self, model_list: &Bound<'_, PyAny>) -> PyResult<()> {
        self.fill(Some(model_list), None)
    }

    /// Removes `model` (the same object) from the layers.
    fn remove(&self, py: Python<'_>, model: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut list = self.get_model_list(py);
        let index = list
            .iter()
            .position(|m| m.bind(py).is(model))
            .ok_or_else(|| PyValueError::new_err("Sequential.remove: model not in the list"))?;
        list.remove(index);
        self.fill(Some(PyList::new(py, list)?.as_any()), None)
    }

    fn __setitem__(&self, py: Python<'_>, index: isize, model: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut list = self.get_model_list(py);
        let len = list.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if !(0..len).contains(&i) {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "index out of range",
            ));
        }
        list[i as usize] = model.clone().unbind();
        self.fill(Some(PyList::new(py, list)?.as_any()), None)
    }

    /// BinaryBrain4 `dump`: writes `dumps()` to a file.
    fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
        dump_file(self.boxed().as_ref(), &filename)
    }

    /// BinaryBrain4 `load`: reads a file written by `dump`.
    fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
        load_file(self.boxed().as_mut(), &filename)
    }

    fn get_object_name(&self) -> PyResult<String> {
        object_name(self.boxed().as_ref())
    }

    fn is_named(&self) -> bool {
        !self.inner.get_name().is_empty()
    }

    /// Drops the data kept from `forward` for `backward`.
    fn clear(&self) {
        Layer::clear(&mut self.inner.clone());
    }

    #[pyo3(signature = (depth=0))]
    fn print_info(&self, depth: usize) {
        println!("{}", crate::layers::info_string(&self.inner, depth, 70, 0));
    }

    fn get_input_node_size(&self) -> usize {
        Layer::input_shape(&self.inner).iter().product()
    }

    fn get_output_node_size(&self) -> usize {
        Layer::output_shape(&self.inner).iter().product()
    }

    fn __str__(&self) -> String {
        crate::layers::info_string(&self.inner, 1, 70, 0)
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }

    #[pyo3(signature = (xs, train=true))]
    fn forward_multi(
        &self,
        py: Python<'_>,
        xs: Vec<PyRef<'_, PyFrameBuffer>>,
        train: bool,
    ) -> PyResult<Vec<PyFrameBuffer>> {
        let x = single_item(xs, "forward_multi")?;
        Ok(vec![self.forward(py, &x, train)?])
    }

    fn backward_multi(
        &self,
        py: Python<'_>,
        dys: Vec<PyRef<'_, PyFrameBuffer>>,
    ) -> PyResult<Vec<PyFrameBuffer>> {
        let dy = single_item(dys, "backward_multi")?;
        Ok(vec![self.backward(py, &dy)?])
    }

    fn set_input_shape_multi(&self, shapes: Vec<Vec<usize>>) -> PyResult<Vec<Vec<usize>>> {
        let shape = single_item(shapes, "set_input_shape_multi")?;
        Ok(vec![
            Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?,
        ])
    }
}

#[pyclass(module = "binarybrain5", name = "Switcher")]
pub struct PySwitcher {
    inner: Shared<Switcher>,
    /// The Python model objects by name.
    models: std::sync::Mutex<Vec<(String, Py<PyAny>)>>,
}

layer_methods!(PySwitcher {
    /// BinaryBrain4 `Switcher(model_dict, init_model_name)`: runs one of the
    /// named models; `switch_model(name)` or `send_command("switch_model
    /// name")` selects it. `get_parameters()` gives the parameters of the
    /// model current at `OptimizerAdam.update()`.
    #[new]
    #[pyo3(signature = (model_dict=None, init_model_name=None, *, input_shape=None, name=None))]
    fn new(
        model_dict: Option<&Bound<'_, PyDict>>,
        init_model_name: Option<String>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let mut switcher = Switcher::new();
        let mut models = Vec::new();
        if let Some(dict) = model_dict {
            for (key, value) in dict.iter() {
                let key: String = key.extract()?;
                switcher.insert(&key, extract_layer(&value)?);
                models.push((key, value.unbind()));
            }
        }
        if let Some(model) = init_model_name {
            switcher.switch_model(&model);
        }
        Ok(Self {
            inner: with_input_shape(named(Shared::new(switcher), name.as_deref()), input_shape)?,
            models: std::sync::Mutex::new(models),
        })
    }

    fn switch_model(&self, model_name: &str) {
        self.inner.lock().switch_model(model_name);
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, model)| model.clone_ref(py))
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_string()))
    }

    fn __setitem__(&self, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.lock().insert(&key, extract_layer(value)?);
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        match models.iter_mut().find(|(name, _)| *name == key) {
            Some(entry) => entry.1 = value.clone().unbind(),
            None => models.push((key, value.clone().unbind())),
        }
        Ok(())
    }

    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models.iter().map(|(_, model)| model.clone_ref(py)).collect()
    }

    fn get_current_model_name(&self) -> Option<String> {
        self.inner.lock().current_model_name().map(str::to_string)
    }

    fn get_current_model(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match self.get_current_model_name() {
            Some(name) => Ok(Some(self.__getitem__(py, &name)?)),
            None => Ok(None),
        }
    }
});

#[pyclass(module = "binarybrain5", name = "BinaryLut")]
pub struct PyBinaryLut {
    inner: Shared<BinaryLut>,
}

layer_methods!(PyBinaryLut {
    /// Inference LUT layer (BinaryBrain4 `BinaryLut`): `N`-input binary
    /// tables, imported from a trained `DifferentiableLut` / `AverageLut`.
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        connection="random",
        seed=1,
        N=6,
        fw_dtype=None,
        bw_dtype=None,
        name=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        connection: &str,
        seed: u64,
        N: usize,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = BinaryLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// Copies the connections and binary tables of a LUT layer with the
    /// same shapes (BinaryBrain4 `import_layer`).
    fn import_layer(&self, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let source = extract_layer(layer)?;
        self.inner
            .lock()
            .import_layer(source.as_ref())
            .map_err(convert_error)
    }

    /// New `BinaryLut` with the shapes, connections and tables of a LUT
    /// layer (BinaryBrain4 `BinaryLut.from_sparse_model`).
    #[staticmethod]
    #[pyo3(signature = (layer, *, fw_dtype=None))]
    fn from_sparse_model(
        layer: &Bound<'_, PyAny>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        let source = extract_layer(layer)?;
        let lut = BinaryLut::from_layer(source.as_ref())
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: Shared::new(lut),
        })
    }

    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// BinaryBrain4 `get_connection_list`: `[output node][input]` connections
    /// (input and output nodes flattened).
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `get_lut_table_list`: `[output node][pattern]` binary LUT
    /// tables.
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    /// BinaryBrain4 `set_connection_list`.
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let rows = self.get_output_node_size();
        let inputs = self.get_input_node_size();
        if connection_list.len() != rows {
            return Err(PyValueError::new_err("connection list: wrong number of output nodes"));
        }
        for (node, row) in connection_list.iter().enumerate() {
            if row.len() != self.get_node_connection_size(node)? {
                return Err(PyValueError::new_err("connection list: wrong number of inputs"));
            }
            if let Some(&bad) = row.iter().find(|&&index| index >= inputs) {
                return Err(PyValueError::new_err(format!(
                    "connection list: input node {bad} out of range"
                )));
            }
        }
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                self.set_node_connection_index(node, i, index)?;
            }
        }
        Ok(())
    }


    /// BinaryBrain4 `get_node_connection_size`: LUT inputs of a node.
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(self.inner.lock().n())
    }

    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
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

    fn get_lut_table(&self, node: usize, bitpos: usize) -> bool {
        self.inner.lock().lut_value(node, bitpos)
    }

    fn set_lut_table(&self, node: usize, bitpos: usize, value: bool) {
        self.inner.lock().set_lut_value(node, bitpos, value);
    }

    #[getter(output_shape)]
    fn output_shape_property(&self) -> Vec<usize> {
        self.inner.lock().output_shape().to_vec()
    }

    #[getter(input_shape)]
    fn input_shape_property(&self) -> Vec<usize> {
        self.inner.lock().input_shape().to_vec()
    }
});

// ---------------------------------------------------------------------------
// FP32 layers
// ---------------------------------------------------------------------------

#[pyclass(module = "binarybrain5", name = "DenseAffine")]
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
        name=None,
        dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let layer = DenseAffine::with_output_shape(shape_arg(output_shape)?)
            .map_err(convert_error)?
            .with_initializer(initializer, initialize_std, seed);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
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

#[pyclass(module = "binarybrain5", name = "DenseAffineQuantize")]
pub struct PyDenseAffineQuantize {
    inner: Shared<DenseAffine>,
}

layer_methods!(PyDenseAffineQuantize {
    /// BinaryBrain4 `DenseAffineQuantize`: `DenseAffine` with the input,
    /// weights and output quantized (bit width `0` disables each; a scale
    /// `<= 0` follows the bit width).
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        quantize=true,
        weight_bits=8,
        output_bits=16,
        input_bits=0,
        weight_scale=1.0 / 256.0,
        output_scale=1.0 / 256.0,
        input_scale=1.0 / 256.0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        quantize: bool,
        weight_bits: i32,
        output_bits: i32,
        input_bits: i32,
        weight_scale: f32,
        output_scale: f32,
        input_scale: f32,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => return Err(PyValueError::new_err("DenseAffineQuantize needs output_shape")),
        };
        let layer = DenseAffine::with_output_shape(output_shape)
            .and_then(|layer| {
                layer
                    .with_initializer(initializer, initialize_std, seed)
                    .with_quantize(DenseQuantize {
                        quantize,
                        weight_bits,
                        output_bits,
                        input_bits,
                        weight_scale,
                        output_scale,
                        input_scale,
                    })
            })
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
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

    /// Quantized weights (the weights when quantization is off).
    #[allow(non_snake_case)]
    fn WQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.quantized_weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// Quantized bias (with the weight bits).
    #[allow(non_snake_case)]
    fn bQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().quantized_bias().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// Replaces the weights and bias.
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().set_parameters(w, b).map_err(convert_error)
    }
});

#[pyclass(module = "binarybrain5", name = "BinaryDenseAffine")]
pub struct PyBinaryDenseAffine {
    inner: Shared<BinaryDenseAffine>,
}

layer_methods!(PyBinaryDenseAffine {
    /// BinaryBrain4 `BinaryDenseAffine`: `DenseAffine`, `BatchNormalization`
    /// (`batch_norm`) and `Binarize` (`activation`).
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        batch_norm=true,
        activation=true,
        initialize_std=0.01,
        initializer="",
        momentum=0.9,
        gamma=1.0,
        beta=0.0,
        fix_gamma=false,
        fix_beta=false,
        binary_th=0.0,
        binary_low=-1.0,
        binary_high=1.0,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        seed=1,
        memory_saving=true,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        batch_norm: bool,
        activation: bool,
        initialize_std: f32,
        initializer: &str,
        momentum: f32,
        gamma: f32,
        beta: f32,
        fix_gamma: bool,
        fix_beta: bool,
        binary_th: f32,
        binary_low: f32,
        binary_high: f32,
        hardtanh_min: f32,
        hardtanh_max: f32,
        seed: u64,
        memory_saving: bool,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => return Err(PyValueError::new_err("BinaryDenseAffine needs output_shape")),
        };
        let affine = DenseAffine::with_output_shape(output_shape)
            .map_err(convert_error)?
            .with_initializer(initializer, initialize_std, seed);
        let norm = BatchNormalization::new()
            .with_momentum(momentum)
            .with_initial(gamma, beta)
            .with_fixed(fix_gamma, fix_beta);
        let mut act = Binarize::new()
            .with_threshold(binary_th)
            .with_levels(binary_low, binary_high)
            .with_hardtanh_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        if bit {
            act = act.with_bit_output();
        }
        let layer = BinaryDenseAffine::new(affine, norm, act, bit)
            .with_batch_norm(batch_norm)
            .with_activation(activation)
            .with_memory_saving(memory_saving);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// Weights as an `(output_nodes, input_nodes)` array.
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.affine().weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.affine().input_size())
    }

    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().affine().bias().map_err(convert_error)?;
        to_numpy_1d(py, &values)
    }

    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (values, _) = layer.affine().gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.affine().input_size())
    }

    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (_, values) = self.inner.lock().affine().gradients().map_err(convert_error)?;
        to_numpy_1d(py, &values)
    }

    fn gamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().gamma().map_err(convert_error)?)
    }

    fn beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().beta().map_err(convert_error)?)
    }

    fn dgamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().dgamma().map_err(convert_error)?)
    }

    fn dbeta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().dbeta().map_err(convert_error)?)
    }

    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().batch_stats().map_err(convert_error)?.0)
    }

    fn rstd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().batch_stats().map_err(convert_error)?.1)
    }

    fn running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().running_mean().map_err(convert_error)?)
    }

    fn running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().running_var().map_err(convert_error)?)
    }

    /// Replaces the affine weights and bias (BinaryBrain5 extension).
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().affine_mut().set_parameters(w, b).map_err(convert_error)
    }
});

macro_rules! simple_layer {
    ($py:ident, $name:literal, $rust:ident, $doc:literal) => {
        #[pyclass(module = "binarybrain5", name = $name)]
        pub struct $py {
            inner: Shared<$rust>,
        }

        layer_methods!($py {
            #[doc = $doc]
            #[new]
            ///
            /// `bin_dtype` must be FP32 (no binary mode); `dtype` and
            /// `real_dtype` must be FP32.
            #[pyo3(signature = (*, input_shape=None, name=None, bin_dtype=None, real_dtype=None, dtype=None))]
            fn new(
                input_shape: Option<Vec<usize>>,
                name: Option<String>,
                bin_dtype: Option<&Bound<'_, PyAny>>,
                real_dtype: Option<&Bound<'_, PyAny>>,
                dtype: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                if binary_dtype_arg(bin_dtype)?.unwrap_or(false) {
                    return Err(PyValueError::new_err(concat!(
                        $name,
                        ": bin_dtype=BIT is not supported"
                    )));
                }
                real_dtype_arg(real_dtype)?;
                real_dtype_arg(dtype)?;
                Ok(Self {
                    inner: with_input_shape(
                        named(Shared::new($rust::new()), name.as_deref()),
                        input_shape,
                    )?,
                })
            }
        });
    };
}

#[pyclass(module = "binarybrain5", name = "ReLU")]
pub struct PyReLU {
    inner: Shared<ReLU>,
}

layer_methods!(PyReLU {
    /// Rectified linear unit. As in BinaryBrain4, `bin_dtype=DType.BIT` (or
    /// `send_command("binary true")` for FP32) makes it a `Binarize`
    /// (`x > 0`, hard-tanh backward).
    #[new]
    #[pyo3(signature = (*, input_shape=None, name=None, bin_dtype=None, real_dtype=None))]
    fn new(
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = ReLU::new().with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

simple_layer!(PySigmoid, "Sigmoid", Sigmoid, "Element-wise sigmoid.");
simple_layer!(
    PySoftmax,
    "Softmax",
    Softmax,
    "Softmax over the nodes of each frame."
);

#[pyclass(module = "binarybrain5", name = "AveragePooling")]
pub struct PyAveragePooling {
    inner: Shared<AveragePooling2d>,
}

layer_methods!(PyAveragePooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, name=None))]
    fn new(filter_size: (usize, usize), name: Option<String>) -> PyResult<Self> {
        let layer = AveragePooling2d::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: named(Shared::new(layer), name.as_deref()),
        })
    }
});

#[pyclass(module = "binarybrain5", name = "UpSampling")]
pub struct PyUpSampling {
    inner: Shared<UpSampling>,
}

layer_methods!(PyUpSampling {
    /// BinaryBrain4 `UpSampling`: each pixel fills a `filter_size` block
    /// (`fill=False`: only the block center). BIT input gives BIT output.
    #[new]
    #[pyo3(signature = (
        filter_size=(2, 2),
        *,
        fill=true,
        input_shape=None,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    fn new(
        filter_size: (usize, usize),
        fill: bool,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
                let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = UpSampling::new(filter_size.0, filter_size.1)
            .map_err(convert_error)?
            .with_fill(fill)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "Dropout")]
pub struct PyDropout {
    inner: Shared<Dropout>,
}

layer_methods!(PyDropout {
    /// BinaryBrain4 `Dropout`: drops whole nodes with probability `rate` in
    /// training and scales by `1 - rate` in inference.
    #[new]
    #[pyo3(signature = (
        *,
        rate=0.5,
        input_shape=None,
        seed=1,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    fn new(
        rate: f64,
        input_shape: Option<Vec<usize>>,
        seed: u64,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = Dropout::new(rate, seed)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "Shuffle")]
pub struct PyShuffle {
    inner: Shared<Shuffle>,
}

layer_methods!(PyShuffle {
    /// BinaryBrain4 `Shuffle`: interleaves `shuffle_unit` node groups.
    #[new]
    #[pyo3(signature = (shuffle_unit, *, output_shape=None, input_shape=None, name=None))]
    fn new(
        shuffle_unit: usize,
        output_shape: Option<Vec<usize>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let layer =
            Shuffle::new(shuffle_unit, output_shape.unwrap_or_default()).map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "BitEncode")]
pub struct PyBitEncode {
    inner: Shared<BitEncode>,
}

layer_methods!(PyBitEncode {
    /// BinaryBrain4 `BitEncode`: real values in `[0, 1]` to `bit_size` bits
    /// along the depth.
    #[new]
    #[pyo3(signature = (
        bit_size=1,
        *,
        output_shape=None,
        input_shape=None,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        bit_size: usize,
        output_shape: Option<Vec<usize>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = BitEncode::new(bit_size, output_shape.unwrap_or_default())
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "InsertBitError")]
pub struct PyInsertBitError {
    inner: Shared<InsertBitError>,
}

layer_methods!(PyInsertBitError {
    /// BinaryBrain4 `InsertBitError`: flips binary values (or zeroes them
    /// with `mask_mode`) with probability `error_rate` in training.
    #[new]
    #[pyo3(signature = (
        error_rate,
        mask_mode=false,
        *,
        input_shape=None,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        error_rate: f64,
        mask_mode: bool,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = InsertBitError::new(error_rate, mask_mode)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "Concatenate")]
pub struct PyConcatenate {
    inner: Shared<Concatenate>,
}

layer_methods!(@base PyConcatenate {
    /// BinaryBrain4 `Concatenate`: `forward([x0, x1, ...])` joins the
    /// inputs along the first shape dimension; `backward(dy)` returns the
    /// list of input gradients.
    #[new]
    #[pyo3(signature = (*, input_shape=None, name=None))]
    fn new(input_shape: Option<&Bound<'_, PyAny>>, name: Option<String>) -> PyResult<Self> {
        let layer = Shared::new(Concatenate::new());
        let this = Self {
            inner: named(layer, name.as_deref()),
        };
        if let Some(shape) = input_shape {
            this.set_input_shape_multi(shape)?;
        }
        Ok(this)
    }

    /// `[[c0, h, w], [c1, h, w], ...]` -> `[c0 + c1 + ..., h, w]`.
    fn set_input_shape_multi(&self, shapes: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let shapes: Vec<Vec<usize>> = match shapes.extract::<Vec<Vec<usize>>>() {
            Ok(shapes) => shapes,
            Err(_) => vec![shape_arg(shapes)?],
        };
        self.inner
            .lock()
            .set_input_shape_multi(&shapes)
            .map_err(convert_error)
    }

    #[pyo3(signature = (x, train=true))]
    fn forward(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<PyFrameBuffer> {
        let inputs: Vec<FrameBuffer> = match x.extract::<PyRef<'_, PyFrameBuffer>>() {
            Ok(buffer) => vec![buffer.inner.clone()],
            Err(_) => x
                .try_iter()?
                .map(|item| Ok(item?.extract::<PyRef<'_, PyFrameBuffer>>()?.inner.clone()))
                .collect::<PyResult<_>>()?,
        };
        let layer = self.inner.clone();
        let output = py
            .detach(|| layer.lock().forward_multi(&inputs, train))
            .map_err(convert_error)?;
        Ok(PyFrameBuffer { inner: output })
    }

    #[pyo3(signature = (x, train=true))]
    fn forward_multi(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<Vec<PyFrameBuffer>> {
        Ok(vec![self.forward(py, x, train)?])
    }

    /// The input gradients: a list, or one buffer for a single input.
    fn backward(&self, py: Python<'_>, dy: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let grads = self.backward_multi(py, dy)?;
        if grads.len() == 1 {
            return Ok(grads.into_iter().next().expect("one gradient").into_pyobject(py)?.into_any().unbind());
        }
        Ok(grads.into_pyobject(py)?.into_any().unbind())
    }

    fn backward_multi(&self, py: Python<'_>, dy: &Bound<'_, PyAny>) -> PyResult<Vec<PyFrameBuffer>> {
        let dy = match dy.extract::<PyRef<'_, PyFrameBuffer>>() {
            Ok(buffer) => buffer.inner.clone(),
            Err(_) => {
                let list: Vec<PyRef<'_, PyFrameBuffer>> = dy.extract()?;
                if list.len() != 1 {
                    return Err(PyValueError::new_err("Concatenate.backward takes one gradient"));
                }
                list[0].inner.clone()
            }
        };
        let layer = self.inner.clone();
        let grads = py
            .detach(|| layer.lock().backward_multi(&dy))
            .map_err(convert_error)?;
        Ok(grads.into_iter().map(|inner| PyFrameBuffer { inner }).collect())
    }

    #[pyo3(signature = (x, train=true))]
    fn __call__(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<PyFrameBuffer> {
        self.forward(py, x, train)
    }
});

#[pyclass(module = "binarybrain5", name = "Reshape")]
pub struct PyReshape {
    inner: Shared<Reshape>,
}

layer_methods!(PyReshape {
    #[new]
    #[pyo3(signature = (shape, *, name=None))]
    fn new(shape: &Bound<'_, PyAny>, name: Option<String>) -> PyResult<Self> {
        let layer = Reshape::new(shape_arg(shape)?).map_err(convert_error)?;
        Ok(Self {
            inner: named(Shared::new(layer), name.as_deref()),
        })
    }
});

#[pyclass(module = "binarybrain5", name = "BatchNormalization")]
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
        name=None,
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
        name: Option<String>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let layer = BatchNormalization::new()
            .with_momentum(momentum)
            .with_initial(gamma, beta)
            .with_fixed(fix_gamma, fix_beta);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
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

    /// The batch mean of the last training forward (empty after backward).
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_stats().map_err(convert_error)?.0)
    }

    /// `1 / sqrt(var + eps)` of the last training forward.
    fn rstd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_stats().map_err(convert_error)?.1)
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

#[pyclass(module = "binarybrain5", name = "Binarize")]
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
        input_shape=None,
        binary_th=0.0,
        binary_low=-1.0,
        binary_high=1.0,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_shape: Option<Vec<usize>>,
        binary_th: f32,
        binary_low: f32,
        binary_high: f32,
        hardtanh_min: f32,
        hardtanh_max: f32,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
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
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

#[pyclass(module = "binarybrain5", name = "HardTanh")]
pub struct PyHardTanh {
    inner: Shared<HardTanh>,
}

layer_methods!(PyHardTanh {
    /// BinaryBrain4 `HardTanh`: `y = clamp(x, hardtanh_min, hardtanh_max)`.
    #[new]
    #[pyo3(signature = (
        *,
        input_shape=None,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        input_shape: Option<Vec<usize>>,
        hardtanh_min: f32,
        hardtanh_max: f32,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if binary_dtype_arg(bin_dtype)?.unwrap_or(false) {
            return Err(PyValueError::new_err("HardTanh: bin_dtype=BIT is not supported"));
        }
        real_dtype_arg(real_dtype)?;
        let layer = HardTanh::new()
            .with_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

// ---------------------------------------------------------------------------
// Data types, variables and optimizer
// ---------------------------------------------------------------------------

/// BinaryBrain4 `DType` constants (same values as `binarybrain.DType`).
#[pyclass(module = "binarybrain5", name = "DType")]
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
#[pyclass(module = "binarybrain5", name = "Variables")]
pub struct PyVariables {
    model: std::sync::Mutex<Option<Box<dyn Layer>>>,
}

impl PyVariables {
    fn take_model(&self) -> PyResult<Box<dyn Layer>> {
        self.model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .ok_or_else(|| PyValueError::new_err("variables were already used"))
    }

    /// The parameter values (`grad` = false) or gradients, as copies.
    fn snapshot(&self, grad: bool) -> PyResult<Vec<Vec<f32>>> {
        let mut model = self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let model = model
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("variables were already used"))?;
        let mut values = Vec::new();
        let mut error = None;
        model.visit_parameters(&mut |parameter| match parameter {
            crate::layers::Parameter::Host { value, grad: g } => {
                values.push(if grad { g.to_vec() } else { value.to_vec() })
            }
            #[cfg(feature = "cuda")]
            crate::layers::Parameter::Device {
                value,
                grad: g,
                len,
            } => {
                let ptr = if grad { g } else { value };
                match crate::layers::device::copy_to_host(ptr, len) {
                    Ok(v) => values.push(v),
                    Err(e) => error = Some(e),
                }
            }
        });
        match error {
            Some(e) => Err(convert_error(e)),
            None => Ok(values),
        }
    }
}

#[pymethods]
impl PyVariables {
    /// An empty set; add the parameters of models with `append`.
    #[new]
    fn new() -> Self {
        Self {
            model: std::sync::Mutex::new(Some(Box::new(Sequential::new()))),
        }
    }

    /// Adds the variables of `variables` (which can no longer be used
    /// alone).
    fn append(&self, variables: &PyVariables) -> PyResult<()> {
        let mut all = Sequential::new();
        all.push(self.take_model()?);
        all.push(variables.take_model()?);
        *self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Box::new(all));
        Ok(())
    }

    /// The number of parameter tensors.
    fn get_size(&self) -> PyResult<usize> {
        Ok(self.snapshot(false)?.len())
    }

    fn __len__(&self) -> PyResult<usize> {
        self.get_size()
    }

    /// A 1-D copy of parameter tensor `index` (BinaryBrain4 returns the
    /// tensor itself, shaped).
    fn at(&self, index: usize) -> PyResult<super::PyTensor> {
        let values = self.snapshot(false)?;
        let value = values
            .get(index)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("index out of range"))?;
        let tensor = crate::tensor::Tensor::from_values(
            vec![value.len()],
            crate::tensor::DType::F32,
            value.iter().map(|&v| v as f64).collect(),
            false,
        )
        .map_err(convert_error)?;
        Ok(super::PyTensor { inner: tensor })
    }

    fn __getitem__(&self, index: usize) -> PyResult<super::PyTensor> {
        self.at(index)
    }
}

/// BinaryBrain4 optimizer classes: `set_variables(params, grads)` (or
/// `set_model(net)`), `update()` (= `step()` + `zero_grad()`),
/// `set_learning_rate(lr)`.
macro_rules! py_optimizer {
    ($py:ident, $name:literal, $ty:ty, ($($sig:tt)*), ($($param:ident: $pty:ty),*), $new:expr) => {
        #[pyclass(module = "binarybrain5", name = $name, extends = PyOptimizer)]
        pub struct $py {
            inner: $ty,
            model: Option<std::sync::Mutex<Box<dyn Layer>>>,
        }

        impl $py {
            fn with_model<R>(
                &mut self,
                py: Python<'_>,
                f: impl FnOnce(&mut $ty, &mut dyn Layer) -> Result<R, crate::layers::LayerError> + Send,
            ) -> PyResult<R>
            where
                R: Send,
            {
                let model = self.model.as_mut().ok_or_else(|| {
                    PyValueError::new_err("call set_model() or set_variables() first")
                })?;
                let model = model
                    .get_mut()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let optimizer = &mut self.inner;
                py.detach(|| f(optimizer, model.as_mut())).map_err(convert_error)
            }
        }

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = ($($sig)*))]
            #[allow(unused_variables)]
            fn new($($param: $pty),*) -> PyResult<PyClassInitializer<Self>> {
                Ok(PyClassInitializer::from(PyOptimizer).add_subclass(Self {
                    inner: $new,
                    model: None,
                }))
            }

            /// Registers the model whose parameters are updated.
            fn set_model(&mut self, model: &Bound<'_, PyAny>) -> PyResult<()> {
                self.model = Some(std::sync::Mutex::new(extract_layer(model)?));
                Ok(())
            }

            /// BinaryBrain4 compatible:
            /// `set_variables(net.get_parameters(), net.get_gradients())`.
            fn set_variables(&mut self, params: &PyVariables, grads: &PyVariables) -> PyResult<()> {
                let _ = grads;
                self.model = Some(std::sync::Mutex::new(params.take_model()?));
                Ok(())
            }

            /// Applies one step to the registered model and clears its gradients.
            fn update(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |o, m| o.update(m))
            }

            /// Applies the gradients without clearing them.
            fn step(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |o, m| o.step(m))
            }

            /// Clears the gradients of the registered model.
            fn zero_grad(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |_, m| crate::layers::zero_grad(m))
            }

            /// BinaryBrain4 `set_learning_rate(learning_rate)`.
            #[pyo3(name = "set_learning_rate")]
            fn set_learning_rate_method(&mut self, learning_rate: f32) {
                self.inner.set_learning_rate(learning_rate);
            }

            #[getter]
            fn learning_rate(&self) -> f32 {
                self.inner.learning_rate()
            }

            #[setter]
            fn set_learning_rate(&mut self, learning_rate: f32) {
                self.inner.set_learning_rate(learning_rate);
            }

            /// BinaryBrain4 object format: the hyperparameters (not the
            /// per-parameter state, as BinaryBrain4).
            fn dumps<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                let mut writer = crate::layers::ObjectWriter::new();
                self.inner.dump_object(&mut writer);
                PyBytes::new(py, &writer.into_bytes())
            }

            fn loads<'py>(&mut self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
                let mut reader = crate::layers::ObjectReader::new(data);
                self.inner.load_object(&mut reader).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data[reader.position()..]))
            }

            fn dump(&self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
                std::fs::write(&filename, self.dumps(py).as_bytes())
                    .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))
            }

            fn load(&mut self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
                let data = std::fs::read(&filename)
                    .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))?;
                if !self.loads(py, &data)?.as_bytes().is_empty() {
                    println!("[Model.loads] warrning: data is too long");
                }
                Ok(())
            }

            fn get_object_name(&self) -> String {
                format!("{}_fp32", $name)
            }
        }
    };
}

/// Base class of the optimizers (BinaryBrain4 `Optimizer`), for `isinstance`.
#[pyclass(module = "binarybrain5", name = "Optimizer", subclass)]
pub struct PyOptimizer;

py_optimizer!(
    PyOptimizerAdam,
    "OptimizerAdam",
    OptimizerAdam,
    (learning_rate=0.001, beta1=0.9, beta2=0.999, dtype=None),
    (learning_rate: f32, beta1: f32, beta2: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerAdam::new(learning_rate, beta1, beta2)
);
py_optimizer!(
    PyOptimizerSgd,
    "OptimizerSgd",
    OptimizerSgd,
    (learning_rate=0.001, dtype=None),
    (learning_rate: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerSgd::new(learning_rate)
);
py_optimizer!(
    PyOptimizerAdaGrad,
    "OptimizerAdaGrad",
    OptimizerAdaGrad,
    (learning_rate=0.01, dtype=None),
    (learning_rate: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerAdaGrad::new(learning_rate)
);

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
    module.add_class::<PySwitcher>()?;
    module.add_class::<PyStochasticMaxPooling>()?;
    module.add_class::<PyReduce>()?;
    module.add_class::<PyDepthwiseDenseAffineQuantize>()?;
    module.add_class::<PyDenseAffine>()?;
    module.add_class::<PyReLU>()?;
    module.add_class::<PySigmoid>()?;
    module.add_class::<PySoftmax>()?;
    module.add_class::<PyAveragePooling>()?;
    module.add_class::<PyUpSampling>()?;
    module.add_class::<PyReshape>()?;
    module.add_class::<PyDropout>()?;
    module.add_class::<PyShuffle>()?;
    module.add_class::<PyBitEncode>()?;
    module.add_class::<PyInsertBitError>()?;
    module.add_class::<PyConcatenate>()?;
    module.add_class::<PyMaxLut>()?;
    module.add_class::<PyConvolutionIm2Col>()?;
    module.add_class::<PyConvolutionCol2Im>()?;
    module.add_class::<PyDepthwiseDenseAffine>()?;
    module.add_class::<PyDenseAffineQuantize>()?;
    module.add_class::<PyBinaryDenseAffine>()?;
    module.add_class::<PyBatchNormalization>()?;
    module.add_class::<PyBinarize>()?;
    module.add_class::<PyHardTanh>()?;
    module.add_class::<PyBinaryLut>()?;
    module.add_class::<PyOptimizer>()?;
    module.add_class::<PyOptimizerAdam>()?;
    module.add_class::<PyOptimizerSgd>()?;
    module.add_class::<PyOptimizerAdaGrad>()?;
    module.add_function(wrap_pyfunction!(save_networks, module)?)?;
    module.add_function(wrap_pyfunction!(load_networks, module)?)?;
    module.add_function(wrap_pyfunction!(save_models, module)?)?;
    module.add_function(wrap_pyfunction!(load_models, module)?)?;
    module.add_function(wrap_pyfunction!(get_date_string, module)?)?;
    module.add_function(wrap_pyfunction!(get_version_string, module)?)?;
    module.add_function(wrap_pyfunction!(device_synchronize, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_count, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_name, module)?)?;
    module.add_function(wrap_pyfunction!(set_device, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_properties_string, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_properties, module)?)?;
    module.add_function(wrap_pyfunction!(get_cuda_driver_version, module)?)?;
    module.add_function(wrap_pyfunction!(get_cuda_driver_version_string, module)?)?;
    module.add_function(wrap_pyfunction!(is_device_available, module)?)?;
    module.add_function(wrap_pyfunction!(is_cublas_available, module)?)?;
    module.add_function(wrap_pyfunction!(set_host_only, module)?)?;
    module.add_function(wrap_pyfunction!(omp_set_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_allocated_memory_size, module)?)?;
    module.add_function(wrap_pyfunction!(garbage_collect_device_memory, module)?)?;
    let helpers = PyModule::from_code(
        module.py(),
        &std::ffi::CString::new(include_str!("helpers.py")).expect("no NUL in helpers.py"),
        c"binarybrain5_helpers.py",
        c"binarybrain5._helpers",
    )?;
    for name in helpers
        .getattr("HELPER_FUNCTIONS")?
        .extract::<Vec<String>>()?
    {
        let function = helpers.getattr(name.as_str())?;
        function.setattr("__module__", "binarybrain5")?;
        module.add(name.as_str(), function)?;
    }
    let classes = helpers.call_method1("make_classes", (module,))?;
    for (name, class) in classes.cast::<PyDict>()?.iter() {
        class.setattr("__module__", "binarybrain5")?;
        module.add(name.extract::<String>()?, class)?;
    }
    module.add_function(wrap_pyfunction!(get_latest_path, module)?)?;
    module.add_function(wrap_pyfunction!(make_hls_lut_layer, module)?)?;
    module.add_function(wrap_pyfunction!(dump_hls_lut_layer, module)?)?;
    module.add_function(wrap_pyfunction!(make_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(dump_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(export_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(make_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(dump_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(export_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(
        dump_verilog_readmemb_image_classification,
        module
    )?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Storage and Verilog export (BinaryBrain4 `binarybrain.storage` /
// `binarybrain.verilog`)
// ---------------------------------------------------------------------------

/// A layer, or a list of layers as a `Sequential` (BinaryBrain4 functions
/// accept both).
fn extract_net(net: &Bound<'_, PyAny>) -> PyResult<Box<dyn Layer>> {
    if let Ok(list) = net.cast::<PyList>() {
        let mut sequential = Sequential::new();
        for item in list.iter() {
            sequential.push(extract_layer(&item)?);
        }
        return Ok(Box::new(sequential));
    }
    extract_layer(net)
}

fn unsupported_option(name: &str) -> PyErr {
    PyValueError::new_err(format!("{name} is not supported by binarybrain5"))
}

fn check_file_format(file_format: Option<&str>) -> PyResult<()> {
    match file_format {
        None | Some("bb_net") => Ok(()),
        Some(other) => Err(unsupported_option(&format!("file_format={other:?}"))),
    }
}

/// The `.bb_net` file name of `net`: its `get_name()` (the instance name, or
/// the layer name when unnamed), as BinaryBrain4.
fn instance_file_name(net: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    match net.call_method0("get_name") {
        Ok(name) => Ok(Some(name.extract()?)),
        Err(_) => Ok(None),
    }
}

/// Saves `net` to `<path>/<name>/<net name>.bb_net` (`name` defaults to the
/// date) and keeps `backups` dated directories. Returns the name.
#[pyfunction]
#[pyo3(signature = (path, net, name=None, *, backups=10, write_layers=false, file_format=None))]
fn save_networks(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    name: Option<&str>,
    backups: i64,
    write_layers: bool,
    file_format: Option<&str>,
) -> PyResult<String> {
    if write_layers {
        return Err(unsupported_option("write_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    py.detach(move || {
        crate::layers::save_networks_as(&path, net.as_mut(), name, backups, file_name.as_deref())
    })
    .map_err(convert_error)
}

/// Loads `net` from `<path>/<name>`, or the newest dated directory.
#[pyfunction]
#[pyo3(signature = (path, net, name=None, *, read_layers=false, file_format=None, verbose=true))]
fn load_networks(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    name: Option<&str>,
    read_layers: bool,
    file_format: Option<&str>,
    verbose: bool,
) -> PyResult<bool> {
    if read_layers {
        return Err(unsupported_option("read_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    let loaded = py
        .detach(|| crate::layers::load_networks_as(&path, net.as_mut(), name, file_name.as_deref()))
        .map_err(convert_error)?;
    if !loaded && verbose {
        println!("not loaded : file not found");
    }
    Ok(loaded)
}

#[pyfunction]
#[pyo3(signature = (path, net, *, write_layers=false, file_format=None))]
fn save_models(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    write_layers: bool,
    file_format: Option<&str>,
) -> PyResult<()> {
    if write_layers {
        return Err(unsupported_option("write_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    py.detach(move || crate::layers::save_models(&path, net.as_mut(), file_name.as_deref()))
        .map_err(convert_error)
}

#[pyfunction]
#[pyo3(signature = (path, net, *, read_layers=false, file_format=None, verbose=true))]
fn load_models(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    read_layers: bool,
    file_format: Option<&str>,
    verbose: bool,
) -> PyResult<bool> {
    if read_layers {
        return Err(unsupported_option("read_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    let loaded = py
        .detach(|| {
            let loaded = match file_name.as_deref() {
                Some(file) => crate::layers::load_models(&path, net.as_mut(), Some(file))?,
                None => false,
            };
            if loaded {
                return Ok(true);
            }
            crate::layers::load_models(&path, net.as_mut(), None)
        })
        .map_err(convert_error)?;
    if !loaded && verbose {
        println!("file not found : {}", path.join(net.name()).display());
    }
    Ok(loaded)
}

/// Waits for the queued GPU work (BinaryBrain5 extension, for timing).
#[pyfunction]
fn device_synchronize() -> PyResult<()> {
    crate::layers::device_synchronize().map_err(convert_error)
}

#[pyfunction]
fn get_version_string() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// BinaryBrain4 `get_device_allocated_memory_size`: device bytes held by
/// live buffers (not the cache of freed allocations).
#[pyfunction]
fn get_device_allocated_memory_size() -> usize {
    crate::memory::device_allocated_size()
}

/// BinaryBrain4 `garbage_collect_device_memory`: returns the cached device
/// allocations to CUDA.
#[pyfunction]
fn garbage_collect_device_memory() {
    crate::memory::garbage_collect_device_memory()
}

#[pyfunction]
fn get_device_count() -> usize {
    crate::layers::get_device_count()
}

/// BinaryBrain4 `get_device_name(device)`; `""` without that CUDA device.
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_name(device: usize) -> String {
    crate::layers::get_device_name(device).unwrap_or_default()
}

#[pyfunction]
#[pyo3(signature = (device=0))]
fn set_device(device: usize) -> PyResult<()> {
    crate::layers::set_device(device).map_err(convert_error)
}

/// BinaryBrain4 `get_device_properties_string(device)`; `"no CUDA\n"`
/// without that device.
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_properties_string(device: usize) -> String {
    crate::layers::get_device_properties_string(device).unwrap_or_else(|| "no CUDA\n".into())
}

/// The device properties as a dict (`name : value` of
/// `get_device_properties_string`, numbers as int).
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_properties(
    py: Python<'_>,
    device: usize,
) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    let dict = pyo3::types::PyDict::new(py);
    for line in crate::layers::get_device_properties_string(device)
        .unwrap_or_default()
        .lines()
    {
        if let Some((key, value)) = line.split_once(" : ") {
            let (key, value) = (key.trim(), value.trim());
            match value.parse::<i64>() {
                Ok(number) => dict.set_item(key, number)?,
                Err(_) => dict.set_item(key, value)?,
            }
        }
    }
    Ok(dict)
}

#[pyfunction]
fn get_cuda_driver_version() -> i32 {
    crate::layers::get_cuda_driver_version()
}

/// `"major.minor"` of the CUDA driver version, as BinaryBrain4.
#[pyfunction]
fn get_cuda_driver_version_string() -> String {
    let version = crate::layers::get_cuda_driver_version();
    format!("{}.{}", version / 1000, version % 1000 / 10)
}

/// True when new buffers can use the GPU (CUDA build, a device, and
/// `set_host_only(False)`).
#[pyfunction]
fn is_device_available() -> bool {
    crate::layers::is_device_available()
}

/// True when cuBLAS (used by DenseAffine on the GPU) can be opened: from the
/// pip `nvidia-cublas` package (`pip install binarybrain5[cuda]`), the CUDA
/// Toolkit or LD_LIBRARY_PATH (BinaryBrain5 extension).
#[pyfunction]
fn is_cublas_available() -> bool {
    #[cfg(feature = "cuda")]
    return crate::cuda::runtime::cublas_available();
    #[cfg(not(feature = "cuda"))]
    false
}

/// BinaryBrain4 `set_host_only`: buffers and layers created afterwards stay
/// on the host (CPU) while true.
#[pyfunction]
fn set_host_only(host_only: bool) {
    crate::layers::set_host_only(host_only)
}

/// BinaryBrain4 `omp_set_num_threads`: limits the host worker threads
/// (0: every CPU).
#[pyfunction]
fn omp_set_num_threads(threads: usize) {
    crate::layers::set_num_threads(threads)
}

#[pyfunction]
fn get_date_string() -> String {
    crate::layers::get_date_string()
}

#[pyfunction]
fn get_latest_path(path: std::path::PathBuf) -> Option<String> {
    crate::layers::get_latest_path(&path).map(|p| p.to_string_lossy().into_owned())
}

/// BinaryBrain4 `make_hls_lut_layer`: HLS source of a LUT layer.
#[pyfunction]
fn make_hls_lut_layer(name: &str, lut: &Bound<'_, PyAny>) -> PyResult<String> {
    let layer = extract_layer(lut)?;
    crate::layers::hls::make_hls_lut_layer(name, layer.as_ref()).map_err(convert_error)
}

/// BinaryBrain4 `dump_hls_lut_layer`: writes the HLS source to `f`.
#[pyfunction]
fn dump_hls_lut_layer(f: &Bound<'_, PyAny>, name: &str, lut: &Bound<'_, PyAny>) -> PyResult<()> {
    f.call_method1("write", (make_hls_lut_layer(name, lut)?,))?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (module_name, net, device=""))]
fn make_verilog_lut_layers(
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<String> {
    let net = extract_net(net)?;
    crate::layers::verilog::make_verilog_lut_layers(module_name, net.as_ref(), device)
        .map_err(convert_error)
}

#[pyfunction]
#[pyo3(signature = (f, module_name, net, device=""))]
fn dump_verilog_lut_layers(
    f: &Bound<'_, PyAny>,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    f.call_method1(
        "write",
        (make_verilog_lut_layers(module_name, net, device)?,),
    )?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (file_name, module_name, net, device=""))]
fn export_verilog_lut_layers(
    file_name: std::path::PathBuf,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    let text = make_verilog_lut_layers(module_name, net, device)?;
    std::fs::write(&file_name, text)
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", file_name.display())))
}

#[pyfunction]
#[pyo3(signature = (module_name, net, device=""))]
fn make_verilog_lut_cnv_layers(
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<String> {
    let net = extract_net(net)?;
    crate::layers::verilog::make_verilog_lut_cnv_layers(module_name, net.as_ref(), device)
        .map_err(convert_error)
}

#[pyfunction]
#[pyo3(signature = (f, module_name, net, device=""))]
fn dump_verilog_lut_cnv_layers(
    f: &Bound<'_, PyAny>,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    f.call_method1(
        "write",
        (make_verilog_lut_cnv_layers(module_name, net, device)?,),
    )?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (file_name, module_name, net, device=""))]
fn export_verilog_lut_cnv_layers(
    file_name: std::path::PathBuf,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    let text = make_verilog_lut_cnv_layers(module_name, net, device)?;
    std::fs::write(&file_name, text)
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", file_name.display())))
}

/// `$readmemb` data for RTL simulation: for every sample of `loader`
/// (an iterable of `(images, labels)` mini-batches) the label as
/// `class_digits` binary digits, `_` and the image bits in reverse order.
#[pyfunction]
#[pyo3(signature = (f, loader, *, class_digits=8))]
fn dump_verilog_readmemb_image_classification(
    f: &Bound<'_, PyAny>,
    loader: &Bound<'_, PyAny>,
    class_digits: usize,
) -> PyResult<()> {
    let numpy = PyModule::import(f.py(), "numpy")?;
    for batch in loader.try_iter()? {
        let batch = batch?;
        let images = batch.get_item(0)?;
        let labels = batch.get_item(1)?;
        let images = numpy.getattr("asarray")?.call1((images, "float32"))?;
        let count = images.len()?;
        let images: Vec<Vec<f32>> = images
            .call_method1("reshape", (count, -1))?
            .call_method0("tolist")?
            .extract()?;
        let labels: Vec<usize> = numpy
            .getattr("asarray")?
            .call1((labels,))?
            .call_method1("astype", ("int64",))?
            .call_method0("tolist")?
            .extract()?;
        let text = crate::layers::verilog::make_verilog_readmemb_image_classification(
            &images,
            &labels,
            class_digits,
        );
        f.call_method1("write", (text,))?;
    }
    Ok(())
}
