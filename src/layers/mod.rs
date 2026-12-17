// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Layers of BinaryBrain5 (BinaryBrain4 compatible model interface).
//!
//! Every layer implements [`Layer`], so LUT layers and FP32 layers can be
//! combined freely in a [`Sequential`] or as the filter of a
//! [`Convolution2d`], and trained with [`OptimizerAdam`], as in
//! BinaryBrain4.
//!
//! LUT network layers (same numerical semantics as BinaryBrain4):
//!
//! - [`DifferentiableLut`]: stochastic LUT + batch normalization + binarize
//!   (`DifferentiableLutN` in BinaryBrain4)
//! - [`AverageLut`]: fixed majority-vote LUT
//! - [`RealToBinary`] / [`BinaryToReal`]: frame modulation and integration
//!
//! Generic layers: [`Convolution2d`] (im2col -> any sub network -> col2im),
//! [`MaxPooling`], [`Sequential`], [`BatchNormalization`], [`Binarize`],
//! [`HardTanh`]. FP32 layers (`DenseAffine`, `ReLU`, ...)
//! live in [`crate::models`] and implement [`Layer`] as well.
//!
//! Binary values are represented as `0.0` / `1.0` in F32 frame buffers,
//! which matches BinaryBrain4's `BIT` data type (BinaryBrain4's FP32 binary
//! representation uses `-1` / `+1` and is not used here).
//!
//! Layers follow BinaryBrain4's stateful model interface: `forward` with
//! `train = true` keeps what `backward` needs, and `backward` must be called
//! in reverse order of `forward`. Parameter gradients accumulate until the
//! optimizer applies and clears them.

mod activation;
mod average_lut;
mod binary_dense;
mod binary_lut;
mod connection;
mod convolution;
pub(crate) mod depthwise_dense;
#[cfg(feature = "cuda")]
pub(crate) mod device;
mod differentiable_lut;
pub mod hls;
mod modulation;
mod normalization;
pub mod object;
mod optimizer;
mod parallel;
mod pooling;
mod random;
mod sequential;
mod stochastic;
mod storage;
mod switcher;
mod upsampling;
mod utility;
pub mod verilog;

pub use activation::{Binarize, HardTanh};
pub use average_lut::{AverageKind, AverageLut, LutPool, LutPoolKind, MaxKind, MaxLut};
pub use binary_dense::BinaryDenseAffine;
pub use binary_lut::{BinaryLut, LutTable};
pub use connection::Connection;
pub use convolution::{BorderMode, Convolution2d, ConvolutionCol2Im, ConvolutionIm2Col};
pub use depthwise_dense::{
    DepthwiseDenseAffineQuantize, DepthwiseDenseAffineQuantizeConfig, quantize_signed,
};
pub use differentiable_lut::DifferentiableLut;
pub use modulation::{BinaryToReal, RealToBinary};
pub use normalization::BatchNormalization;
pub use object::{BinarizeBase, ObjectReader, ObjectWriter};

/// `(binary_low, binary_high)` that BinaryBrain4 saves in the `Binarize`
/// part of the FP32 activations that do not set them.
pub(crate) const FP32_LEVELS: (f64, f64) = (-1.0, 1.0);
/// The same for the BIT activations: BinaryBrain4 converts its `Bit`
/// values to `-1` / `+1` (BIT outputs are `0` / `1` all the same).
pub(crate) const BIT_LEVELS: (f64, f64) = (-1.0, 1.0);
pub use optimizer::{OptimizerAdaGrad, OptimizerAdam, OptimizerSgd, zero_grad};
pub use pooling::MaxPooling;
pub use sequential::{Sequential, Shared};
pub use stochastic::{Reduce, StochasticMaxPooling};
pub use storage::{
    dump_layer, get_date_string, get_latest_path, load_layer, load_models, load_networks,
    load_networks_as, save_models, save_networks, save_networks_as,
};
pub use switcher::Switcher;
pub use upsampling::UpSampling;
pub use utility::{BitEncode, Concatenate, Dropout, InsertBitError, Shuffle};

pub(crate) use random::Rng;

use crate::models::ModelError;
use crate::tensor::TensorError;
use std::fmt;

#[derive(Debug)]
pub enum LayerError {
    Tensor(TensorError),
    Model(ModelError),
    InvalidParameter(String),
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// `backward` was called without a matching training `forward`.
    NoForwardState(&'static str),
}

impl fmt::Display for LayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Model(error) => write!(f, "{error}"),
            Self::InvalidParameter(message) => write!(f, "invalid parameter: {message}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected:?}, got {actual:?}")
            }
            Self::NoForwardState(layer) => {
                write!(
                    f,
                    "{layer}: backward requires a preceding forward with train=true"
                )
            }
        }
    }
}

impl std::error::Error for LayerError {}

impl From<TensorError> for LayerError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl From<ModelError> for LayerError {
    fn from(value: ModelError) -> Self {
        match value {
            ModelError::Tensor(error) => Self::Tensor(error),
            other => Self::Model(other),
        }
    }
}

/// A trainable parameter array and its gradient, as handed to optimizers.
pub enum Parameter<'a> {
    /// Host resident values.
    Host {
        value: &'a mut [f32],
        grad: &'a mut [f32],
    },
    /// Device resident values (`len` F32 elements each). The pointers are
    /// valid for the duration of the visitor call; kernels run on the
    /// BinaryBrain5 CUDA stream.
    #[cfg(feature = "cuda")]
    Device {
        value: *mut f32,
        grad: *mut f32,
        len: usize,
    },
}

impl Parameter<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Host { value, .. } => value.len(),
            #[cfg(feature = "cuda")]
            Self::Device { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copies `(values, gradients)` to the host (for inspection and tests).
    pub fn to_host(&self) -> Result<(Vec<f32>, Vec<f32>), LayerError> {
        match self {
            Self::Host { value, grad } => Ok((value.to_vec(), grad.to_vec())),
            #[cfg(feature = "cuda")]
            Self::Device { value, grad, len } => Ok((
                device::copy_to_host(*value, *len)?,
                device::copy_to_host(*grad, *len)?,
            )),
        }
    }
}

/// A trainable or fixed layer (BinaryBrain4's `Model`).
pub trait Layer: Send {
    /// Short layer name for diagnostics.
    fn name(&self) -> &'static str;

    /// Fixes the input node shape and returns the output node shape.
    /// Connections and parameters are initialized here on first use.
    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError>;

    fn forward(
        &mut self,
        input: &crate::FrameBuffer,
        train: bool,
    ) -> Result<crate::FrameBuffer, LayerError>;

    fn backward(
        &mut self,
        grad_output: &crate::FrameBuffer,
    ) -> Result<crate::FrameBuffer, LayerError>;

    /// Visits the parameters in a stable order.
    fn visit_parameters(&mut self, _visitor: &mut dyn FnMut(Parameter<'_>)) {}

    /// Called by the optimizer after each update (e.g. to clamp parameters).
    fn after_update(&mut self) {}

    /// Writes the layer as a BinaryBrain4 object (`DumpObject`, the
    /// `.bb_net` format), header included.
    fn dump_object(&self, _writer: &mut ObjectWriter) -> Result<(), LayerError> {
        Err(object::unsupported(self.name()))
    }

    /// Loads an object written by [`Self::dump_object`] or by BinaryBrain4
    /// into this layer (`LoadObject`).
    fn load_object(&mut self, _reader: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        Err(object::unsupported(self.name()))
    }

    /// The layer as binary LUTs (BinaryBrain4 `SparseModel::GetLutTable`),
    /// for [`BinaryLut::import_layer`] and the Verilog export. `None` for
    /// layers that are not LUT layers.
    fn lut_table(&self) -> Result<Option<LutTable>, LayerError> {
        Ok(None)
    }

    /// Visits the direct sub layers of a container.
    fn visit_layers(&self, _visitor: &mut dyn FnMut(&dyn Layer)) {}

    /// The input node shape (BinaryBrain4 `GetInputShape`); empty when not
    /// known (the Python handles record it, see [`Shared`]).
    fn input_shape(&self) -> Vec<usize> {
        Vec::new()
    }

    /// The output node shape (BinaryBrain4 `GetOutputShape`); empty when not
    /// known.
    fn output_shape(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Extra text of [`info_string`] after the shapes (e.g. LUT settings).
    fn info_text(&self) -> String {
        String::new()
    }

    /// Geometry of a 2D filter layer (`Filter2d` in BinaryBrain4).
    fn filter2d(&self) -> Option<Filter2dInfo> {
        None
    }

    /// BinaryBrain4 `CommandProc`: a command split into words, such as
    /// `["parameter_lock", "true"]`. Unknown commands are ignored.
    fn command(&mut self, _args: &[&str]) {}

    /// The sub layers [`send_command`] passes commands on to (a `Switcher`
    /// passes them to its current model only).
    fn visit_layers_mut(&mut self, _visitor: &mut dyn FnMut(&mut dyn Layer)) {}

    /// Drops the data kept from `forward` for `backward` (BinaryBrain4
    /// `clear`); containers clear their layers.
    fn clear(&mut self) {
        self.visit_layers_mut(&mut |layer| layer.clear());
    }

    /// Instance name (BinaryBrain4 `GetName`); `None` when not named.
    fn instance_name(&self) -> Option<String> {
        None
    }
}

/// Data a layer keeps from `forward(train = true)` for `backward`, kept as a
/// stack as in BinaryBrain4 (`PushFrameBuffer` / `PopFrameBuffer`). A layer
/// used several times in one training step (an unrolled recurrent network,
/// shared weights) gets the data of each `forward` back in reverse order:
/// `forward(a)`, `forward(b)`, `backward(db)`, `backward(da)`.
#[derive(Clone, Debug)]
pub(crate) struct ForwardStack<T>(Vec<T>);

impl<T> Default for ForwardStack<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> ForwardStack<T> {
    pub(crate) fn push(&mut self, value: T) {
        self.0.push(value);
    }

    /// Takes the data of the latest `forward`.
    pub(crate) fn pop(&mut self, layer: &'static str) -> Result<T, LayerError> {
        self.0.pop().ok_or(LayerError::NoForwardState(layer))
    }

    /// [`Self::pop`] without the error.
    pub(crate) fn pop_last(&mut self) -> Option<T> {
        self.0.pop()
    }

    /// The data of the latest `forward`, left on the stack.
    pub(crate) fn top(&self) -> Option<&T> {
        self.0.last()
    }

    pub(crate) fn top_mut(&mut self) -> Option<&mut T> {
        self.0.last_mut()
    }

    pub(crate) fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.0.iter_mut()
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// BinaryBrain4 `send_command`: the layer takes the command when `send_to`
/// is `"all"`, its layer name or its instance name, then passes it on to its
/// sub layers.
pub fn send_command(layer: &mut dyn Layer, command: &str, send_to: &str) {
    if send_to == "all"
        || send_to == layer.name()
        || layer.instance_name().as_deref() == Some(send_to)
    {
        let args: Vec<&str> = command.split_whitespace().collect();
        layer.command(&args);
    }
    layer.visit_layers_mut(&mut |child| send_command(child, command, send_to));
}

/// BinaryBrain4 `EvalBool`.
pub(crate) fn eval_bool(word: &str) -> Option<bool> {
    match word {
        "t" | "true" | "on" | "enable" | "1" => Some(true),
        "f" | "false" | "off" | "disable" | "0" => Some(false),
        _ => None,
    }
}

/// `parameter_lock <bool>` (handled by every layer with parameters).
pub(crate) fn parameter_lock_command(args: &[&str], lock: &mut bool) {
    if let ["parameter_lock", value] = args
        && let Some(value) = eval_bool(value)
    {
        *lock = value;
    }
}

/// Kind of a [`Filter2dInfo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter2dKind {
    Convolution,
    MaxPooling,
}

/// Geometry of a 2D filter layer (`[channels, height, width]` shapes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filter2dInfo {
    pub kind: Filter2dKind,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub filter_h: usize,
    pub filter_w: usize,
}

pub(crate) fn node_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// F32 form of a layer input: BIT frames are unpacked to 0.0 / 1.0, F32 is
/// returned as a shallow clone, other types are rejected.
pub(crate) fn f32_input(input: &crate::FrameBuffer) -> Result<crate::FrameBuffer, LayerError> {
    f32_input_check(input.dtype())?;
    Ok(input.to_f32()?)
}

/// Accepts F32 and BIT layer inputs (layers that read binary values).
pub(crate) fn require_binary(input: &crate::FrameBuffer) -> Result<(), LayerError> {
    f32_input_check(input.dtype())
}

fn f32_input_check(dtype: crate::DType) -> Result<(), LayerError> {
    match dtype {
        crate::DType::F32 | crate::DType::Bit => Ok(()),
        other => Err(LayerError::InvalidParameter(format!(
            "layers take F32 or BIT frame buffers, got {}",
            other.name()
        ))),
    }
}

/// Packs an F32 0/1 layer output to BIT when `bit` (`bin_dtype=BIT`).
pub(crate) fn binary_output(
    output: crate::FrameBuffer,
    bit: bool,
) -> Result<crate::FrameBuffer, LayerError> {
    if bit {
        Ok(output.to_bit()?)
    } else {
        Ok(output)
    }
}

pub(crate) fn require_f32(input: &crate::FrameBuffer) -> Result<(), LayerError> {
    if input.dtype() == crate::DType::F32 {
        Ok(())
    } else {
        Err(LayerError::InvalidParameter(format!(
            "layers take F32 frame buffers (0.0 / 1.0 for binary values), got {}",
            input.dtype().name()
        )))
    }
}

/// BinaryBrain4 `GetInfoString` (`get_info` in Python): a separator and
/// `[ModelName] name` per layer, then the shapes for a leaf layer or the sub
/// layers of a container (down to `depth` levels, `0`: all).
pub fn info_string(layer: &dyn Layer, depth: usize, columns: usize, nest: usize) -> String {
    fn shape(shape: &[usize]) -> String {
        let items: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
        format!("{{{}}}", items.join(", "))
    }
    fn print(layer: &dyn Layer, depth: usize, columns: usize, nest: usize, out: &mut String) {
        let indent = " ".repeat(nest * 2);
        let separator = "-".repeat(columns.saturating_sub(indent.len()));
        out.push_str(&format!("{indent}{separator}\n"));
        out.push_str(&format!(
            "{indent}[{}] {}\n",
            layer.name(),
            layer.instance_name().unwrap_or_default()
        ));
        let mut children = 0;
        layer.visit_layers(&mut |_| children += 1);
        if children == 0 || (depth > 0 && nest + 1 >= depth) {
            out.push_str(&format!(
                "{indent} input  shape : {} output shape : {}{}\n",
                shape(&layer.input_shape()),
                shape(&layer.output_shape()),
                layer.info_text()
            ));
        } else {
            layer.visit_layers(&mut |child| print(child, depth, columns, nest + 1, out));
        }
        if nest == 0 {
            out.push_str(&format!("{indent}{separator}\n"));
        }
    }
    let mut out = String::new();
    print(layer, depth, columns, nest, &mut out);
    out
}

#[cfg(test)]
mod bit_tests;
#[cfg(test)]
mod recurrent_tests;
#[cfg(test)]
mod serialization_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod utility_tests;

/// The number of CUDA devices (`0` without CUDA).
pub fn get_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        let mut count = 0;
        if unsafe { crate::cuda::runtime::cudaGetDeviceCount(&mut count) } == 0 {
            return count.max(0) as usize;
        }
    }
    0
}

/// The name of CUDA device `device` (BinaryBrain4 `get_device_name`), or
/// `None` without that device.
pub fn get_device_name(device: usize) -> Option<String> {
    #[cfg(feature = "cuda")]
    if device < get_device_count() {
        let mut name = [0u8; 256];
        let code = unsafe {
            crate::cuda::runtime::bb5_cuda_device_name(device as i32, name.as_mut_ptr(), 256)
        };
        if code == 0 {
            let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
            return Some(String::from_utf8_lossy(&name[..end]).into_owned());
        }
    }
    let _ = device;
    None
}

/// Selects CUDA device `device` (BinaryBrain4 `set_device`). Call it before
/// any GPU work: the streams and the memory pool belong to the first device.
pub fn set_device(device: usize) -> Result<(), LayerError> {
    if device >= get_device_count() {
        if device == 0 {
            return Ok(()); // no GPU: run on the host
        }
        return Err(LayerError::InvalidParameter(format!(
            "device {device} does not exist ({} devices)",
            get_device_count()
        )));
    }
    #[cfg(feature = "cuda")]
    {
        let code = unsafe { crate::cuda::runtime::bb5_cuda_set_device(device as i32) };
        if code != 0 {
            return Err(LayerError::Tensor(TensorError::Cuda { code }));
        }
    }
    Ok(())
}

pub use crate::memory::{is_device_available, set_host_only};
pub use parallel::set_num_threads;

/// BinaryBrain4 `get_device_properties_string(device)`: the CUDA device
/// properties, one `name : value` per line (`None` without that device).
pub fn get_device_properties_string(device: usize) -> Option<String> {
    #[cfg(feature = "cuda")]
    if device < get_device_count() {
        let mut text = vec![0u8; 4096];
        let code = unsafe {
            crate::cuda::runtime::bb5_cuda_device_properties(
                device as i32,
                text.as_mut_ptr(),
                text.len() as i32,
            )
        };
        if code == 0 {
            let end = text.iter().position(|&c| c == 0).unwrap_or(text.len());
            return Some(String::from_utf8_lossy(&text[..end]).into_owned());
        }
    }
    let _ = device;
    None
}

/// The CUDA driver version (BinaryBrain4 `get_cuda_driver_version`, e.g.
/// 13000), 0 without CUDA.
pub fn get_cuda_driver_version() -> i32 {
    #[cfg(feature = "cuda")]
    {
        let mut version = 0;
        if unsafe { crate::cuda::runtime::bb5_cuda_driver_version(&mut version) } == 0 {
            return version;
        }
    }
    0
}

/// Waits until all queued GPU work has finished (no-op without CUDA).
/// Useful for timing measurements.
pub fn device_synchronize() -> Result<(), LayerError> {
    #[cfg(feature = "cuda")]
    {
        let code = unsafe { crate::cuda::runtime::bb5_cuda_synchronize() };
        if code != 0 {
            return Err(LayerError::Tensor(TensorError::Cuda { code }));
        }
    }
    Ok(())
}
