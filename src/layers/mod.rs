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
mod connection;
mod convolution;
#[cfg(feature = "cuda")]
mod device;
mod differentiable_lut;
mod modulation;
mod normalization;
mod optimizer;
mod parallel;
mod pooling;
mod random;
mod sequential;

pub use activation::{Binarize, HardTanh};
pub use average_lut::AverageLut;
pub use connection::Connection;
pub use convolution::Convolution2d;
pub use differentiable_lut::DifferentiableLut;
pub use modulation::{BinaryToReal, RealToBinary};
pub use normalization::BatchNormalization;
pub use optimizer::OptimizerAdam;
pub use pooling::MaxPooling;
pub use sequential::{Sequential, Shared};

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
}

pub(crate) fn node_size(shape: &[usize]) -> usize {
    shape.iter().product()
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

#[cfg(test)]
mod tests;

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
