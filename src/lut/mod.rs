//! BinaryBrain4 compatible LUT network.
//!
//! This module reimplements the LUT-Network building blocks of BinaryBrain4
//! with the same numerical semantics:
//!
//! - [`DifferentiableLut`]: stochastic LUT + batch normalization + binarize
//!   (`DifferentiableLutN` in BinaryBrain4)
//! - [`AverageLut`]: fixed majority-vote LUT
//! - [`Convolution2d`]: im2col -> any sub network -> col2im
//! - [`MaxPooling`]: binary max pooling
//! - [`RealToBinary`] / [`BinaryToReal`]: frame modulation and integration
//! - [`Sequential`]: layer container
//! - [`OptimizerAdam`]: Adam with the BinaryBrain4 update rule
//!
//! Binary values are represented as `0.0` / `1.0` in F32 frame buffers,
//! which matches BinaryBrain4's `BIT` data type (BinaryBrain4's FP32 binary
//! representation uses `-1` / `+1` and is not used here).
//!
//! Layers follow BinaryBrain4's stateful model interface: `forward` with
//! `train = true` keeps what `backward` needs, and `backward` must be called
//! in reverse order of `forward`.

mod average_lut;
mod connection;
mod convolution;
#[cfg(feature = "cuda")]
mod device;
mod differentiable_lut;
mod modulation;
mod optimizer;
mod parallel;
mod pooling;
mod random;
mod sequential;

pub use average_lut::AverageLut;
pub use connection::Connection;
pub use convolution::Convolution2d;
pub use differentiable_lut::DifferentiableLut;
pub use modulation::{BinaryToReal, RealToBinary};
pub use optimizer::OptimizerAdam;
pub use pooling::MaxPooling;
pub use sequential::{Sequential, Shared};

use crate::operators::OperatorError;
use crate::tensor::TensorError;
use std::fmt;

#[derive(Debug)]
pub enum LutError {
    Tensor(TensorError),
    Operator(OperatorError),
    InvalidParameter(String),
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// `backward` was called without a matching training `forward`.
    NoForwardState(&'static str),
}

impl fmt::Display for LutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Operator(error) => write!(f, "{error}"),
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

impl std::error::Error for LutError {}

impl From<TensorError> for LutError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl From<OperatorError> for LutError {
    fn from(value: OperatorError) -> Self {
        Self::Operator(value)
    }
}

/// A trainable or fixed layer of a LUT network.
pub trait Layer: Send {
    /// Short layer name for diagnostics.
    fn name(&self) -> &'static str;

    /// Fixes the input node shape and returns the output node shape.
    /// Connections and parameters are initialized here on first use.
    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LutError>;

    fn forward(
        &mut self,
        input: &crate::FrameBuffer,
        train: bool,
    ) -> Result<crate::FrameBuffer, LutError>;

    fn backward(
        &mut self,
        grad_output: &crate::FrameBuffer,
    ) -> Result<crate::FrameBuffer, LutError>;

    /// Visits `(parameters, gradients)` pairs in a stable order.
    fn visit_parameters(&mut self, _visitor: &mut dyn FnMut(&mut [f32], &mut [f32])) {}

    /// Called by the optimizer after each update (e.g. to clamp parameters).
    fn after_update(&mut self) {}
}

pub(crate) fn node_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub(crate) fn require_f32(input: &crate::FrameBuffer) -> Result<(), LutError> {
    if input.dtype() == crate::DType::F32 {
        Ok(())
    } else {
        Err(LutError::InvalidParameter(format!(
            "LUT layers take F32 frame buffers (0.0 / 1.0 for binary values), got {}",
            input.dtype().name()
        )))
    }
}

#[cfg(test)]
mod tests;

/// Waits until all queued GPU work has finished (no-op without CUDA).
/// Useful for timing measurements.
pub fn device_synchronize() -> Result<(), LutError> {
    #[cfg(feature = "cuda")]
    {
        let code = unsafe { crate::cuda::runtime::bb5_cuda_synchronize() };
        if code != 0 {
            return Err(LutError::Tensor(TensorError::Cuda { code }));
        }
    }
    Ok(())
}
