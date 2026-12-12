//! BinaryBrain5 core library.

pub mod loss;
pub mod memory;
pub mod metrics;
pub mod operators;
pub mod optimizer;
pub mod tensor;

pub use loss::LossSoftmaxCrossEntropy;
pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use metrics::MetricsCategoricalAccuracy;
pub use operators::{
    BinaryToReal, DifferentiableLut, FrameBufferOperator, OperatorError, RealToBinary,
};
pub use optimizer::OptimizerAdam;
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
