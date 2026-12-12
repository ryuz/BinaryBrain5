//! BinaryBrain5 core library.

pub mod memory;
pub mod operators;
pub mod tensor;

pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use operators::{
    BinaryToReal, DifferentiableLut, FrameBufferOperator, OperatorError, RealToBinary,
};
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
