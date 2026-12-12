//! BinaryBrain5 core library.

pub mod memory;
pub mod tensor;

pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
