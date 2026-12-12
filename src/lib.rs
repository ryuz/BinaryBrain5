//! BinaryBrain5 core library.

pub mod memory;

pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
