//! BinaryBrain5 core library.

#[cfg(feature = "cuda")]
mod cuda;
pub mod data;
pub mod dtype;
pub mod layers;
#[path = "losses/mod.rs"]
pub mod loss;
pub mod memory;
pub mod metrics;
pub mod models;
pub mod tensor;

pub mod losses {
    pub use crate::loss::*;
}

pub use data::{DataError, MnistDataset};
pub use layers::{
    AverageLut, BatchNormalization, Binarize, BinaryToReal, Connection, Convolution2d,
    DifferentiableLut, HardTanh, Layer, LayerError, MaxPooling, OptimizerAdam, Parameter,
    RealToBinary, Sequential, Shared, device_synchronize,
};
pub use loss::LossSoftmaxCrossEntropy;
pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use metrics::MetricsCategoricalAccuracy;
pub use models::{
    AveragePooling2d, DenseAffine, ModelError, ReLU, Reshape, Sigmoid, Softmax, UpSampling2d,
};
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
