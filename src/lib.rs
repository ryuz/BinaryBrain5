//! BinaryBrain5 core library.

#[cfg(feature = "cuda")]
mod cuda;
pub mod data;
pub mod dtype;
#[path = "losses/mod.rs"]
pub mod loss;
pub mod lut;
pub mod memory;
pub mod metrics;
pub mod models;
pub mod operators;
#[path = "optimizers/mod.rs"]
pub mod optimizer;
pub mod tensor;

pub mod losses {
    pub use crate::loss::*;
}

pub mod optimizers {
    pub use crate::optimizer::*;
}

pub use data::{DataError, MnistDataset};
pub use loss::LossSoftmaxCrossEntropy;
pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use metrics::MetricsCategoricalAccuracy;
pub use models::{
    AveragePooling2d, Convolution2d, DenseAffine, MaxPooling2d, ModelError, ReLU, Reshape,
    Sequential, Sigmoid, Softmax, UpSampling2d,
};
pub use operators::{
    AverageLut, BinaryToReal, DifferentiableLut, FrameBufferOperator, OperatorError, RealToBinary,
};
pub use optimizer::OptimizerAdam;
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
