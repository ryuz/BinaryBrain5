// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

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
    AverageLut, BatchNormalization, Binarize, BinaryDenseAffine, BinaryLut, BinaryToReal,
    BitEncode, BorderMode, Concatenate, Connection, Convolution2d, DepthwiseDenseAffineQuantize,
    DepthwiseDenseAffineQuantizeConfig, DifferentiableLut, Dropout, Filter2dInfo, Filter2dKind,
    HardTanh, InsertBitError, Layer, LayerError, LutTable, MaxLut, MaxPooling, ObjectReader,
    ObjectWriter, OptimizerAdaGrad, OptimizerAdam, OptimizerSgd, Parameter, RealToBinary, Reduce,
    Sequential, Shared, Shuffle, StochasticMaxPooling, Switcher, UpSampling, device_synchronize,
    dump_layer, get_date_string, get_latest_path, load_layer, load_models, load_networks,
    load_networks_as, save_models, save_networks, save_networks_as, send_command, verilog,
};
pub use loss::{
    LossBinaryCrossEntropy, LossCrossEntropy, LossMeanSquaredError, LossSigmoidCrossEntropy,
    LossSoftmaxCrossEntropy,
};
pub use memory::{DeviceConstGuard, DeviceGuard, HostConstGuard, HostGuard, Memory, MemoryError};
pub use metrics::{
    MetricsBinaryCategoricalAccuracy, MetricsCategoricalAccuracy, MetricsMeanSquaredError,
};
pub use models::{
    AveragePooling2d, DenseAffine, DenseQuantize, ModelError, ReLU, Reshape, Sigmoid, Softmax,
};
pub use tensor::{DType, FrameBuffer, Tensor, TensorError};

#[cfg(feature = "python")]
mod python;
