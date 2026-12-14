use crate::tensor::{FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
mod cuda {
    unsafe extern "C" {
        fn bb5_categorical_accuracy_f32(
            logits: *const f32,
            logits_stride: u64,
            target: *const f32,
            target_stride: u64,
            statistics: *mut f32,
            statistics_stride: u64,
            frames: u64,
            nodes: u64,
        ) -> i32;
    }

    pub fn categorical_accuracy(
        logits: *const f32,
        logits_stride: usize,
        target: *const f32,
        target_stride: usize,
        statistics: *mut f32,
        statistics_stride: usize,
        frames: usize,
        nodes: usize,
    ) -> i32 {
        unsafe {
            bb5_categorical_accuracy_f32(
                logits,
                logits_stride as u64,
                target,
                target_stride as u64,
                statistics,
                statistics_stride as u64,
                frames as u64,
                nodes as u64,
            )
        }
    }
}

#[derive(Debug)]
pub enum MetricsError {
    Tensor(TensorError),
    ShapeMismatch,
}
impl std::fmt::Display for MetricsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::ShapeMismatch => write!(f, "metrics inputs have incompatible shapes"),
        }
    }
}
impl std::error::Error for MetricsError {}
impl From<TensorError> for MetricsError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

#[derive(Default)]
pub struct MetricsCategoricalAccuracy {
    correct: usize,
    count: usize,
}
impl MetricsCategoricalAccuracy {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.correct = 0;
        self.count = 0;
    }
    pub fn get(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.correct as f64 / self.count as f64
        }
    }

    pub fn calculate(&mut self, y: &FrameBuffer, target: &FrameBuffer) -> Result<(), MetricsError> {
        if y.frame_size() != target.frame_size()
            || y.node_shape() != target.node_shape()
            || y.node_size() == 0
        {
            return Err(MetricsError::ShapeMismatch);
        }

        #[cfg(feature = "cuda")]
        if y.dtype() == crate::tensor::DType::F32
            && target.dtype() == crate::tensor::DType::F32
            && y.is_device_available()
            && target.is_device_available()
        {
            let statistics =
                FrameBuffer::new(y.frame_size(), vec![2], crate::tensor::DType::F32, false)?;
            let code = y.with_f32_device_ptr(|logits, logits_stride| {
                target.with_f32_device_ptr(|labels, labels_stride| {
                    statistics.with_f32_device_mut_ptr(|statistics_ptr, statistics_stride| {
                        Ok(cuda::categorical_accuracy(
                            logits,
                            logits_stride,
                            labels,
                            labels_stride,
                            statistics_ptr,
                            statistics_stride,
                            y.frame_size(),
                            y.node_size(),
                        ))
                    })
                })
            })?;
            if code != 0 {
                return Err(MetricsError::Tensor(TensorError::Cuda { code }));
            }
            let values = statistics.to_vec()?;
            for frame in 0..y.frame_size() {
                self.correct += values[frame * 2] as usize;
                self.count += values[frame * 2 + 1] as usize;
            }
            return Ok(());
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        for frame in 0..y.frame_size() {
            let offset = frame * y.node_size();
            let (mut yi, mut ti) = (0, 0);
            let (mut yv, mut tv) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut valid = false;
            for node in 0..y.node_size() {
                if logits[offset + node] > yv {
                    yv = logits[offset + node];
                    yi = node;
                }

                if labels[offset + node] > tv {
                    tv = labels[offset + node];
                    ti = node;
                }
                valid |= labels[offset + node] > 0.0;
            }
            if valid {
                self.count += 1;
                if yi == ti {
                    self.correct += 1;
                }
            }
        }
        Ok(())
    }
}
