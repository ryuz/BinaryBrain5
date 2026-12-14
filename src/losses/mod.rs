use crate::tensor::{DType, FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
mod cuda {
    unsafe extern "C" {
        fn bb5_softmax_cross_entropy_f32(
            logits: *const f32,
            logits_stride: u64,
            target: *const f32,
            target_stride: u64,
            gradient: *mut f32,
            gradient_stride: u64,
            statistics: *mut f32,
            statistics_stride: u64,
            frames: u64,
            nodes: u64,
        ) -> i32;
    }

    pub fn softmax_cross_entropy(
        logits: *const f32,
        logits_stride: usize,
        target: *const f32,
        target_stride: usize,
        gradient: *mut f32,
        gradient_stride: usize,
        statistics: *mut f32,
        statistics_stride: usize,
        frames: usize,
        nodes: usize,
    ) -> i32 {
        unsafe {
            bb5_softmax_cross_entropy_f32(
                logits,
                logits_stride as u64,
                target,
                target_stride as u64,
                gradient,
                gradient_stride as u64,
                statistics,
                statistics_stride as u64,
                frames as u64,
                nodes as u64,
            )
        }
    }
}

#[derive(Debug)]
pub enum LossError {
    Tensor(TensorError),
    ShapeMismatch,
}

impl std::fmt::Display for LossError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::ShapeMismatch => write!(f, "loss inputs have incompatible shapes"),
        }
    }
}
impl std::error::Error for LossError {}
impl From<TensorError> for LossError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

pub struct LossSoftmaxCrossEntropy {
    loss: f64,
    target_count: f64,
}

impl Default for LossSoftmaxCrossEntropy {
    fn default() -> Self {
        Self {
            loss: 0.0,
            target_count: 0.0,
        }
    }
}

impl LossSoftmaxCrossEntropy {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.loss = 0.0;
        self.target_count = 0.0;
    }
    pub fn get(&self) -> f64 {
        if self.target_count == 0.0 {
            0.0
        } else {
            self.loss / self.target_count
        }
    }

    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        if y.frame_size() != target.frame_size()
            || y.node_shape() != target.node_shape()
            || y.node_size() == 0
        {
            return Err(LossError::ShapeMismatch);
        }

        #[cfg(feature = "cuda")]
        if y.dtype() == DType::F32
            && target.dtype() == DType::F32
            && y.is_device_available()
            && target.is_device_available()
        {
            let gradient =
                FrameBuffer::new(y.frame_size(), y.node_shape().to_vec(), DType::F32, false)?;
            let statistics = FrameBuffer::new(y.frame_size(), vec![2], DType::F32, false)?;
            let code = y.with_f32_device_ptr(|logits, logits_stride| {
                target.with_f32_device_ptr(|labels, labels_stride| {
                    gradient.with_f32_device_mut_ptr(|gradient_ptr, gradient_stride| {
                        statistics.with_f32_device_mut_ptr(|statistics_ptr, statistics_stride| {
                            Ok(cuda::softmax_cross_entropy(
                                logits,
                                logits_stride,
                                labels,
                                labels_stride,
                                gradient_ptr,
                                gradient_stride,
                                statistics_ptr,
                                statistics_stride,
                                y.frame_size(),
                                y.node_size(),
                            ))
                        })
                    })
                })
            })?;
            if code != 0 {
                return Err(LossError::Tensor(TensorError::Cuda { code }));
            }
            let values = statistics.to_vec()?;
            for frame in 0..y.frame_size() {
                self.loss += values[frame * 2];
                self.target_count += values[frame * 2 + 1];
            }
            return Ok(gradient);
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        let mut gradient = vec![0.0; logits.len()];
        for frame in 0..y.frame_size() {
            let offset = frame * y.node_size();
            let max = logits[offset..offset + y.node_size()]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let exp: Vec<f64> = logits[offset..offset + y.node_size()]
                .iter()
                .map(|v| (*v - max).exp())
                .collect();
            let sum = exp.iter().sum::<f64>().max(f64::EPSILON);
            let target_sum: f64 = labels[offset..offset + y.node_size()].iter().sum();
            if target_sum <= 0.0 {
                continue;
            }

            self.target_count += target_sum;
            for node in 0..y.node_size() {
                let p = exp[node] / sum;
                let t = labels[offset + node];
                if t > 0.0 {
                    self.loss -= t * (p + 1.0e-7).ln();
                }
                gradient[offset + node] = (target_sum * p - t) / target_sum;
            }
        }
        Ok(FrameBuffer::from_values(
            y.frame_size(),
            y.node_shape().to_vec(),
            DType::F32,
            gradient,
            !(y.is_device_available() || target.is_device_available()),
        )?)
    }
}
