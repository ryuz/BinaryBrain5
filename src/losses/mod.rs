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
            gradient_scale: f64,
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
        gradient_scale: f64,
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
                gradient_scale,
            )
        }
    }
}

#[derive(Debug)]
pub enum LossError {
    Tensor(TensorError),
    ShapeMismatch,
    InvalidMiniBatchSize,
}

impl std::fmt::Display for LossError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::ShapeMismatch => write!(f, "loss inputs have incompatible shapes"),
            Self::InvalidMiniBatchSize => write!(f, "mini_batch_size must be nonzero"),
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

    /// Calculates the loss and returns the gradient with respect to `y`.
    ///
    /// The gradient is `(softmax(y) - t) / mini_batch_size`, matching
    /// BinaryBrain4, where `mini_batch_size` defaults to the frame size.
    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_with_mini_batch_size(y, target, y.frame_size())
    }

    /// Same as [`Self::calculate`] with an explicit `mini_batch_size`, used
    /// when a mini batch is split into several calls.
    pub fn calculate_with_mini_batch_size(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: usize,
    ) -> Result<FrameBuffer, LossError> {
        if mini_batch_size == 0 {
            return Err(LossError::InvalidMiniBatchSize);
        }
        let gradient_scale = 1.0 / mini_batch_size as f64;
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
                                gradient_scale,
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
                gradient[offset + node] = (target_sum * p - t) * gradient_scale;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// BinaryBrain4 returns `(softmax(y) - t) / mini_batch_size` as gradient.
    fn check_gradient_scale(host_only: bool) {
        // FrameBuffer::from_values / to_vec use frame-major values: [frame][node].
        let frames = 4;
        let logits = vec![2.0, 0.0, 0.5, 0.0, 2.0, 0.5, 1.0, 1.0, -2.0, -1.0, 3.0, 0.0];
        let labels = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let y = FrameBuffer::from_values(frames, vec![3], DType::F32, logits.clone(), host_only)
            .unwrap();
        let t = FrameBuffer::from_values(frames, vec![3], DType::F32, labels.clone(), host_only)
            .unwrap();
        for (mini_batch_size, use_default) in [(frames, true), (8, false)] {
            let mut loss = LossSoftmaxCrossEntropy::new();
            let gradient = if use_default {
                loss.calculate(&y, &t).unwrap()
            } else {
                loss.calculate_with_mini_batch_size(&y, &t, mini_batch_size)
                    .unwrap()
            }
            .to_vec()
            .unwrap();
            for frame in 0..frames {
                let row = &logits[frame * 3..frame * 3 + 3];
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
                for node in 0..3 {
                    let index = frame * 3 + node;
                    let expected =
                        ((row[node] - max).exp() / sum - labels[index]) / mini_batch_size as f64;
                    let actual = gradient[index];
                    assert!(
                        (actual - expected).abs() < 1.0e-6,
                        "frame {frame} node {node}: {actual} != {expected}"
                    );
                }
            }
        }
        let mut loss = LossSoftmaxCrossEntropy::new();
        assert!(matches!(
            loss.calculate_with_mini_batch_size(&y, &t, 0),
            Err(LossError::InvalidMiniBatchSize)
        ));
    }

    #[test]
    fn softmax_cross_entropy_gradient_is_scaled_by_mini_batch_size() {
        check_gradient_scale(true);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_softmax_cross_entropy_gradient_is_scaled_by_mini_batch_size() {
        let probe = FrameBuffer::from_values(1, vec![1], DType::F32, vec![0.0], false).unwrap();
        if probe.is_device_available() {
            check_gradient_scale(false);
        }
    }
}
