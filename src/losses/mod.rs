use crate::tensor::{DType, FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
use crate::cuda::kernels::losses as cuda;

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
impl From<crate::memory::MemoryError> for LossError {
    fn from(value: crate::memory::MemoryError) -> Self {
        Self::Tensor(TensorError::from(value))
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
            || y.node_size() != target.node_size()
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

/// Element-wise losses of BinaryBrain4 (`[node][frame]` independent).
#[derive(Clone, Copy)]
enum ElementLoss {
    MeanSquared { grad_scale: f32, loss_scale: f64 },
    SigmoidCrossEntropy { batch: f32 },
}

impl ElementLoss {
    /// `(dy, loss)` of one value; the same float operations as the kernels.
    #[inline]
    fn eval(self, y: f32, t: f32) -> (f32, f64) {
        match self {
            Self::MeanSquared {
                grad_scale,
                loss_scale,
            } => {
                let d = y - t;
                let error = d * d;
                let loss = if error.is_nan() {
                    0.0
                } else {
                    error as f64 * loss_scale
                };
                (d * grad_scale, loss)
            }
            Self::SigmoidCrossEntropy { batch } => {
                let s = 1.0 / (1.0 + (-y).exp());
                if t > 0.0 {
                    ((s - 1.0) / batch, -(1.0e-7f32.max(s).ln() as f64))
                } else {
                    (s / batch, -(1.0e-7f32.max(1.0 - s).ln() as f64))
                }
            }
        }
    }
}

/// Returns `dy` and the summed loss; on the device when both inputs are.
fn element_loss(
    y: &FrameBuffer,
    target: &FrameBuffer,
    kind: ElementLoss,
) -> Result<(FrameBuffer, f64), LossError> {
    if y.frame_size() != target.frame_size()
        || y.node_size() != target.node_size()
        || y.node_size() == 0
    {
        return Err(LossError::ShapeMismatch);
    }
    let (y, target) = (y.to_f32()?, target.to_f32()?);
    let (frames, nodes) = (y.frame_size(), y.node_size());
    #[cfg(feature = "cuda")]
    if y.is_device_available() && target.is_device_available() {
        let dy = FrameBuffer::new(frames, y.node_shape().to_vec(), DType::F32, false)?;
        let frame_loss = crate::memory::Memory::new(frames * 8, false)?;
        let code = y.with_f32_device_ptr(|yp, ys| {
            target.with_f32_device_ptr(|tp, ts| {
                dy.with_f32_device_mut_ptr(|dp, ds| {
                    let mut guard = frame_loss.lock_device(true)?;
                    let lp = guard.as_mut_ptr().cast::<f64>();
                    // SAFETY: device pointers of matching shapes.
                    Ok(unsafe {
                        match kind {
                            ElementLoss::MeanSquared {
                                grad_scale,
                                loss_scale,
                            } => cuda::bb5_mean_squared_error_f32(
                                yp,
                                ys as u64,
                                tp,
                                ts as u64,
                                dp,
                                ds as u64,
                                lp,
                                frames as u64,
                                nodes as u64,
                                grad_scale,
                                loss_scale,
                            ),
                            ElementLoss::SigmoidCrossEntropy { batch } => {
                                cuda::bb5_sigmoid_cross_entropy_f32(
                                    yp,
                                    ys as u64,
                                    tp,
                                    ts as u64,
                                    dp,
                                    ds as u64,
                                    lp,
                                    frames as u64,
                                    nodes as u64,
                                    batch,
                                )
                            }
                        }
                    })
                })
            })
        })?;
        if code != 0 {
            return Err(LossError::Tensor(TensorError::Cuda { code }));
        }
        let guard = frame_loss.lock_const()?;
        let bytes: &[u8] = &guard;
        let loss = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .sum();
        return Ok((dy, loss));
    }
    let dy = FrameBuffer::new(frames, y.node_shape().to_vec(), DType::F32, true)?;
    let mut frame_loss = vec![0.0f64; frames];
    y.with_f32_host(|yv, ys| {
        target.with_f32_host(|tv, ts| {
            dy.with_f32_host_mut(true, |dv, ds| {
                for (frame, loss) in frame_loss.iter_mut().enumerate() {
                    for node in 0..nodes {
                        let (d, l) = kind.eval(yv[node * ys + frame], tv[node * ts + frame]);
                        dv[node * ds + frame] = d;
                        *loss += l;
                    }
                }
            })
        })
    })???;
    Ok((dy, frame_loss.iter().sum()))
}

/// BinaryBrain4 `LossMeanSquaredError`.
///
/// `dy = 2 (y - t) / (nodes * mini_batch_size)` and the loss is the mean over
/// frames of `sum((y - t)^2) / nodes`; with `reduction = "sum"` the gradient
/// is `2 (y - t)` and the loss is the plain sum.
#[derive(Default)]
pub struct LossMeanSquaredError {
    reduction_sum: bool,
    loss: f64,
    frames: f64,
}

impl LossMeanSquaredError {
    pub fn new() -> Self {
        Self::default()
    }

    /// `"sum"` or anything else for the mean (BinaryBrain4 `reduction`).
    pub fn with_reduction(reduction: &str) -> Self {
        Self {
            reduction_sum: reduction == "sum",
            ..Self::default()
        }
    }

    pub fn clear(&mut self) {
        self.loss = 0.0;
        self.frames = 0.0;
    }

    pub fn get(&self) -> f64 {
        if self.reduction_sum {
            self.loss
        } else {
            self.loss / self.frames
        }
    }

    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_with_mini_batch_size(y, target, y.frame_size())
    }

    pub fn calculate_with_mini_batch_size(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: usize,
    ) -> Result<FrameBuffer, LossError> {
        if mini_batch_size == 0 {
            return Err(LossError::InvalidMiniBatchSize);
        }
        let nodes = y.node_size();
        let (grad_reduction, loss_scale) = if self.reduction_sum {
            (1.0f32, 1.0)
        } else {
            (
                1.0f32 / (nodes * mini_batch_size) as f32,
                1.0 / nodes as f64,
            )
        };
        let (dy, loss) = element_loss(
            y,
            target,
            ElementLoss::MeanSquared {
                grad_scale: 2.0 * grad_reduction,
                loss_scale,
            },
        )?;
        self.loss += loss;
        self.frames += y.frame_size() as f64;
        Ok(dy)
    }
}

/// BinaryBrain4 `LossSigmoidCrossEntropy`: independent binary cross entropy
/// of every node; the loss is the mean over all values.
#[derive(Default)]
pub struct LossSigmoidCrossEntropy {
    loss: f64,
    count: f64,
}

impl LossSigmoidCrossEntropy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.loss = 0.0;
        self.count = 0.0;
    }

    pub fn get(&self) -> f64 {
        if self.count == 0.0 {
            0.0
        } else {
            self.loss / self.count
        }
    }

    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_with_mini_batch_size(y, target, y.frame_size())
    }

    pub fn calculate_with_mini_batch_size(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: usize,
    ) -> Result<FrameBuffer, LossError> {
        if mini_batch_size == 0 {
            return Err(LossError::InvalidMiniBatchSize);
        }
        let (dy, loss) = element_loss(
            y,
            target,
            ElementLoss::SigmoidCrossEntropy {
                batch: mini_batch_size as f32,
            },
        )?;
        self.loss += loss;
        self.count += (y.frame_size() * y.node_size()) as f64;
        Ok(dy)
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

#[cfg(test)]
mod element_tests {
    use super::*;

    fn sides() -> Vec<bool> {
        let device = FrameBuffer::new(1, vec![1], DType::F32, false)
            .map(|b| b.is_device_available())
            .unwrap_or(false);
        if device {
            vec![true, false]
        } else {
            vec![true]
        }
    }

    fn data() -> (Vec<f64>, Vec<f64>) {
        let y: Vec<f64> = (0..21 * 4)
            .map(|i| ((i * 37 % 23) as f64 - 11.0) / 5.0)
            .collect();
        let t: Vec<f64> = (0..21 * 4)
            .map(|i| ((i * 7 % 5) > 2) as u8 as f64)
            .collect();
        (y, t)
    }

    #[test]
    fn mean_squared_error_matches_binarybrain4() {
        let (y, t) = data();
        for host_only in sides() {
            let yb =
                FrameBuffer::from_values(21, vec![4], DType::F32, y.clone(), host_only).unwrap();
            let tb =
                FrameBuffer::from_values(21, vec![4], DType::F32, t.clone(), host_only).unwrap();
            let mut loss = LossMeanSquaredError::new();
            let dy = loss
                .calculate_with_mini_batch_size(&yb, &tb, 32)
                .unwrap()
                .to_vec()
                .unwrap();
            let mut expected = 0.0;
            for i in 0..y.len() {
                let d = y[i] as f32 - t[i] as f32;
                assert_eq!(dy[i] as f32, d * (2.0 * (1.0 / (4.0 * 32.0f32))));
                expected += (d * d) as f64 / 4.0;
            }
            assert!((loss.get() - expected / 21.0).abs() < 1e-12);
        }
    }

    #[test]
    fn sigmoid_cross_entropy_matches_binarybrain4() {
        let (y, t) = data();
        let mut results = Vec::new();
        for host_only in sides() {
            let yb =
                FrameBuffer::from_values(21, vec![4], DType::F32, y.clone(), host_only).unwrap();
            let tb =
                FrameBuffer::from_values(21, vec![4], DType::F32, t.clone(), host_only).unwrap();
            let mut loss = LossSigmoidCrossEntropy::new();
            let dy = loss.calculate(&yb, &tb).unwrap().to_vec().unwrap();
            for i in 0..y.len() {
                let s = 1.0 / (1.0 + (-(y[i] as f32)).exp());
                let d = if t[i] > 0.0 { s - 1.0 } else { s };
                assert!((dy[i] as f32 - d / 21.0).abs() < 1e-7);
            }
            results.push(loss.get());
        }
        if results.len() == 2 {
            assert!((results[0] - results[1]).abs() < 1e-7);
        }
    }
}
