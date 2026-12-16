// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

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

    /// Calculates the loss and returns the gradient with respect to `y`
    /// (BinaryBrain4 `LossSoftmaxCrossEntropy`).
    ///
    /// The node shape is `[channels, ...]`: the softmax runs over the
    /// channels of each pixel (one pixel for a one axis shape, as a
    /// classifier output). Per pixel, with `t_max = sum_ch t`, the gradient is
    /// `(t_max * softmax(y) - t) / t_sum` (`t_sum`: the sum of all targets of
    /// the call, the frame count for one-hot targets) and the loss is
    /// `-sum_{t > 0} log(softmax + 1e-7) * t_max`, averaged over `t_sum`.
    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_scaled(y, target, None)
    }

    /// Same as [`Self::calculate`] with the gradient divided by
    /// `mini_batch_size` instead of the target sum (a BinaryBrain5 extension
    /// for a mini batch split into several calls; BinaryBrain4 ignores the
    /// argument).
    pub fn calculate_with_mini_batch_size(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: usize,
    ) -> Result<FrameBuffer, LossError> {
        if mini_batch_size == 0 {
            return Err(LossError::InvalidMiniBatchSize);
        }
        self.calculate_scaled(y, target, Some(mini_batch_size))
    }

    /// Python `calculate(y, t, mini_batch_size=None)`.
    pub fn calculate_optional(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: Option<usize>,
    ) -> Result<FrameBuffer, LossError> {
        match mini_batch_size {
            Some(size) => self.calculate_with_mini_batch_size(y, target, size),
            None => self.calculate(y, target),
        }
    }

    fn calculate_scaled(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: Option<usize>,
    ) -> Result<FrameBuffer, LossError> {
        if y.frame_size() != target.frame_size()
            || y.node_size() != target.node_size()
            || y.node_size() == 0
        {
            return Err(LossError::ShapeMismatch);
        }
        let (channels, pixels) = channel_pixels(target);
        let frames = y.frame_size();
        let scale = |t_sum: f64| match mini_batch_size {
            Some(size) => 1.0 / size as f64,
            None if t_sum > 0.0 => 1.0 / t_sum,
            None => 0.0,
        };

        #[cfg(feature = "cuda")]
        if y.dtype() == DType::F32
            && target.dtype() == DType::F32
            && y.is_device_available()
            && target.is_device_available()
        {
            let statistics = FrameBuffer::new(frames, vec![2 * pixels], DType::F32, false)?;
            let run = |gradient: Option<&FrameBuffer>, stats: bool, gradient_scale: f64| {
                let code = y.with_f32_device_ptr(|logits, logits_stride| {
                    target.with_f32_device_ptr(|labels, labels_stride| {
                        let call = |gradient_ptr: *mut f32, gradient_stride: usize| {
                            let kernel = |statistics_ptr: *mut f32, statistics_stride: usize| {
                                Ok(cuda::softmax_cross_entropy(
                                    logits,
                                    logits_stride,
                                    labels,
                                    labels_stride,
                                    gradient_ptr,
                                    gradient_stride,
                                    statistics_ptr,
                                    statistics_stride,
                                    frames,
                                    channels,
                                    pixels,
                                    gradient_scale,
                                ))
                            };
                            if stats {
                                statistics.with_f32_device_mut_ptr(kernel)
                            } else {
                                kernel(std::ptr::null_mut(), 0)
                            }
                        };
                        match gradient {
                            Some(gradient) => gradient.with_f32_device_mut_ptr(call),
                            None => call(std::ptr::null_mut(), 0),
                        }
                    })
                })?;
                if code != 0 {
                    return Err(LossError::Tensor(TensorError::Cuda { code }));
                }
                Ok(())
            };
            // Pass 1: loss and target sums; pass 2: the scaled gradient.
            run(None, true, 0.0)?;
            let values = statistics.to_vec()?;
            let mut t_sum = 0.0;
            for frame in 0..frames {
                let row = &values[frame * 2 * pixels..(frame + 1) * 2 * pixels];
                self.loss += row[..pixels].iter().sum::<f64>();
                t_sum += row[pixels..].iter().sum::<f64>();
            }
            self.target_count += t_sum;
            let gradient = FrameBuffer::new(frames, y.node_shape().to_vec(), DType::F32, false)?;
            run(Some(&gradient), false, scale(t_sum))?;
            return Ok(gradient);
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        let nodes = y.node_size();
        let t_sum: f64 = labels.iter().sum();
        let gradient_scale = scale(t_sum);
        self.target_count += t_sum;
        let mut gradient = vec![0.0; logits.len()];
        let mut exp = vec![0.0f64; channels];
        for frame in 0..frames {
            let offset = frame * nodes;
            for pixel in 0..pixels {
                let index = |ch: usize| offset + ch * pixels + pixel;
                let max = (0..channels)
                    .map(|ch| logits[index(ch)])
                    .fold(f64::NEG_INFINITY, f64::max);
                for (ch, e) in exp.iter_mut().enumerate() {
                    *e = (logits[index(ch)] - max).exp();
                }
                let sum = exp.iter().sum::<f64>().max(f64::EPSILON);
                let t_max: f64 = (0..channels).map(|ch| labels[index(ch)]).sum();
                for (ch, e) in exp.iter().enumerate() {
                    let p = e / sum;
                    let t = labels[index(ch)];
                    if t > 0.0 {
                        self.loss -= (p + 1.0e-7).ln() * t_max;
                    }
                    gradient[index(ch)] = (t_max * p - t) * gradient_scale;
                }
            }
        }
        Ok(FrameBuffer::from_values(
            frames,
            y.node_shape().to_vec(),
            DType::F32,
            gradient,
            !(y.is_device_available() || target.is_device_available()),
        )?)
    }
}

/// BinaryBrain4's `(channels, pixels)` of a loss / metrics input: channels are
/// the first axis of the node shape.
pub(crate) fn channel_pixels(buffer: &FrameBuffer) -> (usize, usize) {
    let nodes = buffer.node_size();
    match buffer.node_shape().first() {
        Some(&channels) if channels > 0 && nodes.is_multiple_of(channels) => {
            (channels, nodes / channels)
        }
        _ => (nodes, 1),
    }
}

/// Element-wise losses of BinaryBrain4 (`[node][frame]` independent).
#[derive(Clone, Copy)]
enum ElementLoss {
    MeanSquared {
        grad_scale: f32,
        loss_scale: f64,
    },
    SigmoidCrossEntropy {
        batch: f32,
    },
    /// `binary`: BinaryBrain4 `LossBinaryCrossEntropy`, else `LossCrossEntropy`.
    CrossEntropy {
        batch: f32,
        binary: bool,
    },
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
            Self::CrossEntropy { batch, binary } => {
                if t > 0.0 {
                    if binary {
                        ((-1.0 / y) / batch, -(y.ln() as f64))
                    } else {
                        ((-1.0 / y) * t / batch, -(t as f64) * (y.ln() as f64))
                    }
                } else if binary {
                    let y = 1.0 - y;
                    ((1.0 / y) / batch, -(y.ln() as f64))
                } else {
                    (0.0 / batch, 0.0)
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
                            ElementLoss::CrossEntropy { batch, binary } => {
                                cuda::bb5_cross_entropy_f32(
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
                                    i32::from(binary),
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

    /// Python `calculate(y, t, mini_batch_size=None)` (default: frame size).
    pub fn calculate_optional(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: Option<usize>,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_with_mini_batch_size(
            y,
            target,
            mini_batch_size.unwrap_or(target.frame_size()),
        )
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

    /// Python `calculate(y, t, mini_batch_size=None)` (default: frame size).
    pub fn calculate_optional(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
        mini_batch_size: Option<usize>,
    ) -> Result<FrameBuffer, LossError> {
        self.calculate_with_mini_batch_size(
            y,
            target,
            mini_batch_size.unwrap_or(target.frame_size()),
        )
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

macro_rules! cross_entropy_loss {
    ($(#[$doc:meta])* $name:ident, $binary:expr) => {
        $(#[$doc])*
        #[derive(Default)]
        pub struct $name {
            loss: f64,
            frames: f64,
        }

        impl $name {
            pub fn new() -> Self {
                Self::default()
            }

            pub fn clear(&mut self) {
                self.loss = 0.0;
                self.frames = 0.0;
            }

            /// The summed loss divided by the number of frames.
            pub fn get(&self) -> f64 {
                if self.frames == 0.0 {
                    0.0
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

            /// Python `calculate(y, t, mini_batch_size=None)` (default: frame size).
            pub fn calculate_optional(
                &mut self,
                y: &FrameBuffer,
                target: &FrameBuffer,
                mini_batch_size: Option<usize>,
            ) -> Result<FrameBuffer, LossError> {
                self.calculate_with_mini_batch_size(
                    y,
                    target,
                    mini_batch_size.unwrap_or(target.frame_size()),
                )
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
                    ElementLoss::CrossEntropy {
                        batch: mini_batch_size as f32,
                        binary: $binary,
                    },
                )?;
                self.loss += loss;
                self.frames += y.frame_size() as f64;
                Ok(dy)
            }
        }
    };
}

cross_entropy_loss!(
    /// BinaryBrain4 `LossCrossEntropy` for probabilities `y` (e.g. after
    /// `Softmax`): the loss is `-sum(t log y)` averaged over frames and
    /// `dy = -t / y / mini_batch_size`. Nodes with `t <= 0` are skipped.
    LossCrossEntropy,
    false
);
cross_entropy_loss!(
    /// BinaryBrain4 `LossBinaryCrossEntropy` for probabilities `y` (e.g.
    /// after `Sigmoid`), with binary targets (`t > 0` is 1): the loss is
    /// `-log(y)` or `-log(1 - y)` summed over nodes and averaged over frames.
    LossBinaryCrossEntropy,
    true
);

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
mod pixel_tests {
    use super::*;
    use crate::metrics::MetricsCategoricalAccuracy;

    /// BinaryBrain4: `[C, pixels]` targets use a softmax over the channels of
    /// each pixel, `dy = (t_max * softmax - t) / t_sum` and per-pixel accuracy.
    #[test]
    fn softmax_cross_entropy_and_accuracy_run_per_pixel() {
        let (frames, channels, pixels) = (3, 3, 2);
        let nodes = channels * pixels;
        // [frame][ch][pixel]
        let logits: Vec<f64> = (0..frames * nodes)
            .map(|i| ((i * 7 % 11) as f64 - 5.0) * 0.4)
            .collect();
        let mut labels = vec![0.0; frames * nodes];
        // weighted one-hot labels; frame 2 pixel 1 has no label
        for (frame, pixel, ch, w) in [
            (0, 0, 0, 1.0),
            (0, 1, 2, 2.0),
            (1, 0, 1, 1.0),
            (1, 1, 1, 0.5),
            (2, 0, 2, 1.0),
        ] {
            labels[frame * nodes + ch * pixels + pixel] = w;
        }
        let t_sum: f64 = labels.iter().sum();
        let mut sides = vec![true];
        if FrameBuffer::new(1, vec![1], DType::F32, false)
            .unwrap()
            .is_device_available()
        {
            sides.push(false);
        }
        for host_only in sides {
            let y = FrameBuffer::from_values(
                frames,
                vec![channels, pixels],
                DType::F32,
                logits.clone(),
                host_only,
            )
            .unwrap();
            let t = FrameBuffer::from_values(
                frames,
                vec![channels, pixels],
                DType::F32,
                labels.clone(),
                host_only,
            )
            .unwrap();
            let mut loss = LossSoftmaxCrossEntropy::new();
            let dy = loss.calculate(&y, &t).unwrap().to_vec().unwrap();
            let mut expected_loss = 0.0;
            let (mut correct, mut count) = (0, 0);
            for frame in 0..frames {
                for pixel in 0..pixels {
                    let idx = |ch: usize| frame * nodes + ch * pixels + pixel;
                    let max = (0..channels)
                        .map(|c| logits[idx(c)])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = (0..channels).map(|c| (logits[idx(c)] - max).exp()).sum();
                    let t_max: f64 = (0..channels).map(|c| labels[idx(c)]).sum();
                    let arg = (0..channels).fold(0, |a, c| {
                        if logits[idx(c)] > logits[idx(a)] {
                            c
                        } else {
                            a
                        }
                    });
                    if t_max > 0.0 {
                        count += 1;
                        if labels[idx(arg)] > 0.0 {
                            correct += 1;
                        }
                    }
                    for ch in 0..channels {
                        let p = (logits[idx(ch)] - max).exp() / sum;
                        if labels[idx(ch)] > 0.0 {
                            expected_loss -= (p + 1.0e-7).ln() * t_max;
                        }
                        let expected = (t_max * p - labels[idx(ch)]) / t_sum;
                        assert!(
                            (dy[idx(ch)] - expected).abs() < 1.0e-6,
                            "{host_only} {frame} {pixel} {ch}"
                        );
                    }
                }
            }
            assert!(
                (loss.get() - expected_loss / t_sum).abs() < 1.0e-5,
                "{host_only}"
            );
            let mut accuracy = MetricsCategoricalAccuracy::new();
            accuracy.calculate(&y, &t).unwrap();
            assert!(
                (accuracy.get() - correct as f64 / count as f64).abs() < 1.0e-12,
                "{host_only}"
            );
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
    #[test]
    fn cross_entropy_losses_match_binarybrain4() {
        // Probabilities in (0, 1); one-hot style 0/1 targets.
        let y: Vec<f64> = (0..21 * 4)
            .map(|i| 0.05 + 0.9 * ((i * 37 % 23) as f64) / 22.0)
            .collect();
        let (_, t) = data();
        for binary in [false, true] {
            let mut results = Vec::new();
            for host_only in sides() {
                let yb = FrameBuffer::from_values(21, vec![4], DType::F32, y.clone(), host_only)
                    .unwrap();
                let tb = FrameBuffer::from_values(21, vec![4], DType::F32, t.clone(), host_only)
                    .unwrap();
                let (dy, loss) = if binary {
                    let mut loss = LossBinaryCrossEntropy::new();
                    let dy = loss.calculate_with_mini_batch_size(&yb, &tb, 32).unwrap();
                    (dy, loss.get())
                } else {
                    let mut loss = LossCrossEntropy::new();
                    let dy = loss.calculate_with_mini_batch_size(&yb, &tb, 32).unwrap();
                    (dy, loss.get())
                };
                let dy = dy.to_vec().unwrap();
                let mut expected = 0.0f64;
                for i in 0..y.len() {
                    let yv = y[i] as f32;
                    let (d, l) = if t[i] > 0.0 {
                        (-1.0f32 / yv, -(yv.ln() as f64))
                    } else if binary {
                        (1.0f32 / (1.0 - yv), -((1.0 - yv).ln() as f64))
                    } else {
                        (0.0, 0.0)
                    };
                    assert_eq!(dy[i] as f32, d / 32.0, "binary {binary} [{i}]");
                    expected += l;
                }
                assert!((loss - expected / 21.0).abs() < 1e-6);
                results.push(loss);
            }
            if results.len() == 2 {
                assert!((results[0] - results[1]).abs() < 1e-6);
            }
        }
    }
}
