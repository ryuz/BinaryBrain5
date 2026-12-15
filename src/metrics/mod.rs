use crate::tensor::{FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
use crate::cuda::kernels::metrics as cuda;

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
            || y.node_size() != target.node_size()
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

fn check_shapes(y: &FrameBuffer, target: &FrameBuffer) -> Result<(), MetricsError> {
    if y.frame_size() != target.frame_size()
        || y.node_size() != target.node_size()
        || y.node_size() == 0
    {
        return Err(MetricsError::ShapeMismatch);
    }
    Ok(())
}

/// Runs `f(y, t)` for every value of the host copies (`[node][frame]`).
fn for_each_value(
    y: &FrameBuffer,
    target: &FrameBuffer,
    mut f: impl FnMut(usize, usize, f32, f32),
) -> Result<(), MetricsError> {
    check_shapes(y, target)?;
    let (y, target) = (y.to_f32()?, target.to_f32()?);
    let (frames, nodes) = (y.frame_size(), y.node_size());
    y.with_f32_host(|yv, ys| {
        target.with_f32_host(|tv, ts| {
            for frame in 0..frames {
                for node in 0..nodes {
                    f(frame, node, yv[node * ys + frame], tv[node * ts + frame]);
                }
            }
        })
    })??;
    Ok(())
}

/// BinaryBrain4 `MetricsBinaryCategoricalAccuracy`: every node is a binary
/// classification; correct when `t > 0` and `y > 0.5`, or `t == 0` and
/// `y <= 0.5`.
#[derive(Default)]
pub struct MetricsBinaryCategoricalAccuracy {
    correct: usize,
    count: usize,
}

impl MetricsBinaryCategoricalAccuracy {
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
        let (mut correct, mut count) = (0, 0);
        for_each_value(y, target, |_, _, y, t| {
            if (t > 0.0 && y > 0.5) || (t == 0.0 && y <= 0.5) {
                correct += 1;
            }
            count += 1;
        })?;
        self.correct += correct;
        self.count += count;
        Ok(())
    }
}

/// BinaryBrain4 `MetricsMeanSquaredError`: mean over frames of
/// `sum((t - y)^2) / nodes` (smaller is better).
#[derive(Default)]
pub struct MetricsMeanSquaredError {
    error: f64,
    frames: usize,
}

impl MetricsMeanSquaredError {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.error = 0.0;
        self.frames = 0;
    }
    pub fn get(&self) -> f64 {
        self.error / self.frames as f64
    }
    pub fn calculate(&mut self, y: &FrameBuffer, target: &FrameBuffer) -> Result<(), MetricsError> {
        let nodes = y.node_size() as f64;
        let mut error = 0.0f64;
        for_each_value(y, target, |_, _, y, t| {
            let d = t - y;
            error += (d * d) as f64 / nodes;
        })?;
        self.error += error;
        self.frames += y.frame_size();
        Ok(())
    }
}
