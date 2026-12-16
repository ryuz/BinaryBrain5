// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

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

        // BinaryBrain4: per pixel over the channels (the first axis); valid
        // when some t > 0, correct when t > 0 at the first maximum of y.
        let (channels, pixels) = crate::loss::channel_pixels(target);
        let frames = y.frame_size();
        #[cfg(feature = "cuda")]
        if y.dtype() == crate::tensor::DType::F32
            && target.dtype() == crate::tensor::DType::F32
            && y.is_device_available()
            && target.is_device_available()
        {
            let statistics =
                FrameBuffer::new(frames, vec![2 * pixels], crate::tensor::DType::F32, false)?;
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
                            frames,
                            channels,
                            pixels,
                        ))
                    })
                })
            })?;
            if code != 0 {
                return Err(MetricsError::Tensor(TensorError::Cuda { code }));
            }
            let values = statistics.to_vec()?;
            for frame in 0..frames {
                let row = &values[frame * 2 * pixels..(frame + 1) * 2 * pixels];
                self.correct += row[..pixels].iter().sum::<f64>() as usize;
                self.count += row[pixels..].iter().sum::<f64>() as usize;
            }
            return Ok(());
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        let nodes = y.node_size();
        for frame in 0..frames {
            for pixel in 0..pixels {
                let index = |ch: usize| frame * nodes + ch * pixels + pixel;
                let mut max_y = f64::from(f32::MIN);
                let mut max_t = f64::from(f32::MIN);
                let mut valid = false;
                for ch in 0..channels {
                    let (yv, tv) = (logits[index(ch)], labels[index(ch)]);
                    valid |= tv > 0.0;
                    if yv > max_y {
                        max_y = yv;
                        max_t = tv;
                    }
                }
                if valid {
                    self.count += 1;
                    if max_t > 0.0 {
                        self.correct += 1;
                    }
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
