//! BinaryBrain4 compatible frame modulation (`RealToBinary`) and
//! integration (`BinaryToReal`).
//!
//! `RealToBinary` with modulation size `M` turns each input frame into `M`
//! binary frames: frame `f * M + i` is `1` when `(x - i / M) * M > 0.5`,
//! i.e. `x > (i + 0.5) / M` (computed in BinaryBrain4's operation order). `BinaryToReal` averages each group of `M`
//! consecutive frames back into one frame and spreads the gradient as `dy / M`.

use super::parallel::{SharedMut, for_frame_ranges};
use super::{Layer, LayerError, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct RealToBinary {
    frame_modulation_size: usize,
    input_range: (f32, f32),
    input_shape: Vec<usize>,
    saved_frames: Option<usize>,
}

impl RealToBinary {
    pub fn new(frame_modulation_size: usize) -> Result<Self, LayerError> {
        if frame_modulation_size == 0 {
            return Err(LayerError::InvalidParameter(
                "frame_modulation_size must be nonzero".into(),
            ));
        }
        Ok(Self {
            frame_modulation_size,
            input_range: (0.0, 1.0),
            input_shape: Vec::new(),
            saved_frames: None,
        })
    }

    pub fn frame_modulation_size(&self) -> usize {
        self.frame_modulation_size
    }

    /// Input value range mapped to `[0, 1]` (BinaryBrain4's
    /// `input_range_lo` / `input_range_hi`, default `(0, 1)`).
    pub fn with_input_range(mut self, lo: f32, hi: f32) -> Result<Self, LayerError> {
        if hi <= lo {
            return Err(LayerError::InvalidParameter(format!(
                "input range must satisfy lo < hi, got ({lo}, {hi})"
            )));
        }
        self.input_range = (lo, hi);
        Ok(self)
    }

    /// BinaryBrain4's modulation: `clamp((x - lo) / (hi - lo) - f / M) * M > 0.5`,
    /// i.e. modulated frame `f` is `1` when `x > (f + 0.5) / M`.
    #[inline]
    fn modulate(&self, value: f32, step: f32, recip: f32, scale: f32, frame: usize) -> f32 {
        let x = (value - self.input_range.0) * scale;
        let y = ((x - frame as f32 * step) * recip).clamp(0.0, 1.0);
        if y > 0.5 { 1.0 } else { 0.0 }
    }
}

impl Layer for RealToBinary {
    fn name(&self) -> &'static str {
        "RealToBinary"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.input_shape = input_shape.to_vec();
        Ok(input_shape.to_vec())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_f32(input)?;
        self.set_input_shape(input.node_shape())?;
        let m = self.frame_modulation_size;
        let frames = input.frame_size();
        let nodes = input.node_size();
        let step = 1.0 / m as f32;
        let recip = m as f32;
        let scale = 1.0 / (self.input_range.1 - self.input_range.0);
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output = super::device::device_buffer(frames * m, &self.input_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_real_to_binary_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    nodes as u64,
                    frames as u64,
                    m as u64,
                    self.input_range.0,
                    scale,
                )
            })?;
            if train {
                self.saved_frames = Some(frames);
            }
            return Ok(output);
        }
        let output = FrameBuffer::new(frames * m, self.input_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for node in 0..nodes {
                        for frame in range.clone() {
                            let value = x[node * x_stride + frame];
                            for i in 0..m {
                                let bit = self.modulate(value, step, recip, scale, i);
                                // SAFETY: output frames f*m..f*m+m belong to input frame f.
                                unsafe { y.write(node * y_stride + frame * m + i, bit) };
                            }
                        }
                    }
                });
            })
        })??;
        if train {
            self.saved_frames = Some(frames);
        }
        Ok(output)
    }

    /// Sums the gradients of the `M` modulated frames (straight-through).
    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LayerError::NoForwardState("RealToBinary"))?;
        require_f32(grad_output)?;
        let m = self.frame_modulation_size;
        check_grad(grad_output, frames * m, &self.input_shape)?;
        let nodes = grad_output.node_size();
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_real_to_binary_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    nodes as u64,
                    frames as u64,
                    m as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let base = node * dy_stride + frame * m;
                        dx[node * dx_stride + frame] = dy[base..base + m].iter().sum();
                    }
                }
            })
        })??;
        Ok(grad_input)
    }
}

pub struct BinaryToReal {
    frame_integration_size: usize,
    input_shape: Vec<usize>,
    saved_frames: Option<usize>,
}

impl BinaryToReal {
    pub fn new(frame_integration_size: usize) -> Result<Self, LayerError> {
        if frame_integration_size == 0 {
            return Err(LayerError::InvalidParameter(
                "frame_integration_size must be nonzero".into(),
            ));
        }
        Ok(Self {
            frame_integration_size,
            input_shape: Vec::new(),
            saved_frames: None,
        })
    }
}

impl Layer for BinaryToReal {
    fn name(&self) -> &'static str {
        "BinaryToReal"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.input_shape = input_shape.to_vec();
        Ok(input_shape.to_vec())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_f32(input)?;
        self.set_input_shape(input.node_shape())?;
        let m = self.frame_integration_size;
        if input.frame_size() % m != 0 {
            return Err(LayerError::InvalidParameter(format!(
                "frame size {} is not a multiple of frame_integration_size {m}",
                input.frame_size()
            )));
        }
        let frames = input.frame_size() / m;
        let nodes = input.node_size();
        let scale = 1.0 / m as f32;
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output = super::device::device_buffer(frames, &self.input_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_binary_to_real_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    nodes as u64,
                    frames as u64,
                    m as u64,
                )
            })?;
            if train {
                self.saved_frames = Some(frames);
            }
            return Ok(output);
        }
        let output = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let base = node * x_stride + frame * m;
                        let ones = x[base..base + m].iter().filter(|&&v| v > 0.0).count();
                        y[node * y_stride + frame] = ones as f32 * scale;
                    }
                }
            })
        })??;
        if train {
            self.saved_frames = Some(frames);
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LayerError::NoForwardState("BinaryToReal"))?;
        require_f32(grad_output)?;
        let m = self.frame_integration_size;
        check_grad(grad_output, frames, &self.input_shape)?;
        let nodes = grad_output.node_size();
        let scale = 1.0 / m as f32;
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames * m, &self.input_shape)?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_binary_to_real_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    nodes as u64,
                    frames as u64,
                    m as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = FrameBuffer::new(frames * m, self.input_shape.clone(), DType::F32, true)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let g = dy[node * dy_stride + frame] * scale;
                        let base = node * dx_stride + frame * m;
                        dx[base..base + m].fill(g);
                    }
                }
            })
        })??;
        Ok(grad_input)
    }
}

fn check_grad(grad: &FrameBuffer, frames: usize, shape: &[usize]) -> Result<(), LayerError> {
    let nodes: usize = shape.iter().product();
    if grad.frame_size() != frames || grad.node_size() != nodes {
        return Err(LayerError::ShapeMismatch {
            expected: vec![frames, nodes],
            actual: vec![grad.frame_size(), grad.node_size()],
        });
    }
    Ok(())
}
