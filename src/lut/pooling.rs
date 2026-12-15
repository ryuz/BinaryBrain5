//! BinaryBrain4 compatible binary `MaxPooling`.
//!
//! Input node shape is `[channels, height, width]`; windows do not overlap
//! and the output size is rounded up (`ceil(h / fh)`), as BinaryBrain4.
//!
//! For binary values the forward pass is a logical OR. Backward follows
//! BinaryBrain4's `BIT` implementation: the gradient goes to the first input
//! of the window (raster order) that is `1`; when every input is `0` the
//! gradient is dropped.

use super::differentiable_lut::zeroed;
use super::parallel::{SharedMut, for_frame_ranges};
use super::{Layer, LutError, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct MaxPooling {
    filter_h: usize,
    filter_w: usize,
    input_shape: Vec<usize>,
    saved_input: Option<FrameBuffer>,
}

impl MaxPooling {
    pub fn new(filter_h: usize, filter_w: usize) -> Result<Self, LutError> {
        if filter_h == 0 || filter_w == 0 {
            return Err(LutError::InvalidParameter(
                "filter size must be nonzero".into(),
            ));
        }
        Ok(Self {
            filter_h,
            filter_w,
            input_shape: Vec::new(),
            saved_input: None,
        })
    }

    fn dims(&self) -> (usize, usize, usize, usize, usize) {
        let (c, h, w) = (
            self.input_shape[0],
            self.input_shape[1],
            self.input_shape[2],
        );
        (
            c,
            h,
            w,
            h.div_ceil(self.filter_h),
            w.div_ceil(self.filter_w),
        )
    }
}

impl Layer for MaxPooling {
    fn name(&self) -> &'static str {
        "MaxPooling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LutError> {
        if input_shape.len() != 3 {
            return Err(LutError::InvalidParameter(
                "MaxPooling input shape must be [channels, height, width]".into(),
            ));
        }
        self.input_shape = input_shape.to_vec();
        let (c, _, _, oh, ow) = self.dims();
        Ok(vec![c, oh, ow])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LutError> {
        require_f32(input)?;
        let output_shape = self.set_input_shape(input.node_shape())?;
        let (channels, h, w, oh, ow) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        let frames = input.frame_size();
        let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for c in 0..channels {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let out_node = (c * oh + oy) * ow + ox;
                                for frame in range.clone() {
                                    let mut max = f32::MIN;
                                    for iy in oy * fh..((oy + 1) * fh).min(h) {
                                        for ix in ox * fw..((ox + 1) * fw).min(w) {
                                            let node = (c * h + iy) * w + ix;
                                            max = max.max(x[node * x_stride + frame]);
                                        }
                                    }
                                    // SAFETY: each worker writes its own frame range.
                                    unsafe { y.write(out_node * y_stride + frame, max) };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        if train {
            self.saved_input = Some(input.clone());
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LutError> {
        let input = self
            .saved_input
            .take()
            .ok_or(LutError::NoForwardState("MaxPooling"))?;
        require_f32(grad_output)?;
        let (channels, h, w, oh, ow) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        let frames = input.frame_size();
        if grad_output.frame_size() != frames || grad_output.node_size() != channels * oh * ow {
            return Err(LutError::ShapeMismatch {
                expected: vec![frames, channels * oh * ow],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        let grad_input = zeroed(frames, &self.input_shape)?;
        input.with_f32_host(|x, x_stride| {
            grad_output.with_f32_host(|dy, dy_stride| {
                grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                    let dx = SharedMut(dx.as_mut_ptr());
                    for_frame_ranges(frames, |range| {
                        for c in 0..channels {
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    let out_node = (c * oh + oy) * ow + ox;
                                    for frame in range.clone() {
                                        let g = dy[out_node * dy_stride + frame];
                                        'window: for iy in oy * fh..((oy + 1) * fh).min(h) {
                                            for ix in ox * fw..((ox + 1) * fw).min(w) {
                                                let node = (c * h + iy) * w + ix;
                                                if x[node * x_stride + frame] > 0.5 {
                                                    // SAFETY: each worker writes its own frames.
                                                    unsafe {
                                                        dx.write(node * dx_stride + frame, g)
                                                    };
                                                    break 'window;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                })
            })
        })???;
        Ok(grad_input)
    }
}
