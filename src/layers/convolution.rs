//! BinaryBrain4 compatible `Convolution2d` container.
//!
//! The input node shape is `[channels, height, width]`. Each output pixel of
//! each input frame becomes one frame of the sub network (im2col): frame
//! `f * (oh * ow) + oy * ow + ox` with node shape `[channels, fh, fw]`
//! (node `(c * fh + fy) * fw + fx`). The sub network output nodes become the
//! output channels (col2im): output node shape `[out_channels, oh, ow]`.
//! Only `"valid"` padding is supported, like BinaryBrain4's default.

use super::differentiable_lut::zeroed;
use super::parallel::{SharedMut, for_frame_ranges, map_ranges};
use super::{Layer, LayerError, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct Convolution2d {
    layer: Box<dyn Layer>,
    filter_h: usize,
    filter_w: usize,
    stride_y: usize,
    stride_x: usize,
    input_shape: Vec<usize>,
    output_channels: usize,
    output_h: usize,
    output_w: usize,
    saved_frames: Option<usize>,
}

impl Convolution2d {
    pub fn new(
        layer: Box<dyn Layer>,
        filter_h: usize,
        filter_w: usize,
    ) -> Result<Self, LayerError> {
        Self::with_stride(layer, filter_h, filter_w, 1, 1)
    }

    pub fn with_stride(
        layer: Box<dyn Layer>,
        filter_h: usize,
        filter_w: usize,
        stride_y: usize,
        stride_x: usize,
    ) -> Result<Self, LayerError> {
        if filter_h == 0 || filter_w == 0 || stride_y == 0 || stride_x == 0 {
            return Err(LayerError::InvalidParameter(
                "filter size and stride must be nonzero".into(),
            ));
        }
        Ok(Self {
            layer,
            filter_h,
            filter_w,
            stride_y,
            stride_x,
            input_shape: Vec::new(),
            output_channels: 0,
            output_h: 0,
            output_w: 0,
            saved_frames: None,
        })
    }

    pub fn layer(&self) -> &dyn Layer {
        self.layer.as_ref()
    }

    pub fn layer_mut(&mut self) -> &mut dyn Layer {
        self.layer.as_mut()
    }

    fn col_shape(&self) -> Vec<usize> {
        vec![self.input_shape[0], self.filter_h, self.filter_w]
    }

    fn im2col(&self, input: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let (c_size, h, w) = (
            self.input_shape[0],
            self.input_shape[1],
            self.input_shape[2],
        );
        let (fh, fw) = (self.filter_h, self.filter_w);
        let (oh, ow) = (self.output_h, self.output_w);
        let (sy, sx) = (self.stride_y, self.stride_x);
        let pixels = oh * ow;
        let frames = input.frame_size() * pixels;
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let col = super::device::device_buffer(frames, &self.col_shape())?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = col.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_im2col_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    c_size as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    oh as u64,
                    ow as u64,
                    sy as u64,
                    sx as u64,
                    input.frame_size() as u64,
                )
            })?;
            return Ok(col);
        }
        let col = FrameBuffer::new(frames, self.col_shape(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            col.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for c in 0..c_size {
                        for fy in 0..fh {
                            for fx in 0..fw {
                                let col_node = (c * fh + fy) * fw + fx;
                                for frame in range.clone() {
                                    let (input_frame, pixel) = (frame / pixels, frame % pixels);
                                    let iy = (pixel / ow) * sy + fy;
                                    let ix = (pixel % ow) * sx + fx;
                                    let node = (c * h + iy) * w + ix;
                                    // SAFETY: each worker writes its own frame range.
                                    unsafe {
                                        y.write(
                                            col_node * y_stride + frame,
                                            x[node * x_stride + input_frame],
                                        )
                                    };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        Ok(col)
    }

    fn im2col_backward(
        &self,
        grad_col: &FrameBuffer,
        frames: usize,
    ) -> Result<FrameBuffer, LayerError> {
        let (c_size, h, w) = (
            self.input_shape[0],
            self.input_shape[1],
            self.input_shape[2],
        );
        let (fh, fw) = (self.filter_h, self.filter_w);
        let (oh, ow) = (self.output_h, self.output_w);
        let (sy, sx) = (self.stride_y, self.stride_x);
        let pixels = oh * ow;
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_col) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (dy, dy_stride) = grad_col.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_im2col_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    c_size as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    oh as u64,
                    ow as u64,
                    sy as u64,
                    sx as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = zeroed(frames, &self.input_shape)?;
        grad_col.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                let dx = SharedMut(dx.as_mut_ptr());
                // Each worker owns a range of input frames.
                map_ranges(frames, 8, 1, |range| {
                    for c in 0..c_size {
                        for fy in 0..fh {
                            for fx in 0..fw {
                                let col_node = (c * fh + fy) * fw + fx;
                                for input_frame in range.clone() {
                                    for pixel in 0..pixels {
                                        let iy = (pixel / ow) * sy + fy;
                                        let ix = (pixel % ow) * sx + fx;
                                        let node = (c * h + iy) * w + ix;
                                        let g =
                                            dy[col_node * dy_stride + input_frame * pixels + pixel];
                                        // SAFETY: each worker writes its own input frames.
                                        unsafe { dx.add(node * dx_stride + input_frame, g) };
                                    }
                                }
                            }
                        }
                    }
                });
            })
        })??;
        Ok(grad_input)
    }
}

/// `[out_channels][f * pixels + p]` <-> `[out_channels * pixels + p][f]`.
fn col2im(
    input: &FrameBuffer,
    frames: usize,
    channels: usize,
    pixels: usize,
    output_shape: Vec<usize>,
) -> Result<FrameBuffer, LayerError> {
    #[cfg(feature = "cuda")]
    if super::device::use_device(input) {
        let output = super::device::device_buffer(frames, &output_shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (y, y_stride) = output.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::lut::bb5_lut_col2im_forward(
                x,
                x_stride as u64,
                y,
                y_stride as u64,
                channels as u64,
                pixels as u64,
                frames as u64,
            )
        })?;
        return Ok(output);
    }
    let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
    input.with_f32_host(|x, x_stride| {
        output.with_f32_host_mut(true, |y, y_stride| {
            let y = SharedMut(y.as_mut_ptr());
            map_ranges(frames, 8, 1, |range| {
                for c in 0..channels {
                    for frame in range.clone() {
                        for pixel in 0..pixels {
                            let value = x[c * x_stride + frame * pixels + pixel];
                            // SAFETY: each worker writes its own frames.
                            unsafe { y.write((c * pixels + pixel) * y_stride + frame, value) };
                        }
                    }
                }
            });
        })
    })??;
    Ok(output)
}

fn col2im_backward(
    grad_output: &FrameBuffer,
    frames: usize,
    channels: usize,
    pixels: usize,
) -> Result<FrameBuffer, LayerError> {
    #[cfg(feature = "cuda")]
    if super::device::use_device(grad_output) {
        let grad_col = super::device::device_buffer(frames * pixels, &[channels])?;
        let (dy, dy_stride) = grad_output.f32_device_ptr()?;
        let (dx, dx_stride) = grad_col.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::lut::bb5_lut_col2im_backward(
                dy,
                dy_stride as u64,
                dx,
                dx_stride as u64,
                channels as u64,
                pixels as u64,
                frames as u64,
            )
        })?;
        return Ok(grad_col);
    }
    let grad_col = FrameBuffer::new(frames * pixels, vec![channels], DType::F32, true)?;
    grad_output.with_f32_host(|dy, dy_stride| {
        grad_col.with_f32_host_mut(true, |dx, dx_stride| {
            let dx = SharedMut(dx.as_mut_ptr());
            map_ranges(frames, 8, 1, |range| {
                for c in 0..channels {
                    for frame in range.clone() {
                        for pixel in 0..pixels {
                            let value = dy[(c * pixels + pixel) * dy_stride + frame];
                            // SAFETY: each worker writes its own frames.
                            unsafe { dx.write(c * dx_stride + frame * pixels + pixel, value) };
                        }
                    }
                }
            });
        })
    })??;
    Ok(grad_col)
}

impl Layer for Convolution2d {
    fn name(&self) -> &'static str {
        "Convolution2d"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape.len() != 3 {
            return Err(LayerError::InvalidParameter(
                "Convolution2d input shape must be [channels, height, width]".into(),
            ));
        }
        let (h, w) = (input_shape[1], input_shape[2]);
        if h < self.filter_h || w < self.filter_w {
            return Err(LayerError::InvalidParameter(format!(
                "input {h}x{w} is smaller than filter {}x{}",
                self.filter_h, self.filter_w
            )));
        }
        self.input_shape = input_shape.to_vec();
        self.output_h = (h - self.filter_h + 1).div_ceil(self.stride_y);
        self.output_w = (w - self.filter_w + 1).div_ceil(self.stride_x);
        let sub_output = self.layer.set_input_shape(&self.col_shape())?;
        self.output_channels = node_size(&sub_output);
        Ok(vec![self.output_channels, self.output_h, self.output_w])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_f32(input)?;
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let frames = input.frame_size();
        let col = self.im2col(input)?;
        let sub_output = self.layer.forward(&col, train)?;
        if sub_output.node_size() != self.output_channels {
            return Err(LayerError::ShapeMismatch {
                expected: vec![self.output_channels],
                actual: vec![sub_output.node_size()],
            });
        }
        let pixels = self.output_h * self.output_w;
        let output = col2im(
            &sub_output,
            frames,
            self.output_channels,
            pixels,
            vec![self.output_channels, self.output_h, self.output_w],
        )?;
        if train {
            self.saved_frames = Some(frames);
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LayerError::NoForwardState("Convolution2d"))?;
        require_f32(grad_output)?;
        let pixels = self.output_h * self.output_w;
        if grad_output.frame_size() != frames
            || grad_output.node_size() != self.output_channels * pixels
        {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, self.output_channels * pixels],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        let grad_sub = col2im_backward(grad_output, frames, self.output_channels, pixels)?;
        let grad_col = self.layer.backward(&grad_sub)?;
        self.im2col_backward(&grad_col, frames)
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(crate::layers::Parameter<'_>)) {
        self.layer.visit_parameters(visitor);
    }

    fn after_update(&mut self) {
        self.layer.after_update();
    }
}
