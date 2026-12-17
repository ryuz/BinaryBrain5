// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `MaxPooling`.
//!
//! Input node shape is `[channels, height, width]`; windows do not overlap
//! and the output size is rounded up (`ceil(h / fh)`), as BinaryBrain4.
//!
//! The forward pass is the window maximum (a logical OR for `0` / `1`
//! values). Backward follows BinaryBrain4's two implementations:
//!
//! - FP32 (default): the gradient goes to the first maximum of the window
//!   (raster order).
//! - binary (`fw_dtype = BIT` in BinaryBrain4, [`MaxPooling::with_binary`]):
//!   the gradient goes to the first input that is `1`.
//!
//! In both, the gradient is dropped when every input of the window is `0`
//! (the fixed BinaryBrain4; it gave the gradient to the first input in FP32).

use super::ForwardStack;
use super::differentiable_lut::zeroed;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges};
use super::{
    Filter2dInfo, Filter2dKind, Layer, LayerError, binary_output, f32_input, require_binary,
    require_f32,
};
use crate::tensor::{DType, FrameBuffer};

pub struct MaxPooling {
    filter_h: usize,
    filter_w: usize,
    binary: bool,
    input_shape: Vec<usize>,
    saved_input: ForwardStack<FrameBuffer>,
}

impl MaxPooling {
    pub fn new(filter_h: usize, filter_w: usize) -> Result<Self, LayerError> {
        if filter_h == 0 || filter_w == 0 {
            return Err(LayerError::InvalidParameter(
                "filter size must be nonzero".into(),
            ));
        }
        Ok(Self {
            filter_h,
            filter_w,
            binary: false,
            input_shape: Vec::new(),
            saved_input: ForwardStack::default(),
        })
    }

    /// Binary (BinaryBrain4 `BIT`) backward semantics.
    pub fn with_binary(mut self, binary: bool) -> Self {
        self.binary = binary;
        self
    }

    pub fn is_binary(&self) -> bool {
        self.binary
    }

    pub fn filter_size(&self) -> (usize, usize) {
        (self.filter_h, self.filter_w)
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
    fn clear(&mut self) {
        self.saved_input.clear();
    }

    fn name(&self) -> &'static str {
        "MaxPooling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape.len() != 3 {
            return Err(LayerError::InvalidParameter(
                "MaxPooling input shape must be [channels, height, width]".into(),
            ));
        }
        self.input_shape = input_shape.to_vec();
        let (c, _, _, oh, ow) = self.dims();
        Ok(vec![c, oh, ow])
    }

    /// BIT input gives BIT output (the window OR); F32 gives F32.
    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_binary(input)?;
        let output_shape = self.set_input_shape(input.node_shape())?;
        let (channels, h, w, oh, ow) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        let frames = input.frame_size();
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output =
                super::device::binary_device_buffer(frames, &output_shape, input.is_bit())?;
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_max_pooling_forward(
                    x,
                    x_stride as u64,
                    x_bit as i32,
                    y,
                    y_stride as u64,
                    y_bit as i32,
                    channels as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    frames as u64,
                )
            })?;
            if train {
                self.saved_input.push(input.clone());
            }
            return Ok(output);
        }
        let bit_output = input.is_bit();
        let input_f32 = f32_input(input)?;
        let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
        input_f32.with_f32_host(|x, x_stride| {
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
            self.saved_input.push(input.clone());
        }
        binary_output(output, bit_output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let input = self.saved_input.pop("MaxPooling")?;
        // The size of this backward's forward (BinaryBrain4 `SetInputShape`).
        self.set_input_shape(input.node_shape())?;
        require_f32(grad_output)?;
        let (channels, h, w, oh, ow) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        let binary = self.binary;
        let frames = input.frame_size();
        if grad_output.frame_size() != frames || grad_output.node_size() != channels * oh * ow {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, channels * oh * ow],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(&input) && super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_max_pooling_backward(
                    x,
                    x_stride as u64,
                    x_bit as i32,
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    channels as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    i32::from(self.binary),
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = zeroed(frames, &self.input_shape)?;
        let input = f32_input(&input)?;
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
                                        let mut arg = usize::MAX;
                                        let mut best = f32::MIN;
                                        let mut all_zero = true;
                                        for iy in oy * fh..((oy + 1) * fh).min(h) {
                                            for ix in ox * fw..((ox + 1) * fw).min(w) {
                                                let node = (c * h + iy) * w + ix;
                                                let v = x[node * x_stride + frame];
                                                if v != 0.0 {
                                                    all_zero = false;
                                                }
                                                let take = if binary {
                                                    arg == usize::MAX && v > 0.5
                                                } else {
                                                    v > best
                                                };
                                                if take {
                                                    best = v;
                                                    arg = node;
                                                }
                                            }
                                        }
                                        if arg != usize::MAX && !all_zero {
                                            // SAFETY: each worker writes its own frames.
                                            unsafe { dx.write(arg * dx_stride + frame, g) };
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

    fn filter2d(&self) -> Option<Filter2dInfo> {
        if self.input_shape.len() != 3 {
            return None;
        }
        let (c, _, _, oh, ow) = self.dims();
        Some(Filter2dInfo {
            kind: Filter2dKind::MaxPooling,
            input_shape: self.input_shape.clone(),
            output_shape: vec![c, oh, ow],
            filter_h: self.filter_h,
            filter_w: self.filter_w,
        })
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "MaxPooling_{}_fp32",
            object::binary_type_name(self.binary)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.index(self.filter_h);
        w.index(self.filter_w);
        let (c, h, wd, oh, ow) = if self.input_shape.len() == 3 {
            self.dims()
        } else {
            (0, 0, 0, 0, 0)
        };
        for value in [c, h, wd, c, oh, ow] {
            w.index(value);
        }
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let binary = object::parse_binary_name(&r.header()?, "MaxPooling_")?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let (fh, fw) = (r.index()?, r.index()?);
        let (c, h, w) = (r.index()?, r.index()?, r.index()?);
        for _ in 0..3 {
            r.index()?;
        }
        if fh == 0 || fw == 0 {
            return Err(LayerError::InvalidParameter(
                "MaxPooling object: filter size must be nonzero".into(),
            ));
        }
        self.filter_h = fh;
        self.filter_w = fw;
        self.binary = binary;
        self.input_shape = if c > 0 { vec![c, h, w] } else { Vec::new() };
        Ok(())
    }
}
