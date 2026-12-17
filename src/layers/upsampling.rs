// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `UpSampling`.
//!
//! Every input pixel of `[channels, height, width]` fills an `fh x fw` block
//! of the output (`fill = true`, nearest neighbor), or only the block center
//! `(fh / 2, fw / 2)` with the rest 0 (`fill = false`). The backward sums the
//! gradients of the pixels each input wrote. BIT input gives BIT output.

use super::ForwardStack;
use super::differentiable_lut::zeroed;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_item_ranges};
use super::{Layer, LayerError, binary_output, f32_input, require_binary, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct UpSampling {
    filter_h: usize,
    filter_w: usize,
    fill: bool,
    /// BinaryBrain4 forward type `BIT` (object name only; the output type
    /// follows the input).
    bit_dtype: bool,
    input_shape: Vec<usize>,
    /// Frame count and input node shape of each training forward.
    saved_frames: ForwardStack<(usize, Vec<usize>)>,
}

impl UpSampling {
    pub fn new(filter_h: usize, filter_w: usize) -> Result<Self, LayerError> {
        if filter_h == 0 || filter_w == 0 {
            return Err(LayerError::InvalidParameter(
                "UpSampling filter size must be nonzero".into(),
            ));
        }
        Ok(Self {
            filter_h,
            filter_w,
            fill: true,
            bit_dtype: false,
            input_shape: Vec::new(),
            saved_frames: ForwardStack::default(),
        })
    }

    /// `false`: only the block center takes the input value.
    pub fn with_fill(mut self, fill: bool) -> Self {
        self.fill = fill;
        self
    }

    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    fn dims(&self) -> (usize, usize, usize) {
        (
            self.input_shape[0],
            self.input_shape[1],
            self.input_shape[2],
        )
    }

    /// Whether output offset `(fy, fx)` in a block takes the input value.
    #[inline]
    fn takes(&self, fy: usize, fx: usize) -> bool {
        self.fill || (fy == self.filter_h / 2 && fx == self.filter_w / 2)
    }
}

impl Layer for UpSampling {
    fn clear(&mut self) {
        self.saved_frames.clear();
    }

    fn name(&self) -> &'static str {
        "UpSampling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape.len() != 3 {
            return Err(LayerError::InvalidParameter(format!(
                "UpSampling input shape must be [channels, height, width], got {input_shape:?}"
            )));
        }
        self.input_shape = input_shape.to_vec();
        let (c, h, w) = self.dims();
        Ok(vec![c, h * self.filter_h, w * self.filter_w])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_binary(input)?;
        let output_shape = self.set_input_shape(input.node_shape())?;
        let (c, h, w) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        let frames = input.frame_size();
        if train {
            self.saved_frames.push((frames, self.input_shape.clone()));
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output =
                super::device::binary_device_buffer(frames, &output_shape, input.is_bit())?;
            let (x, x_stride, bit) = input.binary_device_ptr()?;
            let (y, y_stride, _) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_upsampling_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    bit as i32,
                    c as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    i32::from(self.fill),
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let bit_output = input.is_bit();
        let input = f32_input(input)?;
        let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
        let (oh, ow) = (h * fh, w * fw);
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_item_ranges(c * oh * ow, |range| {
                    for out_node in range {
                        let ch = out_node / (oh * ow);
                        let (oy, ox) = ((out_node / ow) % oh, out_node % ow);
                        let row = &x[((ch * h + oy / fh) * w + ox / fw) * x_stride..];
                        let takes = self.takes(oy % fh, ox % fw);
                        for (frame, &value) in row[..frames].iter().enumerate() {
                            let value = if takes { value } else { 0.0 };
                            // SAFETY: each worker writes its own output nodes.
                            unsafe { y.write(out_node * y_stride + frame, value) };
                        }
                    }
                });
            })
        })??;
        binary_output(output, bit_output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let (frames, input_shape) = self.saved_frames.pop("UpSampling")?;
        self.input_shape = input_shape;
        require_f32(grad_output)?;
        let (c, h, w) = self.dims();
        let (fh, fw) = (self.filter_h, self.filter_w);
        if grad_output.frame_size() != frames || grad_output.node_size() != c * h * fh * w * fw {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, c * h * fh * w * fw],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_upsampling_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    c as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    i32::from(self.fill),
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = zeroed(frames, &self.input_shape)?;
        let ow = w * fw;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                let dx = SharedMut(dx.as_mut_ptr());
                for_item_ranges(c * h * w, |range| {
                    for node in range {
                        let ch = node / (h * w);
                        let (iy, ix) = ((node / w) % h, node % w);
                        for fy in 0..fh {
                            for fx in 0..fw {
                                if !self.takes(fy, fx) {
                                    continue;
                                }
                                let out_node = (ch * h * fh + iy * fh + fy) * ow + ix * fw + fx;
                                let row = &dy[out_node * dy_stride..];
                                for (frame, &g) in row[..frames].iter().enumerate() {
                                    // SAFETY: each worker writes its own input nodes.
                                    unsafe { dx.add(node * dx_stride + frame, g) };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        Ok(grad_input)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "UpSampling_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.indices(&self.input_shape);
        w.index(self.filter_h);
        w.index(self.filter_w);
        w.bool(self.fill);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, "UpSampling_")?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let input_shape = r.indices()?;
        let (h, w) = (r.index()?, r.index()?);
        let fill = r.bool()?;
        if h == 0 || w == 0 {
            return Err(LayerError::InvalidParameter(
                "UpSampling object: filter size must be nonzero".into(),
            ));
        }
        self.filter_h = h;
        self.filter_w = w;
        self.fill = fill;
        self.bit_dtype = bit;
        self.input_shape = input_shape;
        Ok(())
    }
}
