// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Layers for stochastic (real valued probability) LUT networks:
//! BinaryBrain4 `StochasticMaxPooling` and `Reduce`.

use super::ForwardStack;
use super::object::{ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_item_ranges};
use super::{Filter2dInfo, Filter2dKind, Layer, LayerError, f32_input, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

/// BinaryBrain4 `StochasticMaxPooling` (`StochasticMaxPooling2x2` for 2x2):
/// the OR of probabilities over non-overlapping windows,
/// `y = 1 - prod(1 - x)` (output size rounded up). The backward is
/// `dx_i = dy * prod_{j != i} (1 - x_j)`. The products follow BinaryBrain4's
/// CUDA kernel (double precision `1 - x`, row-major order).
pub struct StochasticMaxPooling {
    filter_h: usize,
    filter_w: usize,
    input_shape: Vec<usize>,
    /// The filter size fields of BinaryBrain4's `MaxPooling` base object
    /// (left uninitialized by BinaryBrain4), kept for byte-identical saves.
    base_filter: (i64, i64),
    saved_input: ForwardStack<FrameBuffer>,
}

impl StochasticMaxPooling {
    pub fn new(filter_h: usize, filter_w: usize) -> Result<Self, LayerError> {
        if filter_h == 0 || filter_w == 0 {
            return Err(LayerError::InvalidParameter(
                "StochasticMaxPooling filter size must be nonzero".into(),
            ));
        }
        Ok(Self {
            filter_h,
            filter_w,
            input_shape: Vec::new(),
            base_filter: (filter_h as i64, filter_w as i64),
            saved_input: ForwardStack::default(),
        })
    }

    fn is_2x2(&self) -> bool {
        self.filter_h == 2 && self.filter_w == 2
    }

    fn dims(&self) -> [usize; 7] {
        let (c, h, w) = (
            self.input_shape[0],
            self.input_shape[1],
            self.input_shape[2],
        );
        let (fh, fw) = (self.filter_h, self.filter_w);
        [c, h, w, fh, fw, h.div_ceil(fh), w.div_ceil(fw)]
    }

    /// Input nodes of the window of output `(c, oy, ox)` in row-major order.
    fn window(&self, out_node: usize) -> impl Iterator<Item = usize> {
        let [_, h, w, fh, fw, oh, ow] = self.dims();
        let c = out_node / (oh * ow);
        let (oy, ox) = ((out_node / ow) % oh, out_node % ow);
        (0..fh).flat_map(move |fy| {
            (0..fw).filter_map(move |fx| {
                let (iy, ix) = (oy * fh + fy, ox * fw + fx);
                (iy < h && ix < w).then_some((c * h + iy) * w + ix)
            })
        })
    }
}

impl Layer for StochasticMaxPooling {
    fn clear(&mut self) {
        self.saved_input.clear();
    }

    fn name(&self) -> &'static str {
        "StochasticMaxPooling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape.len() != 3 {
            return Err(LayerError::InvalidParameter(format!(
                "StochasticMaxPooling input shape must be [channels, height, width], got {input_shape:?}"
            )));
        }
        self.input_shape = input_shape.to_vec();
        let [c, _, _, _, _, oh, ow] = self.dims();
        Ok(vec![c, oh, ow])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = f32_input(input)?;
        let output_shape = self.set_input_shape(input.node_shape())?;
        let frames = input.frame_size();
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let [c, h, w, fh, fw, oh, ow] = self.dims();
        #[cfg(feature = "cuda")]
        if super::device::use_device(&input) {
            let output = super::device::device_buffer(frames, &output_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_stochastic_max_pooling_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    c as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    oh as u64,
                    ow as u64,
                    frames as u64,
                )
            })?;
            if train {
                self.saved_input.push(input);
            }
            return Ok(output);
        }
        let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_item_ranges(c * oh * ow, |range| {
                    for out_node in range {
                        for frame in 0..frames {
                            let mut out_sig = 1.0f32;
                            for node in self.window(out_node) {
                                let in_sig = x[node * x_stride + frame] as f64;
                                out_sig = (out_sig as f64 * (1.0 - in_sig)) as f32;
                            }
                            let value = (1.0 - out_sig as f64) as f32;
                            // SAFETY: each worker writes its own output nodes.
                            unsafe { y.write(out_node * y_stride + frame, value) };
                        }
                    }
                });
            })
        })??;
        if train {
            self.saved_input.push(input);
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let input = self.saved_input.pop("StochasticMaxPooling")?;
        // The size of this backward's forward.
        self.set_input_shape(input.node_shape())?;
        require_f32(grad_output)?;
        let frames = input.frame_size();
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let [c, h, w, fh, fw, oh, ow] = self.dims();
        if grad_output.frame_size() != frames || grad_output.node_size() != c * oh * ow {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, c * oh * ow],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) && input.is_device_available() {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_stochastic_max_pooling_backward(
                    x,
                    x_stride as u64,
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    c as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    oh as u64,
                    ow as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            grad_output.with_f32_host(|dy, dy_stride| {
                grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                    let dx = SharedMut(dx.as_mut_ptr());
                    for_item_ranges(c * oh * ow, |range| {
                        for out_node in range {
                            let window: Vec<usize> = self.window(out_node).collect();
                            for frame in 0..frames {
                                let out_grad = dy[out_node * dy_stride + frame];
                                for &node in &window {
                                    let mut g = out_grad;
                                    for &other in &window {
                                        if other != node {
                                            let x = x[other * x_stride + frame] as f64;
                                            g *= (1.0 - x) as f32;
                                        }
                                    }
                                    // SAFETY: the windows do not overlap.
                                    unsafe { dx.write(node * dx_stride + frame, g) };
                                }
                            }
                        }
                    });
                })
            })
        })???;
        Ok(grad_input)
    }

    /// A max pooling stage for the Verilog export (BinaryBrain4's class
    /// derives from `MaxPooling`).
    fn filter2d(&self) -> Option<Filter2dInfo> {
        if self.input_shape.len() != 3 {
            return None;
        }
        let [c, _, _, fh, fw, oh, ow] = self.dims();
        Some(Filter2dInfo {
            kind: Filter2dKind::MaxPooling,
            input_shape: self.input_shape.clone(),
            output_shape: vec![c, oh, ow],
            filter_h: fh,
            filter_w: fw,
        })
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        let shape = if self.input_shape.len() == 3 {
            self.dims()
        } else {
            [0; 7]
        };
        let [c, h, wd, _, _, oh, ow] = shape;
        if self.is_2x2() {
            w.header("StochasticMaxPooling2x2_fp32_fp32");
        } else {
            w.header("StochasticMaxPooling_fp32_fp32");
        }
        w.i64(1);
        // BinaryBrain4 `MaxPooling` base object (its shape fields stay 0).
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.i64(self.base_filter.0);
        w.i64(self.base_filter.1);
        for _ in 0..6 {
            w.index(0);
        }
        w.bool(false); // host_only
        if !self.is_2x2() {
            w.index(self.filter_h);
            w.index(self.filter_w);
        }
        for value in [wd, h, c, ow, oh, c] {
            w.index(value);
        }
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.expect_header(&[
            "StochasticMaxPooling2x2_fp32_fp32",
            "StochasticMaxPooling_fp32_fp32",
        ])?;
        r.version(&[1])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let base_filter = (r.i64()?, r.i64()?);
        for _ in 0..6 {
            r.index()?;
        }
        r.bool()?; // host_only
        let (fh, fw) = if name.starts_with("StochasticMaxPooling2x2") {
            (2, 2)
        } else {
            (r.index()?, r.index()?)
        };
        let (wd, h, c) = (r.index()?, r.index()?, r.index()?);
        for _ in 0..3 {
            r.index()?;
        }
        if fh == 0 || fw == 0 {
            return Err(LayerError::InvalidParameter(
                "StochasticMaxPooling object: filter size must be nonzero".into(),
            ));
        }
        self.filter_h = fh;
        self.filter_w = fw;
        self.base_filter = base_filter;
        self.input_shape = if c > 0 { vec![c, h, wd] } else { Vec::new() };
        Ok(())
    }
}

/// BinaryBrain4 `Reduce`: folds a multiplexed output,
/// `y[o] = sum_i x[o + i * outputs] / mux` with `mux = inputs / outputs`.
/// `integration_size > 0` divides the first dimension of the input shape
/// instead of a fixed output shape.
pub struct Reduce {
    output_shape: Vec<usize>,
    integration_size: usize,
    /// BinaryBrain4 `bin_dtype=BIT` (object name only: F32 and BIT inputs
    /// are both accepted, the output is F32).
    bit_dtype: bool,
    input_shape: Vec<usize>,
    saved_frames: ForwardStack<usize>,
}

impl Reduce {
    pub fn new(output_shape: Vec<usize>, integration_size: usize) -> Self {
        Self {
            output_shape,
            integration_size,
            bit_dtype: false,
            input_shape: Vec::new(),
            saved_frames: ForwardStack::default(),
        }
    }

    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    fn sizes(&self) -> (usize, usize) {
        let outputs = node_size(&self.output_shape);
        (outputs, node_size(&self.input_shape) / outputs.max(1))
    }
}

impl Layer for Reduce {
    fn clear(&mut self) {
        self.saved_frames.clear();
    }

    fn name(&self) -> &'static str {
        "Reduce"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape == self.input_shape.as_slice() {
            return Ok(self.output_shape.clone());
        }
        let mut output_shape = self.output_shape.clone();
        if self.integration_size > 0 {
            if input_shape.is_empty() || !input_shape[0].is_multiple_of(self.integration_size) {
                return Err(LayerError::InvalidParameter(format!(
                    "Reduce: input shape {input_shape:?} is not divisible by {}",
                    self.integration_size
                )));
            }
            output_shape = input_shape.to_vec();
            output_shape[0] /= self.integration_size;
        }
        let (inputs, outputs) = (node_size(input_shape), node_size(&output_shape));
        if outputs == 0 || inputs < outputs || !inputs.is_multiple_of(outputs) {
            return Err(LayerError::InvalidParameter(format!(
                "Reduce: input shape {input_shape:?} is not a multiple of output shape {output_shape:?}"
            )));
        }
        self.input_shape = input_shape.to_vec();
        self.output_shape = output_shape;
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = f32_input(input)?;
        let output_shape = self.set_input_shape(input.node_shape())?;
        let (outputs, mux) = self.sizes();
        let frames = input.frame_size();
        if train {
            self.saved_frames.push(frames);
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(&input) {
            let output = super::device::device_buffer(frames, &output_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_reduce_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    outputs as u64,
                    mux as u64,
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let output = FrameBuffer::new(frames, output_shape, DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..outputs {
                    for frame in 0..frames {
                        let mut sum = 0.0f32;
                        for i in 0..mux {
                            sum += x[(outputs * i + node) * x_stride + frame];
                        }
                        y[node * y_stride + frame] = sum / mux as f32;
                    }
                }
            })
        })??;
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self.saved_frames.pop("Reduce")?;
        require_f32(grad_output)?;
        let (outputs, mux) = self.sizes();
        if grad_output.frame_size() != frames || grad_output.node_size() != outputs {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, outputs],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_reduce_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    outputs as u64,
                    mux as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..outputs {
                    for frame in 0..frames {
                        let d = dy[node * dy_stride + frame] / mux as f32;
                        for i in 0..mux {
                            dx[(outputs * i + node) * dx_stride + frame] = d;
                        }
                    }
                }
            })
        })??;
        Ok(grad_input)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "Reduce_{}_fp32",
            super::object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        w.index(self.integration_size);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        self.bit_dtype = super::object::parse_binary_name(&r.header()?, "Reduce_")?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        self.input_shape = r.indices()?;
        self.output_shape = r.indices()?;
        self.integration_size = r.index()?;
        Ok(())
    }
}
