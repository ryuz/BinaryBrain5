// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible frame modulation (`RealToBinary`) and
//! integration (`BinaryToReal`).
//!
//! `RealToBinary` with modulation size `M` turns each input frame into `M`
//! binary frames: frame `f * M + i` is `1` when `(x - i / M) * M > 0.5`,
//! i.e. `x > (i + 0.5) / M` (computed in BinaryBrain4's operation order).
//! With depth modulation size `D` each input channel `c` becomes the `D`
//! channels `c * D + d`, the value first modulated as `(x - d / D) * D`.
//! `BinaryToReal` averages each group of `M`
//! consecutive frames back into one frame and spreads the gradient as `dy / M`.

use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges};
use super::{Layer, LayerError, binary_output, f32_input, node_size, require_binary, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct RealToBinary {
    frame_modulation_size: usize,
    depth_modulation_size: usize,
    input_range: (f32, f32),
    bit_dtype: bool,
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
            depth_modulation_size: 1,
            input_range: (0.0, 1.0),
            bit_dtype: false,
            input_shape: Vec::new(),
            saved_frames: None,
        })
    }

    pub fn frame_modulation_size(&self) -> usize {
        self.frame_modulation_size
    }

    /// Depth (channel) modulation (BinaryBrain4 `depth_modulation_size`).
    pub fn with_depth_modulation_size(mut self, size: usize) -> Result<Self, LayerError> {
        if size == 0 {
            return Err(LayerError::InvalidParameter(
                "depth_modulation_size must be nonzero".into(),
            ));
        }
        self.depth_modulation_size = size;
        Ok(self)
    }

    pub fn depth_modulation_size(&self) -> usize {
        self.depth_modulation_size
    }

    fn output_shape(&self) -> Vec<usize> {
        let mut shape = self.input_shape.clone();
        if let Some(depth) = shape.first_mut() {
            *depth *= self.depth_modulation_size;
        }
        shape
    }

    /// `(input depth, points per depth)`.
    fn depth_points(&self) -> (usize, usize) {
        let depth = self.input_shape.first().copied().unwrap_or(0);
        (
            depth,
            node_size(&self.input_shape).checked_div(depth).unwrap_or(0),
        )
    }

    /// BinaryBrain4 data type of the binary output (`BIT` when `true`), used
    /// for the object name in serialization.
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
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

    /// BinaryBrain4's modulation: `x = (v - lo) / (hi - lo)`, then
    /// `x = (x - d / D) * D` for depth `d` and
    /// `clamp((x - f / M) * M) > 0.5` for frame `f`.
    #[inline]
    fn modulate(
        &self,
        value: f32,
        step: f32,
        recip: f32,
        scale: f32,
        frame: usize,
        depth: usize,
    ) -> f32 {
        let dm = self.depth_modulation_size;
        let x = (value - self.input_range.0) * scale;
        let x = (x - depth as f32 * (1.0 / dm as f32)) * dm as f32;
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
        Ok(self.output_shape())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = &f32_input(input)?;
        self.set_input_shape(input.node_shape())?;
        let output_shape = self.output_shape();
        let dm = self.depth_modulation_size;
        let (_, points) = self.depth_points();
        let m = self.frame_modulation_size;
        let frames = input.frame_size();
        let nodes = input.node_size();
        let step = 1.0 / m as f32;
        let recip = m as f32;
        let scale = 1.0 / (self.input_range.1 - self.input_range.0);
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output =
                super::device::binary_device_buffer(frames * m, &output_shape, self.bit_dtype)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_real_to_binary_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    y_bit as i32,
                    (nodes * dm) as u64,
                    frames as u64,
                    m as u64,
                    self.input_range.0,
                    scale,
                    dm as u64,
                    points as u64,
                )
            })?;
            if train {
                self.saved_frames = Some(frames);
            }
            return Ok(output);
        }
        let output = FrameBuffer::new(frames * m, output_shape, DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for node in 0..nodes {
                        let (depth, point) = (node / points, node % points);
                        for frame in range.clone() {
                            let value = x[node * x_stride + frame];
                            for d in 0..dm {
                                let out_node = (depth * dm + d) * points + point;
                                for i in 0..m {
                                    let bit = self.modulate(value, step, recip, scale, i, d);
                                    // SAFETY: output frames f*m..f*m+m belong to input frame f.
                                    unsafe { y.write(out_node * y_stride + frame * m + i, bit) };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        if train {
            self.saved_frames = Some(frames);
        }
        binary_output(output, self.bit_dtype)
    }

    /// Sums the gradients of the `M` modulated frames (straight-through).
    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LayerError::NoForwardState("RealToBinary"))?;
        require_f32(grad_output)?;
        let m = self.frame_modulation_size;
        let dm = self.depth_modulation_size;
        let (_, points) = self.depth_points();
        check_grad(grad_output, frames * m, &self.output_shape())?;
        let nodes = node_size(&self.input_shape);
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
                    dm as u64,
                    points as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..nodes {
                    let (depth, point) = (node / points, node % points);
                    for frame in 0..frames {
                        let mut sum = 0.0f32;
                        for d in 0..dm {
                            let out_node = (depth * dm + d) * points + point;
                            let base = out_node * dy_stride + frame * m;
                            sum += dy[base..base + m].iter().sum::<f32>();
                        }
                        dx[node * dx_stride + frame] = sum;
                    }
                }
            })
        })??;
        Ok(grad_input)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "RealToBinary_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(true); // binary_mode
        let (depth, points) = self.depth_points();
        w.indices(&self.input_shape); // x_node_shape
        w.indices(&self.output_shape()); // y_node_shape
        w.index(points); // point_size
        w.index(depth); // x_depth_size
        w.index(depth * self.depth_modulation_size); // y_depth_size
        w.index(self.frame_modulation_size);
        w.index(self.depth_modulation_size);
        w.bool(false); // framewise
        w.f32(self.input_range.0);
        w.f32(self.input_range.1);
        w.bool(false); // value_generator
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let bit = object::parse_binary_name(&r.header()?, "RealToBinary_")?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // binary_mode
        let input_shape = r.indices()?;
        r.indices()?;
        r.index()?;
        r.index()?;
        r.index()?;
        let frame_modulation_size = r.index()?;
        let depth_modulation_size = r.index()?;
        let framewise = r.bool()?;
        let lo = r.f32()?;
        let hi = r.f32()?;
        let has_value_generator = r.bool()?;
        if framewise || has_value_generator {
            return Err(LayerError::InvalidParameter(
                "RealToBinary object: framewise and value generators are not supported".into(),
            ));
        }
        if frame_modulation_size == 0 || depth_modulation_size == 0 || hi <= lo {
            return Err(LayerError::InvalidParameter(
                "RealToBinary object: invalid parameters".into(),
            ));
        }
        self.bit_dtype = bit;
        self.frame_modulation_size = frame_modulation_size;
        self.depth_modulation_size = depth_modulation_size;
        self.input_range = (lo, hi);
        self.input_shape = input_shape;
        Ok(())
    }
}

pub struct BinaryToReal {
    frame_integration_size: usize,
    bit_dtype: bool,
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
            bit_dtype: false,
            input_shape: Vec::new(),
            saved_frames: None,
        })
    }

    /// BinaryBrain4 data type of the binary input (`BIT` when `true`), used
    /// for the object name in serialization.
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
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
        require_binary(input)?;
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
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_binary_to_real_forward(
                    x,
                    x_stride as u64,
                    x_bit as i32,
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
        let input = &f32_input(input)?;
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

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "BinaryToReal_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.bool(true); // binary_mode
        w.index(self.frame_integration_size);
        w.index(1); // depth_integration_size
        w.indices(&self.input_shape);
        w.indices(&self.input_shape);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let bit = object::parse_binary_name(&r.header()?, "BinaryToReal_")?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        r.bool()?; // binary_mode
        let frame_integration_size = r.index()?;
        let depth_integration_size = r.index()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        if depth_integration_size > 1 || node_size(&input_shape) != node_size(&output_shape) {
            return Err(LayerError::InvalidParameter(
                "BinaryToReal object: depth integration is not supported".into(),
            ));
        }
        if frame_integration_size == 0 {
            return Err(LayerError::InvalidParameter(
                "BinaryToReal object: frame_integration_size must be nonzero".into(),
            ));
        }
        self.bit_dtype = bit;
        self.frame_integration_size = frame_integration_size;
        self.input_shape = input_shape;
        Ok(())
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
