// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Binarize and HardTanh activations (BinaryBrain4 `Binarize`, `HardTanh`).
//!
//! Both use BinaryBrain4's hard-tanh backward: the gradient passes where
//! `hardtanh_min < x < hardtanh_max` and is zero elsewhere.

use super::object::{ObjectReader, ObjectWriter};
use super::{Layer, LayerError, binary_output, f32_input, require_f32};
use crate::tensor::{DType, FrameBuffer};

/// Element-wise map of an F32 frame buffer on the host.
fn map_host(
    input: &FrameBuffer,
    shape: &[usize],
    f: impl Fn(f32) -> f32,
) -> Result<FrameBuffer, LayerError> {
    let frames = input.frame_size();
    let nodes = input.node_size();
    let output = FrameBuffer::new(frames, shape.to_vec(), DType::F32, true)?;
    input.with_f32_host(|x, x_stride| {
        output.with_f32_host_mut(true, |y, y_stride| {
            for node in 0..nodes {
                for frame in 0..frames {
                    y[node * y_stride + frame] = f(x[node * x_stride + frame]);
                }
            }
        })
    })??;
    Ok(output)
}

/// Hard-tanh backward shared by [`Binarize`] and [`HardTanh`].
fn hardtanh_backward(
    input: &FrameBuffer,
    grad_output: &FrameBuffer,
    min_value: f32,
    max_value: f32,
) -> Result<FrameBuffer, LayerError> {
    require_f32(grad_output)?;
    if grad_output.frame_size() != input.frame_size()
        || grad_output.node_size() != input.node_size()
    {
        return Err(LayerError::ShapeMismatch {
            expected: vec![input.frame_size(), input.node_size()],
            actual: vec![grad_output.frame_size(), grad_output.node_size()],
        });
    }
    let frames = input.frame_size();
    let nodes = input.node_size();
    let shape = input.node_shape().to_vec();
    #[cfg(feature = "cuda")]
    if super::device::use_device(input) {
        let output = super::device::device_buffer(frames, &shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (dy, dy_stride) = grad_output.f32_device_ptr()?;
        let (dx, dx_stride) = output.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::layers::bb5_hardtanh_backward(
                x,
                x_stride as u64,
                dy,
                dy_stride as u64,
                dx,
                dx_stride as u64,
                nodes as u64,
                frames as u64,
                min_value,
                max_value,
            )
        })?;
        return Ok(output);
    }
    let output = FrameBuffer::new(frames, shape, DType::F32, true)?;
    input.with_f32_host(|x, x_stride| {
        grad_output.with_f32_host(|dy, dy_stride| {
            output.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let v = x[node * x_stride + frame];
                        let g = dy[node * dy_stride + frame];
                        dx[node * dx_stride + frame] = if v <= min_value || v >= max_value {
                            0.0
                        } else {
                            g
                        };
                    }
                }
            })
        })
    })???;
    Ok(output)
}

/// Binarize activation: `y = x > binary_th ? binary_high : binary_low`,
/// with a hard-tanh backward.
///
/// The defaults are BinaryBrain4's Python defaults (`binary_th = 0`,
/// levels `-1` / `+1`, `hardtanh_min = -1`, `hardtanh_max = +1`).
/// [`Self::with_bit_output`] gives `0` / `1` levels, the representation the
/// LUT layers use (BinaryBrain4's `bin_dtype=BIT`).
pub struct Binarize {
    binary_th: f32,
    binary_low: f32,
    binary_high: f32,
    hardtanh_min: f32,
    hardtanh_max: f32,
    /// BIT output frame buffers (`bin_dtype=BIT`, levels 0 / 1).
    bit_dtype: bool,
    input_shape: Vec<usize>,
    saved_input: Option<FrameBuffer>,
}

impl Default for Binarize {
    fn default() -> Self {
        Self::new()
    }
}

impl Binarize {
    pub fn new() -> Self {
        Self {
            binary_th: 0.0,
            binary_low: -1.0,
            binary_high: 1.0,
            hardtanh_min: -1.0,
            hardtanh_max: 1.0,
            bit_dtype: false,
            input_shape: Vec::new(),
            saved_input: None,
        }
    }

    pub fn with_threshold(mut self, binary_th: f32) -> Self {
        self.binary_th = binary_th;
        self
    }

    pub fn with_levels(mut self, binary_low: f32, binary_high: f32) -> Self {
        self.binary_low = binary_low;
        self.binary_high = binary_high;
        self
    }

    /// `0` / `1` output levels in BIT frame buffers (BinaryBrain4's
    /// `bin_dtype=BIT`).
    pub fn with_bit_output(mut self) -> Self {
        self.bit_dtype = true;
        self.with_levels(0.0, 1.0)
    }

    pub fn with_hardtanh_range(
        mut self,
        hardtanh_min: f32,
        hardtanh_max: f32,
    ) -> Result<Self, LayerError> {
        if hardtanh_min >= hardtanh_max {
            return Err(LayerError::InvalidParameter(
                "hardtanh_min must be less than hardtanh_max".into(),
            ));
        }
        self.hardtanh_min = hardtanh_min;
        self.hardtanh_max = hardtanh_max;
        Ok(self)
    }

    pub fn levels(&self) -> (f32, f32) {
        (self.binary_low, self.binary_high)
    }
}

impl Layer for Binarize {
    fn clear(&mut self) {
        self.saved_input = None;
    }

    fn name(&self) -> &'static str {
        "Binarize"
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.input_shape = input_shape.to_vec();
        Ok(input_shape.to_vec())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = &f32_input(input)?;
        self.set_input_shape(input.node_shape())?;
        let (th, lo, hi) = (self.binary_th, self.binary_low, self.binary_high);
        if train {
            self.saved_input = Some(input.clone());
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let frames = input.frame_size();
            let output =
                super::device::binary_device_buffer(frames, &self.input_shape, self.bit_dtype)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::layers::bb5_binarize_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    y_bit as i32,
                    input.node_size() as u64,
                    frames as u64,
                    th,
                    lo,
                    hi,
                )
            })?;
            return Ok(output);
        }
        let output = map_host(input, &self.input_shape, |v| if v > th { hi } else { lo })?;
        binary_output(output, self.bit_dtype)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let input = self
            .saved_input
            .take()
            .ok_or(LayerError::NoForwardState("Binarize"))?;
        hardtanh_backward(&input, grad_output, self.hardtanh_min, self.hardtanh_max)
    }

    /// BinaryBrain4 format (`Binarize` version 2 keeps `binary_low` /
    /// `binary_high`; in version 1 data the `bit` type name stands for the
    /// `0` / `1` levels).
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(if self.bit_dtype {
            "Binarize_bit_fp32"
        } else {
            "Binarize_fp32_fp32"
        });
        w.binarize_base(
            &self.input_shape,
            self.binary_th,
            self.hardtanh_min,
            self.hardtanh_max,
            if self.bit_dtype {
                super::BIT_LEVELS
            } else {
                (self.binary_low as f64, self.binary_high as f64)
            },
        );
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.expect_header(&["Binarize_bit_fp32", "Binarize_fp32_fp32"])?;
        let base = r.binarize_base()?;
        let (shape, th, min, max) = (base.shape, base.th, base.min, base.max);
        if min >= max {
            return Err(LayerError::InvalidParameter(
                "Binarize object: hardtanh_min must be less than hardtanh_max".into(),
            ));
        }
        if name == "Binarize_bit_fp32" {
            self.binary_low = 0.0;
            self.binary_high = 1.0;
            self.bit_dtype = true;
        }
        // BIT outputs are 0 / 1 whatever levels BinaryBrain4 saved
        if let (Some((low, high)), false) = (base.levels, self.bit_dtype) {
            self.binary_low = low as f32;
            self.binary_high = high as f32;
        }
        self.input_shape = shape;
        self.binary_th = th;
        self.hardtanh_min = min;
        self.hardtanh_max = max;
        Ok(())
    }
}

/// Hard-tanh activation: `y = clamp(x, hardtanh_min, hardtanh_max)`
/// (defaults `-1` / `+1`, as BinaryBrain4).
pub struct HardTanh {
    hardtanh_min: f32,
    hardtanh_max: f32,
    input_shape: Vec<usize>,
    saved_input: Option<FrameBuffer>,
}

impl Default for HardTanh {
    fn default() -> Self {
        Self::new()
    }
}

impl HardTanh {
    pub fn new() -> Self {
        Self {
            hardtanh_min: -1.0,
            hardtanh_max: 1.0,
            input_shape: Vec::new(),
            saved_input: None,
        }
    }

    pub fn with_range(mut self, hardtanh_min: f32, hardtanh_max: f32) -> Result<Self, LayerError> {
        if hardtanh_min >= hardtanh_max {
            return Err(LayerError::InvalidParameter(
                "hardtanh_min must be less than hardtanh_max".into(),
            ));
        }
        self.hardtanh_min = hardtanh_min;
        self.hardtanh_max = hardtanh_max;
        Ok(self)
    }
}

impl Layer for HardTanh {
    fn clear(&mut self) {
        self.saved_input = None;
    }

    fn name(&self) -> &'static str {
        "HardTanh"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.input_shape = input_shape.to_vec();
        Ok(input_shape.to_vec())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = &f32_input(input)?;
        self.set_input_shape(input.node_shape())?;
        let (min_value, max_value) = (self.hardtanh_min, self.hardtanh_max);
        if train {
            self.saved_input = Some(input.clone());
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let frames = input.frame_size();
            let output = super::device::device_buffer(frames, &self.input_shape)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride) = output.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::layers::bb5_hardtanh_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    input.node_size() as u64,
                    frames as u64,
                    min_value,
                    max_value,
                )
            })?;
            return Ok(output);
        }
        map_host(input, &self.input_shape, |v| {
            let mut v = v;
            if v <= min_value {
                v = min_value;
            }
            if v >= max_value {
                v = max_value;
            }
            v
        })
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let input = self
            .saved_input
            .take()
            .ok_or(LayerError::NoForwardState("HardTanh"))?;
        hardtanh_backward(&input, grad_output, self.hardtanh_min, self.hardtanh_max)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("HardTanh_fp32_fp32");
        w.i64(1);
        w.binarize_base(
            &self.input_shape,
            0.0,
            self.hardtanh_min,
            self.hardtanh_max,
            super::FP32_LEVELS,
        );
        w.bool(false); // binary_mode
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["HardTanh_fp32_fp32"])?;
        r.version(&[1])?;
        let base = r.binarize_base()?;
        let (shape, min, max) = (base.shape, base.min, base.max);
        if r.bool()? {
            return Err(LayerError::InvalidParameter(
                "HardTanh object: binary_mode is not supported".into(),
            ));
        }
        if min >= max {
            return Err(LayerError::InvalidParameter(
                "HardTanh object: hardtanh_min must be less than hardtanh_max".into(),
            ));
        }
        self.input_shape = shape;
        self.hardtanh_min = min;
        self.hardtanh_max = max;
        Ok(())
    }
}
