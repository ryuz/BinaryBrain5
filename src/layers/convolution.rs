// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `Convolution2d` container.
//!
//! The input node shape is `[channels, height, width]`. Each output pixel of
//! each input frame becomes one frame of the sub network (im2col): frame
//! `f * (oh * ow) + oy * ow + ox` with node shape `[channels, fh, fw]`
//! (node `(c * fh + fy) * fw + fx`). The sub network output nodes become the
//! output channels (col2im): output node shape `[out_channels, oh, ow]`.
//! Padding is `"valid"` (default) or `"same"` with BinaryBrain4's border
//! modes (`reflect_101` by default).

use super::differentiable_lut::zeroed;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges, map_ranges};
use super::{
    Filter2dInfo, Filter2dKind, Layer, LayerError, binary_output, f32_input, node_size,
    require_binary, require_f32,
};
use crate::tensor::{DType, FrameBuffer};

/// BinaryBrain4 border mode of `"same"` padding (`BB_BORDER_*` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BorderMode {
    Constant = 0,
    Reflect = 1,
    Reflect101 = 2,
    Replicate = 3,
    Wrap = 4,
}

impl BorderMode {
    /// BinaryBrain4 names; unknown names are `constant`, as BinaryBrain4.
    pub fn from_name(name: &str) -> Self {
        match name {
            "reflect" => Self::Reflect,
            "reflect_101" => Self::Reflect101,
            "replicate" => Self::Replicate,
            "wrap" => Self::Wrap,
            _ => Self::Constant,
        }
    }

    fn from_i32(value: i32) -> Self {
        match value {
            1 => Self::Reflect,
            2 => Self::Reflect101,
            3 => Self::Replicate,
            4 => Self::Wrap,
            _ => Self::Constant,
        }
    }

    #[cfg(test)]
    pub(crate) fn map_for_test(
        self,
        x: isize,
        y: isize,
        w: isize,
        h: isize,
    ) -> Option<(isize, isize)> {
        self.map(x, y, w, h)
    }

    /// Maps an outside position into the image; `None` for the constant border.
    fn map(self, mut x: isize, mut y: isize, w: isize, h: isize) -> Option<(isize, isize)> {
        match self {
            Self::Constant => return None,
            Self::Reflect => {
                if x < 0 {
                    x = -x - 1;
                }
                if y < 0 {
                    y = -y - 1;
                }
                if x >= w {
                    x = (w - 1) - (x - w);
                }
                if y >= h {
                    y = (h - 1) - (y - h);
                }
            }
            Self::Reflect101 => {
                if x < 0 {
                    x = -x;
                }
                if y < 0 {
                    y = -y;
                }
                if x >= w {
                    x = (w - 2) - (x - w);
                }
                if y >= h {
                    y = (h - 2) - (y - h);
                }
            }
            Self::Replicate => {
                x = x.clamp(0, w - 1);
                y = y.clamp(0, h - 1);
            }
            Self::Wrap => {
                if x < 0 {
                    x += w;
                }
                if y < 0 {
                    y += h;
                }
                if x >= w {
                    x -= w;
                }
                if y >= h {
                    y -= h;
                }
            }
        }
        Some((x, y))
    }
}

/// Window geometry of the im2col (shared with the worker threads).
#[derive(Clone, Copy)]
struct Window {
    h: isize,
    w: isize,
    ow: usize,
    sy: usize,
    sx: usize,
    off_y: isize,
    off_x: isize,
    border_mode: BorderMode,
}

impl Window {
    /// Input node read by column `(c, fy, fx)` at output pixel `pixel`;
    /// `None` for the constant border.
    #[inline]
    fn source(&self, c: usize, fy: usize, fx: usize, pixel: usize) -> Option<usize> {
        let iy = ((pixel / self.ow) * self.sy) as isize - self.off_y + fy as isize;
        let ix = ((pixel % self.ow) * self.sx) as isize - self.off_x + fx as isize;
        let (ix, iy) = if iy < 0 || iy >= self.h || ix < 0 || ix >= self.w {
            self.border_mode.map(ix, iy, self.w, self.h)?
        } else {
            (ix, iy)
        };
        Some((c * self.h as usize + iy as usize) * self.w as usize + ix as usize)
    }
}

pub struct Convolution2d {
    layer: Box<dyn Layer>,
    filter_h: usize,
    filter_w: usize,
    stride_y: usize,
    stride_x: usize,
    bit_dtype: bool,
    padding_same: bool,
    border_mode: BorderMode,
    border_value: f32,
    /// BinaryBrain4 `ConvolutionIm2Col` frame sizes of the last forward
    /// (saved in the object; 1 before any forward).
    im2col_frames: (usize, usize),
    input_shape: Vec<usize>,
    output_channels: usize,
    /// Output shape of the filter layer (BinaryBrain4 saves it as the
    /// col2im input shape, e.g. `[36, 1, 1]`).
    sub_output_shape: Vec<usize>,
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
            bit_dtype: false,
            padding_same: false,
            border_mode: BorderMode::Reflect101,
            border_value: 0.0,
            im2col_frames: (1, 1),
            input_shape: Vec::new(),
            output_channels: 0,
            sub_output_shape: Vec::new(),
            output_h: 0,
            output_w: 0,
            saved_frames: None,
        })
    }

    /// BinaryBrain4 data type of the signal (`BIT` when `true`), used for
    /// the object name in serialization.
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    /// BinaryBrain4 `padding`: `"valid"` or `"same"` (output size
    /// `ceil(input / stride)`, window offset `(filter - 1) / 2`); outside
    /// pixels follow `border_mode` (`border_value` for the constant border).
    pub fn with_padding(
        mut self,
        padding: &str,
        border_mode: BorderMode,
        border_value: f32,
    ) -> Result<Self, LayerError> {
        self.padding_same = match padding {
            "valid" => false,
            "same" => true,
            other => {
                return Err(LayerError::InvalidParameter(format!(
                    "padding must be \"valid\" or \"same\", got {other:?}"
                )));
            }
        };
        self.border_mode = border_mode;
        self.border_value = border_value;
        Ok(self)
    }

    /// Window offset `(y, x)` of the padding.
    fn offsets(&self) -> (isize, isize) {
        if self.padding_same {
            (
                (self.filter_h as isize - 1) / 2,
                (self.filter_w as isize - 1) / 2,
            )
        } else {
            (0, 0)
        }
    }

    fn window(&self) -> Window {
        let (off_y, off_x) = self.offsets();
        Window {
            h: self.input_shape[1] as isize,
            w: self.input_shape[2] as isize,
            ow: self.output_w,
            sy: self.stride_y,
            sx: self.stride_x,
            off_y,
            off_x,
            border_mode: self.border_mode,
        }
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
        let c_size = self.input_shape[0];
        let (fh, fw) = (self.filter_h, self.filter_w);
        let (oh, ow) = (self.output_h, self.output_w);
        let pixels = oh * ow;
        let frames = input.frame_size() * pixels;
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let (h, w) = (self.input_shape[1], self.input_shape[2]);
            let (sy, sx) = (self.stride_y, self.stride_x);
            let (off_y, off_x) = self.offsets();
            // The columns have the input type (BIT stays BIT).
            let col =
                super::device::binary_device_buffer(frames, &self.col_shape(), input.is_bit())?;
            let (x, x_stride, bit) = input.binary_device_ptr()?;
            let (y, y_stride, _) = col.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_lut_im2col_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    bit as i32,
                    c_size as u64,
                    h as u64,
                    w as u64,
                    fh as u64,
                    fw as u64,
                    oh as u64,
                    ow as u64,
                    sy as u64,
                    sx as u64,
                    off_y as i64,
                    off_x as i64,
                    self.border_mode as i32,
                    self.border_value,
                    input.frame_size() as u64,
                )
            })?;
            return Ok(col);
        }
        let bit_output = input.is_bit();
        let input = &f32_input(input)?;
        let col = FrameBuffer::new(frames, self.col_shape(), DType::F32, true)?;
        let (window, border_value) = (self.window(), self.border_value);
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
                                    let value = match window.source(c, fy, fx, pixel) {
                                        Some(node) => x[node * x_stride + input_frame],
                                        None => border_value,
                                    };
                                    // SAFETY: each worker writes its own frame range.
                                    unsafe { y.write(col_node * y_stride + frame, value) };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        binary_output(col, bit_output)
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
        let (off_y, off_x) = self.offsets();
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
                    off_y as i64,
                    off_x as i64,
                    self.border_mode as i32,
                    self.border_value,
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
                                        // Border copies get no gradient (BinaryBrain4).
                                        let iy = ((pixel / ow) * sy + fy) as isize - off_y;
                                        let ix = ((pixel % ow) * sx + fx) as isize - off_x;
                                        if iy < 0 || iy >= h as isize || ix < 0 || ix >= w as isize
                                        {
                                            continue;
                                        }
                                        let node = (c * h + iy as usize) * w + ix as usize;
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
        let output = super::device::binary_device_buffer(frames, &output_shape, input.is_bit())?;
        let (x, x_stride, bit) = input.binary_device_ptr()?;
        let (y, y_stride, _) = output.binary_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::lut::bb5_lut_col2im_forward(
                x,
                x_stride as u64,
                y,
                y_stride as u64,
                bit as i32,
                channels as u64,
                pixels as u64,
                frames as u64,
            )
        })?;
        return Ok(output);
    }
    let bit_output = input.is_bit();
    let input = &f32_input(input)?;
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
    binary_output(output, bit_output)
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
        if !self.padding_same && (h < self.filter_h || w < self.filter_w) {
            return Err(LayerError::InvalidParameter(format!(
                "input {h}x{w} is smaller than filter {}x{}",
                self.filter_h, self.filter_w
            )));
        }
        self.input_shape = input_shape.to_vec();
        if self.padding_same {
            if self.border_mode == BorderMode::Reflect101 && (h < 2 || w < 2) {
                return Err(LayerError::InvalidParameter(
                    "reflect_101 border needs an input of at least 2x2".into(),
                ));
            }
            self.output_h = h.div_ceil(self.stride_y);
            self.output_w = w.div_ceil(self.stride_x);
        } else {
            self.output_h = (h - self.filter_h + 1).div_ceil(self.stride_y);
            self.output_w = (w - self.filter_w + 1).div_ceil(self.stride_x);
        }
        let sub_output = self.layer.set_input_shape(&self.col_shape())?;
        self.output_channels = node_size(&sub_output);
        self.sub_output_shape = sub_output;
        Ok(vec![self.output_channels, self.output_h, self.output_w])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_binary(input)?;
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let frames = input.frame_size();
        self.im2col_frames = (frames, frames * self.output_h * self.output_w);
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

    fn visit_layers(&self, visitor: &mut dyn FnMut(&dyn Layer)) {
        visitor(self.layer.as_ref());
    }

    fn visit_layers_mut(&mut self, visitor: &mut dyn FnMut(&mut dyn Layer)) {
        visitor(self.layer.as_mut());
    }

    fn filter2d(&self) -> Option<Filter2dInfo> {
        if self.input_shape.len() != 3 {
            return None;
        }
        Some(Filter2dInfo {
            kind: Filter2dKind::Convolution,
            input_shape: self.input_shape.clone(),
            output_shape: vec![self.output_channels, self.output_h, self.output_w],
            filter_h: self.filter_h,
            filter_w: self.filter_w,
        })
    }

    /// BinaryBrain4's Python `Convolution2d` format: im2col, col2im and the
    /// sub network.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        let ty = object::binary_type_name(self.bit_dtype);
        w.header(&format!("Convolution2d_{ty}_fp32"));
        w.i64(1);
        let (c, h, wd) = match self.input_shape.as_slice() {
            [c, h, w] => (*c, *h, *w),
            _ => (1, 1, 1),
        };
        // ConvolutionIm2Col
        w.header(&format!("ConvolutionIm2Col_{ty}_fp32"));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.index(self.im2col_frames.0); // input_frame_size
        w.index(self.im2col_frames.1); // output_frame_size
        for value in [
            c,
            h,
            wd,
            self.filter_h,
            self.filter_w,
            self.stride_y,
            self.stride_x,
        ] {
            w.index(value);
        }
        w.string(if self.padding_same { "same" } else { "valid" });
        w.i32(self.border_mode as i32);
        if self.bit_dtype {
            w.bool(self.border_value > 0.5);
        } else {
            w.f32(self.border_value);
        }
        // ConvolutionCol2Im
        w.header(&format!("ConvolutionCol2Im_{ty}_fp32"));
        w.i64(1);
        w.model_base("");
        w.index(self.output_h);
        w.index(self.output_w);
        if self.sub_output_shape.is_empty() {
            w.indices(&[self.output_channels]);
        } else {
            w.indices(&self.sub_output_shape);
        }
        w.bool(true);
        self.layer.dump_object(w)
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, "Convolution2d_")?;
        let ty = object::binary_type_name(bit);
        r.version(&[1])?;
        r.expect_header(&[&format!("ConvolutionIm2Col_{ty}_fp32")])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let im2col_frames = (r.index()?, r.index()?);
        let (c, h, w) = (r.index()?, r.index()?, r.index()?);
        let (fh, fw) = (r.index()?, r.index()?);
        let (sy, sx) = (r.index()?, r.index()?);
        let padding = r.string()?;
        let border_mode = BorderMode::from_i32(r.i32()?);
        let border_value = if bit {
            f32::from(u8::from(r.bool()?))
        } else {
            r.f32()?
        };
        if !(padding == "valid" || padding == "same") || fh == 0 || fw == 0 || sy == 0 || sx == 0 {
            return Err(LayerError::InvalidParameter(format!(
                "Convolution2d object: unsupported geometry (padding {padding:?})"
            )));
        }
        r.expect_header(&[&format!("ConvolutionCol2Im_{ty}_fp32")])?;
        r.version(&[1])?;
        r.model_base()?;
        r.index()?;
        r.index()?;
        r.indices()?;
        if !r.bool()? {
            return Err(LayerError::InvalidParameter(
                "Convolution2d object has no sub layer".into(),
            ));
        }
        self.layer.load_object(r)?;
        self.bit_dtype = bit;
        self.filter_h = fh;
        self.filter_w = fw;
        self.stride_y = sy;
        self.stride_x = sx;
        self.padding_same = padding == "same";
        self.border_mode = border_mode;
        self.border_value = border_value;
        self.im2col_frames = im2col_frames;
        self.input_shape.clear();
        if self.padding_same || (h >= fh && w >= fw) {
            self.set_input_shape(&[c, h, w])?;
        }
        Ok(())
    }
}
