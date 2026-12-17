// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible utility layers: [`Dropout`], [`Shuffle`],
//! [`BitEncode`], [`InsertBitError`] and [`Concatenate`].

use super::ForwardStack;
use super::object::{self, ObjectReader, ObjectWriter};
use super::{Layer, LayerError, Rng, binary_output, f32_input, node_size, require_binary};
use crate::tensor::{ArithOp, ArithOperand, DType, FrameBuffer};

fn invalid(message: impl Into<String>) -> LayerError {
    LayerError::InvalidParameter(message.into())
}

// ---------------------------------------------------------------------------
// Dropout
// ---------------------------------------------------------------------------

/// BinaryBrain4 `Dropout`: in training every node is dropped (set to 0 in
/// all frames of the mini-batch) with probability `rate`; in inference the
/// values are scaled by `1 - rate`. BIT inputs give BIT outputs; binary
/// values are passed through unscaled in inference.
pub struct Dropout {
    rate: f64,
    rng: Rng,
    bit_dtype: bool,
    mask: Vec<bool>,
    input_shape: Vec<usize>,
    /// Frame count and mask of each training forward.
    saved: ForwardStack<(usize, Vec<bool>)>,
}

impl Dropout {
    pub fn new(rate: f64, seed: u64) -> Result<Self, LayerError> {
        if !(0.0..=1.0).contains(&rate) {
            return Err(invalid(format!(
                "Dropout rate must be in [0, 1], got {rate}"
            )));
        }
        Ok(Self {
            rate,
            rng: Rng::new(seed),
            bit_dtype: false,
            mask: Vec::new(),
            input_shape: Vec::new(),
            saved: ForwardStack::default(),
        })
    }

    /// BinaryBrain4 forward type `BIT` (object name only).
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// The node mask of the last training forward (`true`: kept).
    pub fn mask(&self) -> &[bool] {
        &self.mask
    }
}

impl Layer for Dropout {
    fn clear(&mut self) {
        self.saved.clear();
    }

    fn name(&self) -> &'static str {
        "Dropout"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.input_shape = input_shape.to_vec();
        Ok(self.input_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_binary(input)?;
        self.set_input_shape(input.node_shape())?;
        if train {
            let rate = self.rate;
            self.mask = (0..input.node_size())
                .map(|_| self.rng.next_f64() > rate)
                .collect();
            self.saved.push((input.frame_size(), self.mask.clone()));
            return Ok(input.mask_nodes(&self.mask)?);
        }
        if input.is_bit() {
            return Ok(input.clone());
        }
        Ok(input.arith(
            ArithOperand::Scalar((1.0 - self.rate) as f32 as f64),
            ArithOp::Mul,
            false,
        )?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let (frames, mask) = self.saved.pop("Dropout")?;
        super::require_f32(grad_output)?;
        if grad_output.frame_size() != frames || grad_output.node_size() != mask.len() {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, mask.len()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        Ok(grad_output.mask_nodes(&mask)?)
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "Dropout_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.activation_base(&self.input_shape);
        w.bool(false); // host_only
        w.f64(self.rate);
        let mask: Vec<i8> = self.mask.iter().map(|&keep| -i8::from(keep)).collect();
        w.tensor_i8(&[mask.len()], &mask);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, "Dropout_")?;
        r.version(&[1])?;
        let shape = r.activation_base()?;
        r.bool()?; // host_only
        let rate = r.f64()?;
        let (_, mask) = r.tensor_i8()?;
        if !(0.0..=1.0).contains(&rate) {
            return Err(invalid(format!("Dropout object: invalid rate {rate}")));
        }
        self.bit_dtype = bit;
        self.input_shape = shape;
        self.rate = rate;
        self.mask = mask.into_iter().map(|v| v != 0).collect();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shuffle
// ---------------------------------------------------------------------------

/// BinaryBrain4 `Shuffle` (ShuffleNet style): the nodes are split into
/// `shuffle_unit` groups and interleaved, `y[i * unit + j] = x[j * (n /
/// unit) + i]`. Any data type.
pub struct Shuffle {
    shuffle_unit: usize,
    configured_shape: Vec<usize>,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}

impl Shuffle {
    /// `output_shape`: the output node shape (empty: the input shape).
    pub fn new(shuffle_unit: usize, output_shape: Vec<usize>) -> Result<Self, LayerError> {
        if shuffle_unit == 0 {
            return Err(invalid("Shuffle shuffle_unit must be nonzero"));
        }
        Ok(Self {
            shuffle_unit,
            configured_shape: output_shape.clone(),
            input_shape: Vec::new(),
            output_shape,
        })
    }

    pub fn shuffle_unit(&self) -> usize {
        self.shuffle_unit
    }

    /// Output node `k` reads input node `table[k]` (`inverse`: backward).
    fn table(&self, nodes: usize, inverse: bool) -> Vec<usize> {
        let y_unit = self.shuffle_unit;
        let x_unit = nodes / y_unit;
        let mut table = vec![0; nodes];
        for i in 0..x_unit {
            for j in 0..y_unit {
                let (y, x) = (i * y_unit + j, j * x_unit + i);
                if inverse {
                    table[x] = y;
                } else {
                    table[y] = x;
                }
            }
        }
        table
    }
}

impl Layer for Shuffle {
    fn name(&self) -> &'static str {
        "Shuffle"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let size = node_size(input_shape);
        self.input_shape = input_shape.to_vec();
        self.output_shape =
            if self.configured_shape.is_empty() || node_size(&self.configured_shape) != size {
                input_shape.to_vec()
            } else {
                self.configured_shape.clone()
            };
        if !size.is_multiple_of(self.shuffle_unit) {
            return Err(invalid(format!(
                "Shuffle: {size} nodes are not a multiple of shuffle_unit {}",
                self.shuffle_unit
            )));
        }
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, _train: bool) -> Result<FrameBuffer, LayerError> {
        let shape = self.set_input_shape(input.node_shape())?;
        let table = self.table(input.node_size(), false);
        Ok(input.gather_nodes(&table, shape)?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let nodes = grad_output.node_size();
        if self.input_shape.is_empty() || node_size(&self.input_shape) != nodes {
            return Err(LayerError::NoForwardState("Shuffle"));
        }
        let table = self.table(nodes, true);
        Ok(grad_output.gather_nodes(&table, self.input_shape.clone())?)
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.output_shape.clone()
    }

    fn info_text(&self) -> String {
        format!("\n shuffle_unit : {}", self.shuffle_unit)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("Shuffle");
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        w.index(self.shuffle_unit);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["Shuffle"])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        let unit = r.index()?;
        if unit == 0 {
            return Err(invalid("Shuffle object: shuffle_unit must be nonzero"));
        }
        self.shuffle_unit = unit;
        self.input_shape = input_shape;
        self.configured_shape = output_shape.clone();
        self.output_shape = output_shape;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// BitEncode
// ---------------------------------------------------------------------------

/// BinaryBrain4 `BitEncode`: a real value `x` in `[0, 1]` becomes the
/// `bit_size` bits of `(int)(x * (2^bit_size - 1))`, bit `b` of node `n`
/// at output node `b * nodes + n` (the depth grows by `bit_size`). Inputs
/// are clipped to `[0, 1]` (BinaryBrain4's CUDA behavior; its CPU code does
/// not clip). The gradient is zero.
pub struct BitEncode {
    bit_size: usize,
    configured_shape: Vec<usize>,
    bit_dtype: bool,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    /// Frame count and input node shape of each training forward.
    saved_frames: ForwardStack<(usize, Vec<usize>)>,
}

impl BitEncode {
    pub fn new(bit_size: usize, output_shape: Vec<usize>) -> Result<Self, LayerError> {
        if !(1..=31).contains(&bit_size) {
            return Err(invalid(format!(
                "BitEncode bit_size must be 1..=31, got {bit_size}"
            )));
        }
        Ok(Self {
            bit_size,
            configured_shape: output_shape.clone(),
            bit_dtype: false,
            input_shape: Vec::new(),
            output_shape,
            saved_frames: ForwardStack::default(),
        })
    }

    /// `bin_dtype=BIT`: BIT output.
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    pub fn bit_size(&self) -> usize {
        self.bit_size
    }
}

impl Layer for BitEncode {
    fn clear(&mut self) {
        self.saved_frames.clear();
    }

    fn name(&self) -> &'static str {
        "BitEncode"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if input_shape.is_empty() {
            return Err(invalid("BitEncode: empty input shape"));
        }
        self.input_shape = input_shape.to_vec();
        let size = node_size(input_shape) * self.bit_size;
        self.output_shape =
            if self.configured_shape.is_empty() || node_size(&self.configured_shape) != size {
                let mut shape = input_shape.to_vec();
                shape[0] *= self.bit_size;
                shape
            } else {
                self.configured_shape.clone()
            };
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        super::require_f32(input)?;
        let shape = self.set_input_shape(input.node_shape())?;
        let (frames, nodes) = (input.frame_size(), input.node_size());
        if train {
            self.saved_frames.push((frames, self.input_shape.clone()));
        }
        let scale = ((1u32 << self.bit_size) - 1) as f32;
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output = super::device::binary_device_buffer(frames, &shape, self.bit_dtype)?;
            let (x, x_stride) = input.f32_device_ptr()?;
            let (y, y_stride, bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::utility::bb5_bit_encode(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    i32::from(bit),
                    self.bit_size as i32,
                    scale,
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let output = FrameBuffer::new(frames, shape, DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let v = (x[node * x_stride + frame].clamp(0.0, 1.0) * scale) as i32;
                        for bit in 0..self.bit_size {
                            y[(nodes * bit + node) * y_stride + frame] = ((v >> bit) & 1) as f32;
                        }
                    }
                }
            })
        })??;
        binary_output(output, self.bit_dtype)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let (frames, input_shape) = self.saved_frames.pop("BitEncode")?;
        Ok(FrameBuffer::zeros(
            frames,
            input_shape,
            DType::F32,
            !grad_output.is_device_available(),
        )?)
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.output_shape.clone()
    }

    fn info_text(&self) -> String {
        format!("\n bit_size : {}", self.bit_size)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "BitEncode_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.index(self.bit_size);
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, "BitEncode_")?;
        r.version(&[1])?;
        r.model_base()?;
        let bit_size = r.index()?;
        let input_shape = r.indices()?;
        let mut output_shape = r.indices()?;
        if !(1..=31).contains(&bit_size) {
            return Err(invalid(format!(
                "BitEncode object: invalid bit_size {bit_size}"
            )));
        }
        if output_shape.is_empty() && !input_shape.is_empty() {
            output_shape = input_shape.clone();
            output_shape[0] *= bit_size;
        }
        self.bit_dtype = bit;
        self.bit_size = bit_size;
        self.input_shape = input_shape;
        self.configured_shape = output_shape.clone();
        self.output_shape = output_shape;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// InsertBitError
// ---------------------------------------------------------------------------

/// BinaryBrain4 `InsertBitError::GenRand`: a 16-bit value per element.
#[inline]
fn bit_error_rand(seed: i32, node: usize, frame: usize, frames: usize) -> i32 {
    let s = (seed as u32).wrapping_add((frames * node + frame) as u32);
    (1_103_515_245u32.wrapping_mul(s).wrapping_add(12345) & 0xffff) as i32
}

/// BinaryBrain4 `InsertBitError`: in training each binary value is flipped
/// (or set to 0 with `mask_mode`) with probability `error_rate`; the
/// gradient of a flipped value is negated (zeroed with `mask_mode`).
/// Inference passes the input through. Unlike BinaryBrain4 the input buffer
/// is not modified.
pub struct InsertBitError {
    error_rate: f64,
    mask_mode: bool,
    bit_dtype: bool,
    rng: Rng,
    seeds: ForwardStack<(i32, usize)>,
    shape: Vec<usize>,
}

impl InsertBitError {
    pub fn new(error_rate: f64, mask_mode: bool) -> Result<Self, LayerError> {
        if !(0.0..=1.0).contains(&error_rate) {
            return Err(invalid(format!(
                "InsertBitError error_rate must be in [0, 1], got {error_rate}"
            )));
        }
        Ok(Self {
            error_rate,
            mask_mode,
            bit_dtype: false,
            rng: Rng::new(1),
            seeds: ForwardStack::default(),
            shape: Vec::new(),
        })
    }

    /// BinaryBrain4 binary type `BIT` (object name only).
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    pub fn error_rate(&self) -> f64 {
        self.error_rate
    }

    pub fn set_error_rate(&mut self, error_rate: f64) {
        self.error_rate = error_rate;
    }

    fn error_th(&self) -> i32 {
        (self.error_rate * 65536.0) as i32
    }
}

impl Layer for InsertBitError {
    fn clear(&mut self) {
        self.seeds.clear();
    }

    fn name(&self) -> &'static str {
        "InsertBitError"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.shape = input_shape.to_vec();
        Ok(self.shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        require_binary(input)?;
        self.set_input_shape(input.node_shape())?;
        if !train {
            return Ok(input.clone());
        }
        let (frames, nodes) = (input.frame_size(), input.node_size());
        let seed = self.rng.next_u64() as u32 as i32;
        self.seeds.push((seed, frames));
        let (error_th, mask_mode) = (self.error_th(), self.mask_mode);
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output =
                super::device::binary_device_buffer(frames, input.node_shape(), input.is_bit())?;
            let (x, x_stride, bit) = input.binary_device_ptr()?;
            let (y, y_stride, _) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::utility::bb5_bit_error_forward(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    i32::from(bit),
                    seed,
                    error_th,
                    i32::from(mask_mode),
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let bit_output = input.is_bit();
        let input = f32_input(input)?;
        let output = FrameBuffer::new(frames, input.node_shape().to_vec(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let mut v = x[node * x_stride + frame];
                        if bit_error_rand(seed, node, frame, frames) < error_th {
                            v = if mask_mode { 0.0 } else { 1.0 - v };
                        }
                        y[node * y_stride + frame] = v;
                    }
                }
            })
        })??;
        binary_output(output, bit_output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let (seed, frames) = self.seeds.pop("InsertBitError")?;
        super::require_f32(grad_output)?;
        let nodes = grad_output.node_size();
        if grad_output.frame_size() != frames {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, nodes],
                actual: vec![grad_output.frame_size(), nodes],
            });
        }
        let (error_th, mask_mode) = (self.error_th(), self.mask_mode);
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, grad_output.node_shape())?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::utility::bb5_bit_error_backward(
                    dy,
                    dy_stride as u64,
                    dx,
                    dx_stride as u64,
                    seed,
                    error_th,
                    i32::from(mask_mode),
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input =
            FrameBuffer::new(frames, grad_output.node_shape().to_vec(), DType::F32, true)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for node in 0..nodes {
                    for frame in 0..frames {
                        let mut g = dy[node * dy_stride + frame];
                        if bit_error_rand(seed, node, frame, frames) < error_th {
                            g = if mask_mode { 0.0 } else { -g };
                        }
                        dx[node * dx_stride + frame] = g;
                    }
                }
            })
        })??;
        Ok(grad_input)
    }

    fn input_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    fn command(&mut self, args: &[&str]) {
        if let ["error_rate", value] = args
            && let Ok(value) = value.parse::<f64>()
        {
            self.error_rate = value;
        }
    }

    /// BinaryBrain4 format version 2: the error rate and `mask_mode`.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "InsertBitError_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(2);
        w.model_base("");
        w.f64(self.error_rate);
        w.bool(self.mask_mode);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, "InsertBitError_")?;
        let version = r.version(&[1, 2])?;
        r.model_base()?;
        let rate = r.f64()?;
        // version 1 does not save mask_mode: keep the current setting
        let mask_mode = if version >= 2 {
            r.bool()?
        } else {
            self.mask_mode
        };
        if !(0.0..=1.0).contains(&rate) {
            return Err(invalid(format!(
                "InsertBitError object: invalid error_rate {rate}"
            )));
        }
        self.bit_dtype = bit;
        self.error_rate = rate;
        self.mask_mode = mask_mode;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Concatenate
// ---------------------------------------------------------------------------

/// BinaryBrain4 `Concatenate`: joins several inputs along the first shape
/// dimension (the channels of `[c, h, w]`). The other dimensions must match.
/// Use [`Concatenate::forward_multi`] / [`Concatenate::backward_multi`];
/// the single input [`Layer`] interface passes one input through.
#[derive(Default)]
pub struct Concatenate {
    input_shapes: Vec<Vec<usize>>,
    output_shape: Vec<usize>,
    saved_shapes: ForwardStack<Vec<Vec<usize>>>,
}

impl Concatenate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fixes the input shapes and returns the output shape.
    pub fn set_input_shape_multi(
        &mut self,
        shapes: &[Vec<usize>],
    ) -> Result<Vec<usize>, LayerError> {
        let first = shapes
            .first()
            .ok_or_else(|| invalid("Concatenate needs at least one input"))?;
        if first.is_empty() {
            return Err(invalid("Concatenate: empty input shape"));
        }
        let mut output = first.clone();
        for shape in &shapes[1..] {
            if shape.len() != first.len() || shape[1..] != first[1..] {
                return Err(LayerError::ShapeMismatch {
                    expected: first.clone(),
                    actual: shape.clone(),
                });
            }
            output[0] += shape[0];
        }
        self.input_shapes = shapes.to_vec();
        self.output_shape = output.clone();
        Ok(output)
    }

    pub fn input_shapes(&self) -> &[Vec<usize>] {
        &self.input_shapes
    }

    pub fn forward_multi(
        &mut self,
        inputs: &[FrameBuffer],
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        let shapes: Vec<Vec<usize>> = inputs.iter().map(|x| x.node_shape().to_vec()).collect();
        let shape = self.set_input_shape_multi(&shapes)?;
        if train {
            self.saved_shapes.push(shapes);
        }
        let parts: Vec<&FrameBuffer> = inputs.iter().collect();
        Ok(FrameBuffer::concat_nodes(&parts, shape)?)
    }

    pub fn backward_multi(
        &mut self,
        grad_output: &FrameBuffer,
    ) -> Result<Vec<FrameBuffer>, LayerError> {
        let shapes = self.saved_shapes.pop("Concatenate")?;
        let shape = self.set_input_shape_multi(&shapes)?;
        if grad_output.node_size() != node_size(&shape) {
            return Err(LayerError::ShapeMismatch {
                expected: shape,
                actual: grad_output.node_shape().to_vec(),
            });
        }
        let mut offset = 0;
        let mut grads = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let size = node_size(&shape);
            let table: Vec<usize> = (offset..offset + size).collect();
            grads.push(grad_output.gather_nodes(&table, shape)?);
            offset += size;
        }
        Ok(grads)
    }
}

impl Layer for Concatenate {
    fn clear(&mut self) {
        self.saved_shapes.clear();
    }

    fn name(&self) -> &'static str {
        "Concatenate"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.set_input_shape_multi(&[input_shape.to_vec()])
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        self.forward_multi(std::slice::from_ref(input), train)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let mut grads = self.backward_multi(grad_output)?;
        if grads.len() != 1 {
            return Err(invalid(
                "Concatenate with several inputs: use backward_multi",
            ));
        }
        Ok(grads.pop().expect("one gradient"))
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shapes.first().cloned().unwrap_or_default()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.output_shape.clone()
    }

    /// BinaryBrain4 writes the input shape list as raw `std::vector` objects
    /// (24 bytes each, pointers included). Zero bytes are written in their
    /// place (an empty vector for BinaryBrain4) and skipped when read; the
    /// input shapes are fixed again by the next forward.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("Concatenate");
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.index(self.input_shapes.len());
        w.bytes(&vec![0u8; 24 * self.input_shapes.len()]);
        w.indices(&self.output_shape);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["Concatenate"])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let count = r.index()?;
        let len = count
            .checked_mul(24)
            .ok_or_else(|| invalid("Concatenate object: invalid input count"))?;
        r.bytes(len)?;
        self.output_shape = r.indices()?;
        // Unknown until the next forward (as BinaryBrain4's empty vectors).
        self.input_shapes = vec![Vec::new(); count];
        Ok(())
    }
}
