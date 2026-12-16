// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `AverageLut` and `MaxLut` (fixed LUTs over `n`
//! connected inputs).
//!
//! `AverageLut`: with binarization (default) the output is the majority
//! vote of the binary inputs: `1` when more inputs are `1` than `0` (ties
//! give `0`), as BinaryBrain4's `BIT` implementation. Without binarization
//! the output is the mean of the inputs. Backward passes `dy / n` to every
//! input.
//!
//! `MaxLut`: the maximum of the inputs (the OR of binary inputs), `> 0.5`
//! when binarized. `binarize_input` binarizes the inputs first (`> 0.5`).
//! Backward passes `dy` to the first input holding the maximum.

use super::differentiable_lut::zeroed;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges, tiles};
use super::random::Rng;
use super::{
    Connection, Layer, LayerError, LutTable, binary_output, f32_input, node_size, require_f32,
};
use crate::tensor::{DType, FrameBuffer};

/// The LUT function of a [`LutPool`].
pub trait LutPoolKind: Send + 'static {
    /// BinaryBrain4 model name.
    const NAME: &'static str;
    /// `true`: maximum (`MaxLut`), `false`: average / majority (`AverageLut`).
    const MAX: bool;
}

pub struct AverageKind;
pub struct MaxKind;

impl LutPoolKind for AverageKind {
    const NAME: &'static str = "AverageLut";
    const MAX: bool = false;
}

impl LutPoolKind for MaxKind {
    const NAME: &'static str = "MaxLut";
    const MAX: bool = true;
}

/// BinaryBrain4 `AverageLut`.
pub type AverageLut = LutPool<AverageKind>;
/// BinaryBrain4 `MaxLut`.
pub type MaxLut = LutPool<MaxKind>;

pub struct LutPool<K: LutPoolKind> {
    kind: std::marker::PhantomData<K>,
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    n: usize,
    connection: Connection,
    binarize: bool,
    binarize_input: bool,
    seed: u64,
    bit_dtype: bool,
    input_table: Vec<u32>,
    saved_frames: Option<usize>,
    /// `MaxLut`: the input of the training forward.
    saved_input: Option<FrameBuffer>,
    #[cfg(feature = "cuda")]
    device_table: Option<super::device::DeviceArray>,
}

impl<K: LutPoolKind> LutPool<K> {
    /// 6-input LUT with serial connection and binary output (BinaryBrain4
    /// defaults).
    pub fn new(output_shape: Vec<usize>) -> Result<Self, LayerError> {
        if output_shape.is_empty() || output_shape.contains(&0) {
            return Err(LayerError::InvalidParameter(format!(
                "{} output shape must be non-empty",
                K::NAME
            )));
        }
        Ok(Self {
            kind: std::marker::PhantomData,
            output_shape,
            input_shape: Vec::new(),
            n: 6,
            connection: Connection::Serial,
            binarize: true,
            binarize_input: false,
            seed: 1,
            bit_dtype: false,
            input_table: Vec::new(),
            saved_frames: None,
            saved_input: None,
            #[cfg(feature = "cuda")]
            device_table: None,
        })
    }

    pub fn with_n(mut self, n: usize) -> Result<Self, LayerError> {
        if n == 0 {
            return Err(LayerError::InvalidParameter("N must be nonzero".into()));
        }
        self.n = n;
        Ok(self)
    }

    pub fn with_connection(mut self, connection: Connection) -> Self {
        self.connection = connection;
        self
    }

    pub fn with_binarize(mut self, binarize: bool) -> Self {
        self.binarize = binarize;
        self
    }

    /// Binarize the inputs (`> 0.5`) first (BinaryBrain4 `binarize_input`;
    /// with `binarize` `AverageLut` takes the majority of binary inputs
    /// either way).
    pub fn with_binarize_input(mut self, binarize_input: bool) -> Self {
        self.binarize_input = binarize_input;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// BinaryBrain4 data type of the binary signal (`BIT` when `true`), used
    /// for the object name in serialization.
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    pub fn output_node_size(&self) -> usize {
        node_size(&self.output_shape)
    }

    pub fn connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.input_table[output_node * self.n + input_index] as usize
    }

    /// BinaryBrain4 `set_node_connection_index` (after the input shape is set).
    pub fn set_connection_index(
        &mut self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> Result<(), LayerError> {
        if output_node >= self.output_node_size()
            || input_index >= self.n
            || input_node >= node_size(&self.input_shape)
        {
            return Err(LayerError::InvalidParameter(
                "connection index out of range".into(),
            ));
        }
        self.input_table[output_node * self.n + input_index] = input_node as u32;
        #[cfg(feature = "cuda")]
        {
            self.device_table = None;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn device_table(&mut self) -> Result<*const i32, LayerError> {
        if self.device_table.is_none() {
            self.device_table = Some(super::device::upload_table(&self.input_table)?);
        }
        self.device_table.as_ref().expect("uploaded").ptr()
    }
}

impl<K: LutPoolKind> Layer for LutPool<K> {
    fn clear(&mut self) {
        self.saved_input = None;
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.output_shape.clone()
    }

    fn name(&self) -> &'static str {
        K::NAME
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if self.input_shape.as_slice() != input_shape {
            let input_size = node_size(input_shape);
            if input_size == 0 {
                return Err(LayerError::InvalidParameter(
                    "input shape must be non-empty".into(),
                ));
            }
            let mut rng = Rng::new(self.seed);
            self.input_shape = input_shape.to_vec();
            let _ = input_size;
            self.input_table = self.connection.build(
                &self.input_shape,
                &self.output_shape,
                self.n,
                rng.next_u64(),
            )?;
            #[cfg(feature = "cuda")]
            {
                self.device_table = None;
            }
        }
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        // BIT output for `bin_dtype=BIT` (binary values only).
        let bit_output = self.bit_dtype && self.binarize;
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            let output =
                super::device::binary_device_buffer(frames, &self.output_shape, bit_output)?;
            let table = self.device_table()?;
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                if K::MAX {
                    crate::cuda::kernels::lut::bb5_max_lut_forward(
                        x,
                        x_stride as u64,
                        x_bit as i32,
                        table,
                        n as i32,
                        self.binarize_input as i32,
                        self.binarize as i32,
                        y,
                        y_stride as u64,
                        y_bit as i32,
                        nodes as u64,
                        frames as u64,
                    )
                } else {
                    crate::cuda::kernels::lut::bb5_average_lut_forward(
                        x,
                        x_stride as u64,
                        x_bit as i32,
                        table,
                        n as i32,
                        self.binarize as i32,
                        self.binarize_input as i32,
                        y,
                        y_stride as u64,
                        y_bit as i32,
                        nodes as u64,
                        frames as u64,
                    )
                }
            })?;
            if train {
                self.saved_frames = Some(frames);
                if K::MAX {
                    self.saved_input = Some(input.clone());
                }
            }
            return Ok(output);
        }
        if train && K::MAX {
            self.saved_input = Some(input.clone());
        }
        let input = &f32_input(input)?;
        let output = FrameBuffer::new(frames, self.output_shape.clone(), DType::F32, true)?;
        let binarize_input = self.binarize_input;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for tile in tiles(range) {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            for frame in tile.clone() {
                                let value = if K::MAX {
                                    let m = inputs
                                        .iter()
                                        .map(|&i| {
                                            max_input(
                                                x[i as usize * x_stride + frame],
                                                binarize_input,
                                            )
                                        })
                                        .fold(f32::MIN, f32::max);
                                    if self.binarize {
                                        if m > 0.5 { 1.0 } else { 0.0 }
                                    } else {
                                        m
                                    }
                                } else if self.binarize {
                                    let ones = inputs
                                        .iter()
                                        .filter(|&&i| x[i as usize * x_stride + frame] > 0.5)
                                        .count();
                                    if 2 * ones > n { 1.0 } else { 0.0 }
                                } else {
                                    inputs
                                        .iter()
                                        .map(|&i| {
                                            max_input(
                                                x[i as usize * x_stride + frame],
                                                binarize_input,
                                            )
                                        })
                                        .sum::<f32>()
                                        / n as f32
                                };
                                // SAFETY: each worker writes its own frame range.
                                unsafe { y.write(node * y_stride + frame, value) };
                            }
                        }
                    }
                });
            })
        })??;
        if train {
            self.saved_frames = Some(frames);
        }
        binary_output(output, bit_output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LayerError::NoForwardState(K::NAME))?;
        require_f32(grad_output)?;
        if grad_output.frame_size() != frames || grad_output.node_size() != self.output_node_size()
        {
            return Err(LayerError::ShapeMismatch {
                expected: vec![frames, self.output_node_size()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        if K::MAX {
            let input = self
                .saved_input
                .take()
                .ok_or(LayerError::NoForwardState(K::NAME))?;
            return self.max_backward(&input, grad_output, frames);
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let scale = 1.0 / n as f32;
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let table = self.device_table()?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_average_lut_backward(
                    dy,
                    dy_stride as u64,
                    table,
                    n as i32,
                    dx,
                    dx_stride as u64,
                    node_size(&self.input_shape) as u64,
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let grad_input = zeroed(frames, &self.input_shape)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                let dx = SharedMut(dx.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for tile in tiles(range) {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            for frame in tile.clone() {
                                let g = dy[node * dy_stride + frame] * scale;
                                for &input in inputs {
                                    // SAFETY: each worker writes its own frame range.
                                    unsafe { dx.add(input as usize * dx_stride + frame, g) };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        Ok(grad_input)
    }

    /// BinaryBrain4 `AverageLut::GetLutTable`: `1` when more inputs are `1`
    /// than `0`. `MaxLut`: the OR of the inputs (BinaryBrain4 returns the
    /// majority vote there, binarybrain4-issues.md).
    fn lut_table(&self) -> Result<Option<LutTable>, LayerError> {
        if self.input_shape.is_empty() {
            return Err(LayerError::InvalidParameter(format!(
                "{}: set the input shape before reading the LUT table",
                K::NAME
            )));
        }
        let n = self.n;
        if n > 6 {
            return Err(LayerError::InvalidParameter(format!(
                "{}: LUT tables need N <= 6",
                K::NAME
            )));
        }
        let size = 1usize << n;
        let row: Vec<bool> = (0..size)
            .map(|pattern| {
                if K::MAX {
                    pattern != 0
                } else {
                    2 * (pattern as u32).count_ones() as usize > n
                }
            })
            .collect();
        Ok(Some(LutTable {
            input_shape: self.input_shape.clone(),
            output_shape: self.output_shape.clone(),
            n,
            connections: self.input_table.iter().map(|&c| c as usize).collect(),
            table: (0..self.output_node_size())
                .flat_map(|_| row.iter().copied())
                .collect(),
        }))
    }

    /// BinaryBrain4 `binary` (BinaryBrain5 binarizes the output only; the
    /// input is binary already).
    fn command(&mut self, args: &[&str]) {
        if let [command, value] = args
            && let Some(value) = super::eval_bool(value)
        {
            match *command {
                "binary" => {
                    self.binarize = value;
                    self.binarize_input = value;
                }
                "binarize_output" => self.binarize = value,
                "binarize_input" => self.binarize_input = value,
                _ => {}
            }
        }
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "{}_{}_fp32",
            K::NAME,
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.i32(self.n as i32);
        w.bool(false); // host_only
        w.string(self.connection.name());
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        w.bool(self.binarize_input);
        w.bool(self.binarize);
        let table: Vec<i32> = self.input_table.iter().map(|&c| c as i32).collect();
        w.tensor_i32(&[self.output_node_size(), self.n], &table);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, &format!("{}_", K::NAME))?;
        r.version(&[1])?;
        r.model_base()?;
        let n = r.i32()?;
        r.bool()?; // host_only
        let connection = r.string()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        let binarize_input = r.bool()?;
        let binarize = r.bool()?;
        let (_, table) = r.tensor_i32()?;
        object::check_shape(
            &format!("{} output", K::NAME),
            &self.output_shape,
            &output_shape,
        )?;
        if n <= 0 || table.len() != node_size(&output_shape) * n as usize {
            return Err(LayerError::InvalidParameter(format!(
                "{} object: connection table size mismatch",
                K::NAME
            )));
        }
        self.n = n as usize;
        self.connection = Connection::parse(&connection)?;
        self.output_shape = output_shape;
        self.input_shape = input_shape;
        self.binarize = binarize;
        self.binarize_input = binarize_input;
        self.bit_dtype = bit;
        self.input_table = table.iter().map(|&c| c as u32).collect();
        #[cfg(feature = "cuda")]
        {
            self.device_table = None;
        }
        Ok(())
    }
}

#[inline]
fn max_input(value: f32, binarize_input: bool) -> f32 {
    if binarize_input {
        if value > 0.5 { 1.0 } else { 0.0 }
    } else {
        value
    }
}

impl<K: LutPoolKind> LutPool<K> {
    /// `MaxLut` backward: `dy` to the first input holding the maximum.
    fn max_backward(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
        frames: usize,
    ) -> Result<FrameBuffer, LayerError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let binarize_input = self.binarize_input;
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) && super::device::use_device(input) {
            let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
            let table = self.device_table()?;
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (dy, dy_stride) = grad_output.f32_device_ptr()?;
            let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_max_lut_backward(
                    x,
                    x_stride as u64,
                    x_bit as i32,
                    dy,
                    dy_stride as u64,
                    table,
                    n as i32,
                    binarize_input as i32,
                    dx,
                    dx_stride as u64,
                    node_size(&self.input_shape) as u64,
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(grad_input);
        }
        let input = f32_input(input)?;
        let grad_input = zeroed(frames, &self.input_shape)?;
        input.with_f32_host(|x, x_stride| {
            grad_output.with_f32_host(|dy, dy_stride| {
                grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                    let dx = SharedMut(dx.as_mut_ptr());
                    for_frame_ranges(frames, |range| {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            for frame in range.clone() {
                                let mut best = f32::MIN;
                                let mut index = 0;
                                for (i, &input) in inputs.iter().enumerate() {
                                    let v = max_input(
                                        x[input as usize * x_stride + frame],
                                        binarize_input,
                                    );
                                    if v > best {
                                        best = v;
                                        index = i;
                                    }
                                }
                                let g = dy[node * dy_stride + frame];
                                // SAFETY: each worker writes its own frame range.
                                unsafe { dx.add(inputs[index] as usize * dx_stride + frame, g) };
                            }
                        }
                    });
                })
            })
        })???;
        Ok(grad_input)
    }
}
