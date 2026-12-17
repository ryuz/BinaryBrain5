// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `BinaryLut` (`BinaryLutN`): the inference LUT
//! layer that maps directly to FPGA LUTs.
//!
//! Each output node is an `n`-input (1..=6) LUT with a `2^n` entry binary
//! table. Input `j` sets bit `j` of the table index when it is `1`
//! (`x > 0.5`); the output is the table entry (`0.0` / `1.0`). The layer
//! does not learn: it imports the tables from a trained `DifferentiableLut`
//! or `AverageLut` ([`BinaryLut::import_layer`]). Backward returns zeros, as
//! BinaryBrain4.

use super::ForwardStack;
use super::differentiable_lut::zeroed;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges, tiles};
use super::random::Rng;
use super::{Connection, Layer, LayerError, binary_output, f32_input, node_size};
use crate::tensor::{DType, FrameBuffer};

/// A layer viewed as binary LUTs (BinaryBrain4 `SparseModel`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LutTable {
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    /// LUT inputs per node.
    pub n: usize,
    /// `[output_node][n]` input node of each LUT input.
    pub connections: Vec<usize>,
    /// `[output_node][2^n]` output for each input pattern (bit `j` of the
    /// pattern is input `j`).
    pub table: Vec<bool>,
}

impl LutTable {
    pub fn input_node_size(&self) -> usize {
        node_size(&self.input_shape)
    }

    pub fn output_node_size(&self) -> usize {
        node_size(&self.output_shape)
    }

    pub fn table_size(&self) -> usize {
        1 << self.n
    }

    pub fn connection(&self, node: usize, input: usize) -> usize {
        self.connections[node * self.n + input]
    }

    pub fn value(&self, node: usize, pattern: usize) -> bool {
        self.table[node * self.table_size() + pattern]
    }
}

pub struct BinaryLut {
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    n: usize,
    connection: Connection,
    seed: u64,
    bit_dtype: bool,
    input_table: Vec<u32>,
    /// Bit `p` of `lut[node]` is the output for input pattern `p`.
    lut: Vec<u64>,
    saved_frames: ForwardStack<usize>,
    #[cfg(feature = "cuda")]
    device: Option<(super::device::DeviceArray, super::device::DeviceArray)>,
}

impl BinaryLut {
    /// 6-input LUT layer with random connection (BinaryBrain4 defaults).
    pub fn new(output_shape: Vec<usize>) -> Result<Self, LayerError> {
        if output_shape.is_empty() || output_shape.contains(&0) {
            return Err(LayerError::InvalidParameter(
                "BinaryLut output shape must be non-empty".into(),
            ));
        }
        Ok(Self {
            output_shape,
            input_shape: Vec::new(),
            n: 6,
            connection: Connection::Random,
            seed: 1,
            bit_dtype: false,
            input_table: Vec::new(),
            lut: Vec::new(),
            saved_frames: ForwardStack::default(),
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// Number of LUT inputs (1..=6).
    pub fn with_n(mut self, n: usize) -> Result<Self, LayerError> {
        if !(1..=6).contains(&n) {
            return Err(LayerError::InvalidParameter("N must be in 1..=6".into()));
        }
        self.n = n;
        Ok(self)
    }

    pub fn with_connection(mut self, connection: Connection) -> Self {
        self.connection = connection;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// BinaryBrain4 data type of the binary signal (`BIT` when `true`,
    /// `FP32` otherwise). It selects the object name used in
    /// serialization (`BinaryLut6_bit_fp32` / `BinaryLut6_fp32_fp32`).
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
    }

    /// Creates a layer with the shapes, connections and tables of `layer`
    /// (BinaryBrain4 `BinaryLut.from_sparse_model`).
    pub fn from_layer(layer: &dyn Layer) -> Result<Self, LayerError> {
        let table = layer.lut_table()?.ok_or_else(|| not_a_lut(layer))?;
        let mut lut = Self::new(table.output_shape.clone())?.with_n(table.n)?;
        lut.set_input_shape(&table.input_shape)?;
        lut.set_lut_table(&table)?;
        Ok(lut)
    }

    /// Copies the connections and the binary tables of a LUT layer
    /// (BinaryBrain4 `BinaryLut.import_layer`). The layers must have the same
    /// input and output node counts and LUT input count.
    pub fn import_layer(&mut self, layer: &dyn Layer) -> Result<(), LayerError> {
        let table = layer.lut_table()?.ok_or_else(|| not_a_lut(layer))?;
        if self.input_shape.is_empty() {
            self.set_input_shape(&table.input_shape)?;
        }
        self.set_lut_table(&table)
    }

    fn set_lut_table(&mut self, table: &LutTable) -> Result<(), LayerError> {
        if table.n != self.n
            || table.input_node_size() != node_size(&self.input_shape)
            || table.output_node_size() != self.output_node_size()
        {
            return Err(LayerError::InvalidParameter(format!(
                "BinaryLut ({} -> {} nodes, N={}) cannot import a layer of {} -> {} nodes, N={}",
                node_size(&self.input_shape),
                self.output_node_size(),
                self.n,
                table.input_node_size(),
                table.output_node_size(),
                table.n
            )));
        }
        self.input_table = table.connections.iter().map(|&c| c as u32).collect();
        let size = table.table_size();
        self.lut = (0..self.output_node_size())
            .map(|node| (0..size).fold(0u64, |bits, p| bits | ((table.value(node, p) as u64) << p)))
            .collect();
        self.invalidate_device();
        Ok(())
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }

    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    pub fn output_node_size(&self) -> usize {
        node_size(&self.output_shape)
    }

    pub fn connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.input_table[output_node * self.n + input_index] as usize
    }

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
        self.invalidate_device();
        Ok(())
    }

    /// Table entry of `pattern` (bit `j` = input `j`).
    pub fn lut_value(&self, node: usize, pattern: usize) -> bool {
        (self.lut[node] >> pattern) & 1 == 1
    }

    pub fn set_lut_value(&mut self, node: usize, pattern: usize, value: bool) {
        let bit = 1u64 << pattern;
        if value {
            self.lut[node] |= bit;
        } else {
            self.lut[node] &= !bit;
        }
        self.invalidate_device();
    }

    fn invalidate_device(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.device = None;
        }
    }

    fn object_name(&self) -> String {
        format!(
            "BinaryLut{}_{}_fp32",
            self.n,
            object::binary_type_name(self.bit_dtype)
        )
    }

    /// Ver4 keeps the table as `[node][units]` int32 words of 32 entries.
    fn table_units(&self) -> usize {
        (1usize << self.n).div_ceil(32)
    }
}

fn not_a_lut(layer: &dyn Layer) -> LayerError {
    LayerError::InvalidParameter(format!("{} is not a LUT layer", layer.name()))
}

impl Layer for BinaryLut {
    fn clear(&mut self) {
        self.saved_frames.clear();
    }

    fn input_shape(&self) -> Vec<usize> {
        BinaryLut::input_shape(self).to_vec()
    }

    fn output_shape(&self) -> Vec<usize> {
        BinaryLut::output_shape(self).to_vec()
    }

    fn name(&self) -> &'static str {
        "BinaryLut"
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
            let mask = if self.n == 6 {
                u64::MAX
            } else {
                (1u64 << (1 << self.n)) - 1
            };
            self.lut = (0..self.output_node_size())
                .map(|_| rng.next_u64() & mask)
                .collect();
            self.invalidate_device();
        }
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        if train {
            self.saved_frames.push(frames);
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            use super::device::{DeviceArray, upload_table};
            if self.device.is_none() {
                self.device = Some((
                    upload_table(&self.input_table)?,
                    DeviceArray::from_slice(&self.lut)?,
                ));
            }
            let (table, lut) = self.device.as_ref().expect("uploaded");
            let output =
                super::device::binary_device_buffer(frames, &self.output_shape, self.bit_dtype)?;
            let (x, x_stride, x_bit) = input.binary_device_ptr()?;
            let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_binary_lut_forward(
                    x,
                    x_stride as u64,
                    x_bit as i32,
                    table.ptr()?,
                    n as i32,
                    lut.ptr()?,
                    y,
                    y_stride as u64,
                    y_bit as i32,
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let input = &f32_input(input)?;
        let output = FrameBuffer::new(frames, self.output_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for tile in tiles(range) {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            let lut = self.lut[node];
                            for frame in tile.clone() {
                                let mut pattern = 0;
                                for (j, &i) in inputs.iter().enumerate() {
                                    if x[i as usize * x_stride + frame] > 0.5 {
                                        pattern |= 1 << j;
                                    }
                                }
                                let value = ((lut >> pattern) & 1) as f32;
                                // SAFETY: each worker writes its own frame range.
                                unsafe { y.write(node * y_stride + frame, value) };
                            }
                        }
                    }
                });
            })
        })??;
        binary_output(output, self.bit_dtype)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = self.saved_frames.pop("BinaryLut")?;
        #[cfg(feature = "cuda")]
        if super::device::use_device(grad_output) {
            // A new buffer reads as zeros (it is cleared on first device use).
            return super::device::device_buffer(frames, &self.input_shape);
        }
        let _ = grad_output;
        zeroed(frames, &self.input_shape)
    }

    fn lut_table(&self) -> Result<Option<LutTable>, LayerError> {
        let size = 1usize << self.n;
        Ok(Some(LutTable {
            input_shape: self.input_shape.clone(),
            output_shape: self.output_shape.clone(),
            n: self.n,
            connections: self.input_table.iter().map(|&c| c as usize).collect(),
            table: (0..self.output_node_size())
                .flat_map(|node| (0..size).map(move |p| (node, p)))
                .map(|(node, p)| self.lut_value(node, p))
                .collect(),
        }))
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&self.object_name());
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.bool(true); // host_simd
        w.string(self.connection.name());
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        let nodes = self.output_node_size();
        let units = self.table_units();
        let mut words = vec![0i32; nodes * units];
        for (node, &lut) in self.lut.iter().enumerate() {
            for unit in 0..units {
                words[node * units + unit] = (lut >> (32 * unit)) as u32 as i32;
            }
        }
        w.tensor_i32(&[nodes, units], &words);
        let table: Vec<i32> = self.input_table.iter().map(|&c| c as i32).collect();
        w.tensor_i32(&[nodes, self.n], &table);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let n_prefix = format!("BinaryLut{}_", self.n);
        self.bit_dtype = object::parse_binary_name(&name, &n_prefix)?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        r.bool()?; // host_simd
        let connection = r.string()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        object::check_shape("BinaryLut output", &self.output_shape, &output_shape)?;
        let (_, words) = r.tensor_i32()?;
        let (_, table) = r.tensor_i32()?;
        let nodes = node_size(&output_shape);
        let units = self.table_units();
        if words.len() != nodes * units || table.len() != nodes * self.n {
            return Err(LayerError::InvalidParameter(
                "BinaryLut object: table size mismatch".into(),
            ));
        }
        self.connection = Connection::parse(&connection)?;
        self.output_shape = output_shape;
        self.input_shape = input_shape;
        self.input_table = table.iter().map(|&c| c as u32).collect();
        self.lut = (0..nodes)
            .map(|node| {
                (0..units).fold(0u64, |bits, unit| {
                    bits | ((words[node * units + unit] as u32 as u64) << (32 * unit))
                })
            })
            .collect();
        self.invalidate_device();
        Ok(())
    }
}
