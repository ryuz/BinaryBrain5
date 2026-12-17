// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `DifferentiableLut` (`DifferentiableLutN`).
//!
//! Each output node is an `n`-input LUT with `2^n` real-valued entries `W`.
//! Forward (BinaryBrain4 semantics):
//!
//! 1. inputs are mapped to probabilities: in binary mode
//!    `x = 0.5 ± unbinarize_bias` (`x > 0.5` selects `+`), otherwise
//!    `x = clamp(x, 0, 1)`;
//! 2. stochastic LUT: `y = Σ_k W[k] Π_j (bit_j(k) ? x_j : 1 - x_j)`;
//! 3. batch normalization `y = (y - mean) * rstd * gamma + beta`
//!    (batch statistics when training, running statistics otherwise);
//! 4. binary mode: `y > 0.5 ? 1 : 0`, otherwise hard-tanh to `[0, 1]`.
//!
//! Backward uses the hard-tanh derivative (gradient is cut where the
//! normalized value is outside `(0, 1)`), the batch normalization backward
//! and the stochastic LUT backward, exactly as BinaryBrain4.
//!
//! In binary mode the inputs of a node can only take `2^n` patterns, so the
//! LUT output, its input derivatives and the parameter derivatives depend only
//! on the pattern. They are computed once per node and pattern, which makes
//! the per-frame work a table lookup.

use super::ForwardStack;
use super::object::{self, ObjectReader, ObjectWriter};
use super::parallel::{SharedMut, for_frame_ranges, for_item_ranges, tiles};
use super::random::Rng;
use super::{
    Connection, Layer, LayerError, LutTable, binary_output, f32_input, node_size, require_binary,
    require_f32,
};
use crate::tensor::{DType, FrameBuffer};

pub struct DifferentiableLut {
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    n: usize,
    connection: Connection,
    batch_norm: bool,
    binary_mode: bool,
    /// BinaryBrain4 `lut_binarize`: the LUT tables are used as
    /// `W > 0.5 ? 1 : 0` (the parameters themselves stay real).
    lut_binarize: bool,
    momentum: f32,
    gamma: f32,
    beta: f32,
    unbinarize_bias: f32,
    seed: u64,
    bit_dtype: bool,
    /// BinaryBrain4 `parameter_lock`: no parameters for the optimizer, and
    /// the backward uses the running statistics.
    parameter_lock: bool,
    input_table: Vec<u32>,
    w: Vec<f32>,
    dw: Vec<f32>,
    mean: Vec<f32>,
    rstd: Vec<f32>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    clamp_pending: bool,
    /// What each training forward keeps for its backward.
    saved: ForwardStack<Saved>,
    #[cfg(feature = "cuda")]
    device_table: Option<super::device::DeviceArray>,
    /// Reverse connection table for the gather form of the input gradient:
    /// `offsets[input_nodes + 1]` then the `node * 8 + i` entries of every
    /// input in ascending order (the host's accumulation order).
    #[cfg(feature = "cuda")]
    device_reverse: Option<super::device::DeviceArray>,
    /// Binary mode on the GPU: parameters and statistics live on the device
    /// (the host copies are stale while this is set).
    #[cfg(feature = "cuda")]
    device: Option<DeviceState>,
}

/// Device resident state of a binary mode layer running on the GPU.
#[cfg(feature = "cuda")]
struct DeviceState {
    w: super::device::DeviceArray,
    dw: super::device::DeviceArray,
    running_mean: super::device::DeviceArray,
    running_var: super::device::DeviceArray,
    mean: super::device::DeviceArray,
    rstd: super::device::DeviceArray,
    /// `[node][64]` LUT output, output bit and backward mask of every pattern.
    table: super::device::DeviceArray,
    bits: super::device::DeviceArray,
    mask: super::device::DeviceArray,
}

/// What a training forward keeps for its backward pass.
struct Saved {
    input: FrameBuffer,
    /// Binary mode: input patterns.
    patterns: Option<SavedPatterns>,
    /// Binary mode on the host: per node and pattern LUT outputs (W does not
    /// change before the matching backward).
    table: Option<Vec<f32>>,
    /// Real mode on the GPU: LUT outputs before the batch normalization.
    raw: Option<FrameBuffer>,
    /// Batch normalization: the batch statistics of this forward (the layer
    /// keeps only the latest ones, BinaryBrain4 `m_mean` / `m_rstd`).
    stats: Option<SavedStats>,
}

impl Saved {
    fn new(input: FrameBuffer) -> Self {
        Self {
            input,
            patterns: None,
            table: None,
            raw: None,
            stats: None,
        }
    }
}

/// Batch statistics kept for the backward pass.
enum SavedStats {
    Host {
        mean: Vec<f32>,
        rstd: Vec<f32>,
    },
    /// Boxed: three device arrays are much larger than the host variant.
    #[cfg(feature = "cuda")]
    Device(Box<DeviceStats>),
}

#[cfg(feature = "cuda")]
struct DeviceStats {
    mean: super::device::DeviceArray,
    rstd: super::device::DeviceArray,
    mask: super::device::DeviceArray,
}

/// Input patterns kept from the training forward for the backward pass.
enum SavedPatterns {
    Host(Vec<u8>),
    #[cfg(feature = "cuda")]
    Device(super::device::DeviceArray),
}

impl DifferentiableLut {
    /// Creates a 6-input LUT layer with BinaryBrain4's Python defaults:
    /// random connection, batch normalization, binary output,
    /// `momentum = 0.9` (the fixed BinaryBrain4; it was `0.0` before),
    /// `gamma = 0.3`, `beta = 0.5`, `seed = 1`.
    pub fn new(output_shape: Vec<usize>) -> Result<Self, LayerError> {
        if output_shape.is_empty() || output_shape.contains(&0) {
            return Err(LayerError::InvalidParameter(
                "DifferentiableLut output shape must be non-empty".into(),
            ));
        }
        Ok(Self {
            output_shape,
            input_shape: Vec::new(),
            n: 6,
            connection: Connection::Random,
            batch_norm: true,
            binary_mode: true,
            lut_binarize: false,
            parameter_lock: false,
            momentum: 0.9,
            gamma: 0.3,
            beta: 0.5,
            unbinarize_bias: 0.25,
            seed: 1,
            bit_dtype: false,
            input_table: Vec::new(),
            w: Vec::new(),
            dw: Vec::new(),
            mean: Vec::new(),
            rstd: Vec::new(),
            running_mean: Vec::new(),
            running_var: Vec::new(),
            clamp_pending: false,
            saved: ForwardStack::default(),
            #[cfg(feature = "cuda")]
            device: None,
            #[cfg(feature = "cuda")]
            device_table: None,
            #[cfg(feature = "cuda")]
            device_reverse: None,
        })
    }

    /// Number of LUT inputs (2..=6).
    pub fn with_n(mut self, n: usize) -> Result<Self, LayerError> {
        if !(2..=6).contains(&n) {
            return Err(LayerError::InvalidParameter("N must be in 2..=6".into()));
        }
        self.n = n;
        Ok(self)
    }

    pub fn with_connection(mut self, connection: Connection) -> Self {
        self.connection = connection;
        self
    }

    pub fn with_batch_norm(mut self, batch_norm: bool) -> Self {
        self.batch_norm = batch_norm;
        self
    }

    /// BinaryBrain4 `lut_binarize`: use the LUT tables as `W > 0.5 ? 1 : 0`.
    pub fn with_lut_binarize(mut self, lut_binarize: bool) -> Self {
        self.lut_binarize = lut_binarize;
        self
    }

    /// The LUT tables as the forward and the input gradient use them
    /// (binarized with `lut_binarize`).
    fn lut_weights(&self) -> std::borrow::Cow<'_, [f32]> {
        if self.lut_binarize {
            self.w
                .iter()
                .map(|&v| if v > 0.5 { 1.0 } else { 0.0 })
                .collect::<Vec<f32>>()
                .into()
        } else {
            self.w.as_slice().into()
        }
    }

    /// Binary mode (BinaryBrain4 `binarize`): binarized inputs and outputs.
    pub fn with_binarize(mut self, binarize: bool) -> Self {
        self.binary_mode = binarize;
        self
    }

    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// The batch normalization scale (BinaryBrain4 `get_gamma`).
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// The batch normalization shift (BinaryBrain4 `get_beta`).
    pub fn beta(&self) -> f32 {
        self.beta
    }

    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }

    pub fn with_beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// BinaryBrain4 data type of the binary signal (`BIT` when `true`,
    /// `FP32` otherwise). It selects the object name used in
    /// serialization (`DifferentiableLut6_bit_fp32` / `..._fp32_fp32`).
    pub fn with_bit_dtype(mut self, bit: bool) -> Self {
        self.bit_dtype = bit;
        self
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

    fn table_size(&self) -> usize {
        1 << self.n
    }

    /// LUT entries, `[output_node][2^n]` (read back from the GPU when the
    /// layer runs there).
    pub fn w(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.w.to_vec(self.w.len());
        }
        Ok(self.w.clone())
    }

    pub fn set_w(&mut self, w: &[f32]) -> Result<(), LayerError> {
        self.pull_to_host()?;
        if w.len() != self.w.len() {
            return Err(LayerError::ShapeMismatch {
                expected: vec![self.w.len()],
                actual: vec![w.len()],
            });
        }
        self.w.copy_from_slice(w);
        // Backward recomputes the pattern table from the new W, as BinaryBrain4.
        for saved in self.saved.iter_mut() {
            saved.table = None;
        }
        Ok(())
    }

    /// Accumulated gradients of [`Self::w`].
    pub fn dw(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.dw.to_vec(self.dw.len());
        }
        Ok(self.dw.clone())
    }

    /// Input node of `(output_node, input_index)`.
    pub fn connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.input_table[output_node * self.n + input_index] as usize
    }

    pub fn set_connection_index(
        &mut self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> Result<(), LayerError> {
        let input_size = node_size(&self.input_shape);
        if output_node >= self.output_node_size()
            || input_index >= self.n
            || input_node >= input_size
        {
            return Err(LayerError::InvalidParameter(
                "connection index out of range".into(),
            ));
        }
        self.input_table[output_node * self.n + input_index] = input_node as u32;
        #[cfg(feature = "cuda")]
        {
            self.device_table = None;
            self.device_reverse = None;
        }
        Ok(())
    }

    pub fn running_mean(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.running_mean.to_vec(self.running_mean.len());
        }
        Ok(self.running_mean.clone())
    }

    pub fn running_var(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.running_var.to_vec(self.running_var.len());
        }
        Ok(self.running_var.clone())
    }

    /// With `parameter_lock`, BinaryBrain4's backward replaces the batch
    /// statistics by `mean = running_mean`,
    /// `rstd = 1 / sqrt(running_var + 1e-7)` (the backward mask included).
    fn use_running_stats_for_backward(&mut self) -> Result<(), LayerError> {
        let nodes = self.output_node_size();
        #[cfg(feature = "cuda")]
        if let Some(device) = &mut self.device {
            use super::device::DeviceArray;
            let mean: Vec<f32> = device.running_mean.to_vec(nodes)?;
            let var: Vec<f32> = device.running_var.to_vec(nodes)?;
            let rstd: Vec<f32> = var.iter().map(|v| 1.0 / (v + 1.0e-7).sqrt()).collect();
            let table: Vec<f32> = device.table.to_vec(nodes * 64)?;
            let size = 1usize << self.n;
            let mut mask = vec![1u8; nodes * 64];
            for node in 0..nodes {
                for p in 0..size {
                    let t =
                        (table[node * 64 + p] - mean[node]) * rstd[node] * self.gamma + self.beta;
                    mask[node * 64 + p] = u8::from(t > 0.0 && t < 1.0);
                }
            }
            device.mean = DeviceArray::from_slice(&mean)?;
            device.rstd = DeviceArray::from_slice(&rstd)?;
            device.mask = DeviceArray::from_slice(&mask)?;
            return Ok(());
        }
        self.mean = self.running_mean.clone();
        self.rstd = self
            .running_var
            .iter()
            .map(|v| 1.0 / (v + 1.0e-7).sqrt())
            .collect();
        let _ = nodes;
        Ok(())
    }

    /// Moves the device resident state back to the host (no-op without it).
    fn pull_to_host(&mut self) -> Result<(), LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = self.device.take() {
            let nodes = self.output_node_size();
            self.w = device.w.to_vec(self.w.len())?;
            self.dw = device.dw.to_vec(self.dw.len())?;
            self.running_mean = device.running_mean.to_vec(nodes)?;
            self.running_var = device.running_var.to_vec(nodes)?;
            self.mean = device.mean.to_vec(nodes)?;
            self.rstd = device.rstd.to_vec(nodes)?;
            // A pending backward runs on the host: it recomputes the patterns
            // and LUT outputs, and takes the batch statistics to the host.
            for saved in self.saved.iter_mut() {
                if matches!(saved.patterns, Some(SavedPatterns::Device(_))) {
                    saved.patterns = None;
                }
                saved.raw = None;
                if let Some(SavedStats::Device(stats)) = &saved.stats {
                    let host = SavedStats::Host {
                        mean: stats.mean.to_vec(nodes)?,
                        rstd: stats.rstd.to_vec(nodes)?,
                    };
                    saved.stats = Some(host);
                }
            }
        }
        Ok(())
    }

    /// The batch statistics of the forward just run, for its backward.
    fn batch_stats_snapshot(&self) -> Result<SavedStats, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return Ok(SavedStats::Device(Box::new(DeviceStats {
                mean: device.mean.clone_device()?,
                rstd: device.rstd.clone_device()?,
                mask: device.mask.clone_device()?,
            })));
        }
        Ok(SavedStats::Host {
            mean: self.mean.clone(),
            rstd: self.rstd.clone(),
        })
    }

    /// Puts back the batch statistics of the forward being differentiated.
    fn restore_batch_stats(&mut self, stats: SavedStats) {
        match stats {
            SavedStats::Host { mean, rstd } => {
                self.mean = mean;
                self.rstd = rstd;
            }
            #[cfg(feature = "cuda")]
            SavedStats::Device(stats) => {
                if let Some(device) = &mut self.device {
                    let DeviceStats { mean, rstd, mask } = *stats;
                    device.mean = mean;
                    device.rstd = rstd;
                    device.mask = mask;
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn ensure_device(&mut self) -> Result<(), LayerError> {
        use super::device::DeviceArray;
        if self.device.is_none() {
            let nodes = self.output_node_size();
            self.device = Some(DeviceState {
                w: DeviceArray::from_slice(&self.w)?,
                dw: DeviceArray::from_slice(&self.dw)?,
                running_mean: DeviceArray::from_slice(&self.running_mean)?,
                running_var: DeviceArray::from_slice(&self.running_var)?,
                mean: DeviceArray::from_slice(&self.mean)?,
                rstd: DeviceArray::from_slice(&self.rstd)?,
                table: DeviceArray::new(nodes * 64 * 4)?,
                bits: DeviceArray::new(nodes * 64 * 4)?,
                mask: DeviceArray::new(nodes * 64)?,
            });
        }
        Ok(())
    }

    pub fn set_running_stats(&mut self, mean: &[f32], var: &[f32]) -> Result<(), LayerError> {
        self.pull_to_host()?;
        if mean.len() != self.running_mean.len() || var.len() != self.running_var.len() {
            return Err(LayerError::ShapeMismatch {
                expected: vec![self.running_mean.len()],
                actual: vec![mean.len(), var.len()],
            });
        }
        self.running_mean.copy_from_slice(mean);
        self.running_var.copy_from_slice(var);
        Ok(())
    }

    fn ensure_input_shape(&mut self, input: &FrameBuffer) -> Result<(), LayerError> {
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        Ok(())
    }

    fn clamp_if_pending(&mut self) {
        #[cfg(feature = "cuda")]
        if self.device.is_some() {
            // Clamped by the device forward kernel.
            return;
        }
        if self.clamp_pending {
            for value in &mut self.w {
                *value = value.clamp(0.0, 1.0);
            }
            self.clamp_pending = false;
        }
    }

    /// Input probability of a binary input (`0.5 ± unbinarize_bias`).
    fn binary_levels(&self) -> (f32, f32) {
        (0.5 - self.unbinarize_bias, 0.5 + self.unbinarize_bias)
    }

    /// Per node and pattern LUT output `[node][pattern]`.
    ///
    /// The products are evaluated in BinaryBrain4's CUDA operation order
    /// (`StochasticLut<6>::NodeForward`: `(W[k] * (x5x4 * x3x2)) * x1x0`,
    /// accumulated in `k` order); for other `N` the generic order
    /// `W[k] * x0 * x1 * ...` is used.
    fn pattern_outputs(&self) -> Vec<f32> {
        let n = self.n;
        let size = self.table_size();
        let (lo, hi) = self.binary_levels();
        let nodes = self.output_node_size();
        let f = |pattern: usize, k: usize, j: usize| {
            let x = if (pattern >> j) & 1 == 1 { hi } else { lo };
            if (k >> j) & 1 == 1 { x } else { 1.0 - x }
        };
        // The factors depend only on (k, pattern), not on the node: for N = 6
        // y = sum_k (W[k] * a[k][p]) * b[k][p] with a = x5x4 * x3x2 and
        // b = x1x0, which is exactly BinaryBrain4's operation order. The
        // inner loop over patterns vectorizes.
        let mut a = vec![1.0f32; size * size];
        let mut b = vec![1.0f32; size * size];
        for k in 0..size {
            for pattern in 0..size {
                let index = k * size + pattern;
                if n == 6 {
                    let x0 = f(pattern, k, 1) * f(pattern, k, 0);
                    let x1 = f(pattern, k, 3) * f(pattern, k, 2);
                    let x2 = f(pattern, k, 5) * f(pattern, k, 4);
                    a[index] = x2 * x1;
                    b[index] = x0;
                }
            }
        }
        let mut table = vec![0.0f32; nodes * size];
        let out = SharedMut(table.as_mut_ptr());
        let w_all = &*self.lut_weights();
        let (a, b) = (&a, &b);
        for_item_ranges(nodes, |range| {
            let mut acc = [0.0f32; 64];
            for node in range {
                let w = &w_all[node * size..(node + 1) * size];
                acc[..size].fill(0.0);
                if n == 6 {
                    for (k, &weight) in w.iter().enumerate() {
                        let (ak, bk) = (&a[k * size..(k + 1) * size], &b[k * size..(k + 1) * size]);
                        for p in 0..size {
                            acc[p] += (weight * ak[p]) * bk[p];
                        }
                    }
                } else {
                    // Generic order: W[k] * x0 * x1 * ...
                    for (k, &weight) in w.iter().enumerate() {
                        for (p, value) in acc.iter_mut().take(size).enumerate() {
                            let mut term = weight;
                            for j in 0..n {
                                term *= f(p, k, j);
                            }
                            *value += term;
                        }
                    }
                }
                for (p, &value) in acc.iter().take(size).enumerate() {
                    // SAFETY: each worker writes its own nodes.
                    unsafe { out.write(node * size + p, value) };
                }
            }
        });
        table
    }

    /// Input pattern (`bit j` = input `j` is 1) of every node and frame,
    /// laid out `[node][frame]`.
    fn compute_patterns(&self, input: &FrameBuffer) -> Result<Vec<u8>, LayerError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        let mut patterns = vec![0u8; nodes * frames];
        let out = SharedMut(patterns.as_mut_ptr());
        let input = &f32_input(input)?;
        input.with_f32_host(|x, stride| {
            for_frame_ranges(frames, |range| {
                for tile in tiles(range) {
                    for node in 0..nodes {
                        let mut rows = [0usize; 6];
                        for (j, row) in rows.iter_mut().take(n).enumerate() {
                            *row = self.input_table[node * n + j] as usize * stride;
                        }
                        for frame in tile.clone() {
                            let mut pattern = 0u8;
                            for (j, &row) in rows.iter().take(n).enumerate() {
                                // SAFETY: row + frame < node_size * stride.
                                let value = unsafe { *x.get_unchecked(row + frame) };
                                pattern |= ((value > 0.5) as u8) << j;
                            }
                            // SAFETY: each worker writes its own frame range.
                            unsafe { out.write(node * frames + frame, pattern) };
                        }
                    }
                }
            });
        })?;
        Ok(patterns)
    }

    /// Per node and pattern frame counts `[node][pattern]`.
    fn pattern_counts(&self, patterns: &[u8], frames: usize) -> Vec<u64> {
        let nodes = self.output_node_size();
        let size = self.table_size();
        let mut counts = vec![0u64; nodes * size];
        let out = SharedMut(counts.as_mut_ptr());
        for_item_ranges(nodes, |range| {
            for node in range {
                let mut local = [0u64; 64];
                for &pattern in &patterns[node * frames..(node + 1) * frames] {
                    local[pattern as usize] += 1;
                }
                for (pattern, &count) in local.iter().take(size).enumerate() {
                    // SAFETY: each worker writes its own nodes.
                    unsafe { out.write(node * size + pattern, count) };
                }
            }
        });
        counts
    }

    /// Binary-mode output bit of every node and pattern; updates the batch
    /// statistics when training.
    fn output_bits(
        &mut self,
        table: &[f32],
        counts: Option<&[u64]>,
        frames: usize,
        train: bool,
    ) -> Vec<f32> {
        let nodes = self.output_node_size();
        let size = self.table_size();
        let mut out_bits = vec![0.0f32; nodes * size];
        if !self.batch_norm {
            for (bit, &y) in out_bits.iter_mut().zip(table) {
                *bit = if y > 0.5 { 1.0 } else { 0.0 };
            }
            return out_bits;
        }
        if train {
            let counts = counts.expect("training forward computes pattern counts");
            for node in 0..nodes {
                let (mut s1, mut s2) = (0.0f64, 0.0f64);
                for pattern in 0..size {
                    let count = counts[node * size + pattern] as f64;
                    let y = table[node * size + pattern] as f64;
                    s1 += count * y;
                    s2 += count * y * y;
                }
                let (mean, var) = batch_stats(s1, s2, frames);
                self.mean[node] = mean;
                self.rstd[node] = 1.0 / var.sqrt();
                self.running_mean[node] =
                    self.running_mean[node] * self.momentum + mean * (1.0 - self.momentum);
                self.running_var[node] =
                    self.running_var[node] * self.momentum + var * (1.0 - self.momentum);
            }
        }
        for node in 0..nodes {
            let (mean, rstd) = if train {
                (self.mean[node], self.rstd[node])
            } else {
                (
                    self.running_mean[node],
                    inference_rstd(self.running_var[node]),
                )
            };
            for pattern in 0..size {
                let mut y = table[node * size + pattern];
                y = (y - mean) * rstd;
                y = y * self.gamma + self.beta;
                out_bits[node * size + pattern] = if y > 0.5 { 1.0 } else { 0.0 };
            }
        }
        out_bits
    }

    fn forward_binary(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            return self.forward_binary_device(input, train);
        }
        let input = &f32_input(input)?;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let table = self.pattern_outputs();
        let patterns = self.compute_patterns(input)?;
        let counts = (train && self.batch_norm).then(|| self.pattern_counts(&patterns, frames));
        let out_bits = self.output_bits(&table, counts.as_deref(), frames, train);

        let output = FrameBuffer::new(frames, self.output_shape.clone(), DType::F32, true)?;
        output.with_f32_host_mut(true, |y, y_stride| {
            let y = SharedMut(y.as_mut_ptr());
            for_item_ranges(nodes, |range| {
                for node in range {
                    let bits = &out_bits[node * size..(node + 1) * size];
                    let row = &patterns[node * frames..(node + 1) * frames];
                    for (frame, &pattern) in row.iter().enumerate() {
                        // SAFETY: each worker writes its own nodes.
                        unsafe { y.write(node * y_stride + frame, bits[pattern as usize]) };
                    }
                }
            });
        })?;
        if train && let Some(saved) = self.saved.top_mut() {
            saved.patterns = Some(SavedPatterns::Host(patterns));
            saved.table = Some(table);
        }
        binary_output(output, self.bit_dtype)
    }

    #[cfg(feature = "cuda")]
    fn forward_binary_device(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::{DeviceArray, check};
        use crate::cuda::kernels::lut as k;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        self.ensure_device()?;
        let input_table = self.device_table()?;
        let patterns = DeviceArray::new(nodes * frames)?;
        let (x, x_stride, x_bit) = input.binary_device_ptr()?;
        check(unsafe {
            k::bb5_lut_patterns(
                x,
                x_stride as u64,
                x_bit as i32,
                input_table,
                self.n as i32,
                patterns.mut_ptr()?,
                nodes as u64,
                frames as u64,
            )
        })?;
        let counts = if train && self.batch_norm {
            let counts = DeviceArray::new(nodes * 64 * 4)?;
            check(unsafe {
                k::bb5_lut_pattern_counts(
                    patterns.ptr()?,
                    nodes as u64,
                    frames as u64,
                    counts.mut_ptr()?,
                )
            })?;
            Some(counts)
        } else {
            None
        };
        let clamp = std::mem::take(&mut self.clamp_pending);
        let (lo, hi) = self.binary_levels();
        let device = self.device.as_ref().expect("device state");
        check(unsafe {
            k::bb5_lut_node_forward(
                device.w.mut_ptr_keep()?,
                match &counts {
                    Some(counts) => counts.ptr()?,
                    None => std::ptr::null(),
                },
                device.table.mut_ptr_keep()?,
                device.mean.mut_ptr_keep()?,
                device.rstd.mut_ptr_keep()?,
                device.running_mean.mut_ptr_keep()?,
                device.running_var.mut_ptr_keep()?,
                device.bits.mut_ptr_keep()?,
                device.mask.mut_ptr_keep()?,
                nodes as u64,
                self.n as i32,
                i32::from(self.batch_norm),
                i32::from(train),
                i32::from(clamp),
                lo,
                hi,
                self.momentum,
                self.gamma,
                self.beta,
                frames as u64,
                i32::from(self.lut_binarize),
            )
        })?;
        // BIT output for `bin_dtype=BIT`; the levels are then 0 / 1.
        let output =
            super::device::binary_device_buffer(frames, &self.output_shape, self.bit_dtype)?;
        let (y, y_stride, y_bit) = output.binary_device_mut_ptr(true)?;
        check(unsafe {
            k::bb5_lut_lookup(
                patterns.ptr()?,
                device.bits.ptr()?,
                y,
                y_stride as u64,
                y_bit as i32,
                nodes as u64,
                frames as u64,
            )
        })?;
        if train && let Some(saved) = self.saved.top_mut() {
            saved.patterns = Some(SavedPatterns::Device(patterns));
        }
        Ok(output)
    }

    #[cfg(feature = "cuda")]
    fn device_table(&mut self) -> Result<*const i32, LayerError> {
        if self.device_table.is_none() {
            self.device_table = Some(super::device::upload_table(&self.input_table)?);
        }
        self.device_table.as_ref().expect("uploaded").ptr()
    }

    #[cfg(feature = "cuda")]
    fn device_reverse(&mut self) -> Result<*const i32, LayerError> {
        if self.device_reverse.is_none() {
            let inputs = node_size(&self.input_shape);
            let mut offsets = vec![0i32; inputs + 1];
            for &input in &self.input_table {
                offsets[input as usize + 1] += 1;
            }
            for i in 0..inputs {
                offsets[i + 1] += offsets[i];
            }
            let mut next: Vec<i32> = offsets[..inputs].to_vec();
            let mut values = offsets.clone();
            values.resize(inputs + 1 + self.input_table.len(), 0);
            // Entries are `node * 8 + i` (n <= 6), in ascending order.
            for (k, &input) in self.input_table.iter().enumerate() {
                let slot = &mut next[input as usize];
                values[inputs + 1 + *slot as usize] = ((k / self.n) * 8 + k % self.n) as i32;
                *slot += 1;
            }
            self.device_reverse = Some(super::device::DeviceArray::from_slice(&values)?);
        }
        self.device_reverse.as_ref().expect("uploaded").ptr()
    }

    /// Host side of the binary backward: from the per pattern frame counts
    /// and masked gradient sums, accumulates dW and returns the per pattern
    /// input gradient terms `(scale, offset, mask, coefficients)`.
    fn binary_backward_terms(
        &mut self,
        table: &[f32],
        counts: &[u64],
        sums: &[f64],
        frames: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let (lo, hi) = self.binary_levels();

        // Per pattern: dy_lut = scale * dy_masked + offset[pattern].
        let mut scale = vec![1.0f32; nodes];
        let mut offset = vec![0.0f32; nodes * size];
        if self.batch_norm {
            let reciprocal_frames = 1.0 / frames as f32;
            for node in 0..nodes {
                let (mean, rstd) = (self.mean[node], self.rstd[node]);
                let (mut dstd, mut dmeanx) = (0.0f64, 0.0f64);
                for pattern in 0..size {
                    let s = sums[node * size + pattern];
                    let xc = (table[node * size + pattern] - mean) as f64;
                    dstd -= self.gamma as f64 * s * xc * (rstd * rstd) as f64;
                    dmeanx -= self.gamma as f64 * s * rstd as f64;
                }
                let dvar = (dstd * rstd as f64) as f32;
                let dmean = (dmeanx as f32 - mean * dvar) * reciprocal_frames;
                scale[node] = self.gamma * rstd;
                for pattern in 0..size {
                    offset[node * size + pattern] =
                        dmean + table[node * size + pattern] * dvar * reciprocal_frames;
                }
            }
        }

        // dW (transposed multilinear transform of the per pattern gradient)
        // and dLUT/dx_i per pattern (multilinear derivative transform).
        let mut coefficients = vec![0.0f32; nodes * size * n];
        let coefficients_out = SharedMut(coefficients.as_mut_ptr());
        let dw_out = SharedMut(self.dw.as_mut_ptr());
        let lut_weights = self.lut_weights().into_owned();
        let w_all = &lut_weights;
        let (scale_ref, offset_ref) = (&scale, &offset);
        for_item_ranges(nodes, |range| {
            let mut g = [0.0f64; 64];
            let mut work = [0.0f32; 64];
            for node in range {
                for pattern in 0..size {
                    let index = node * size + pattern;
                    g[pattern] = scale_ref[node] as f64 * sums[index]
                        + counts[index] as f64 * offset_ref[index] as f64;
                }
                transpose_transform(&mut g[..size], n, lo as f64, hi as f64);
                for (k, &value) in g.iter().take(size).enumerate() {
                    // SAFETY: each worker updates its own nodes.
                    unsafe { dw_out.add(node * size + k, value as f32) };
                }
                let w = &w_all[node * size..(node + 1) * size];
                for i in 0..n {
                    work[..size].copy_from_slice(w);
                    derivative_transform(&mut work[..size], n, i, lo, hi);
                    for (pattern, &value) in work.iter().take(size).enumerate() {
                        // SAFETY: each worker writes its own nodes.
                        unsafe { coefficients_out.write((node * size + pattern) * n + i, value) };
                    }
                }
            }
        });
        (scale, offset, coefficients)
    }

    fn backward_binary(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
        patterns: Option<SavedPatterns>,
        table: Option<Vec<f32>>,
    ) -> Result<FrameBuffer, LayerError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        #[cfg(feature = "cuda")]
        let patterns = match patterns {
            Some(SavedPatterns::Device(patterns)) => {
                return self.backward_binary_device(patterns, grad_output, frames);
            }
            patterns => patterns,
        };
        let table = match table {
            Some(table) if table.len() == nodes * size => table,
            _ => self.pattern_outputs(),
        };

        // Hard-tanh mask of every node and pattern.
        let mut mask = vec![true; nodes * size];
        if self.batch_norm {
            for node in 0..nodes {
                for pattern in 0..size {
                    let t = (table[node * size + pattern] - self.mean[node])
                        * self.rstd[node]
                        * self.gamma
                        + self.beta;
                    mask[node * size + pattern] = t > 0.0 && t < 1.0;
                }
            }
        }

        let patterns = match patterns {
            Some(SavedPatterns::Host(patterns)) if patterns.len() == nodes * frames => patterns,
            _ => self.compute_patterns(input)?,
        };

        // Pass 1: per node and pattern, the frame count and the sum of the
        // masked output gradients.
        let mut counts = vec![0u64; nodes * size];
        let mut sums = vec![0.0f64; nodes * size];
        grad_output.with_f32_host(|dy, dy_stride| {
            let (counts_out, sums_out) =
                (SharedMut(counts.as_mut_ptr()), SharedMut(sums.as_mut_ptr()));
            for_item_ranges(nodes, |range| {
                for node in range {
                    let mut local_counts = [0u64; 64];
                    let mut local_sums = [0.0f64; 64];
                    let row = &patterns[node * frames..(node + 1) * frames];
                    let dy_row = &dy[node * dy_stride..node * dy_stride + frames];
                    let node_mask = &mask[node * size..(node + 1) * size];
                    for (&pattern, &g) in row.iter().zip(dy_row) {
                        let pattern = pattern as usize;
                        local_counts[pattern] += 1;
                        if node_mask[pattern] {
                            local_sums[pattern] += g as f64;
                        }
                    }
                    for pattern in 0..size {
                        // SAFETY: each worker writes its own nodes.
                        unsafe {
                            counts_out.write(node * size + pattern, local_counts[pattern]);
                            sums_out.write(node * size + pattern, local_sums[pattern]);
                        }
                    }
                }
            });
        })?;

        let (scale, offset, coefficients) =
            self.binary_backward_terms(&table, &counts, &sums, frames);

        // Pass 2: input gradients.
        let grad_input = zeroed(frames, &self.input_shape)?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                let dx = SharedMut(dx.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for tile in tiles(range) {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            for frame in tile.clone() {
                                let pattern = patterns[node * frames + frame] as usize;
                                let index = node * size + pattern;
                                let mut g = offset[index];
                                if mask[index] {
                                    g += scale[node] * dy[node * dy_stride + frame];
                                }
                                if g == 0.0 {
                                    continue;
                                }
                                for (i, &input) in inputs.iter().enumerate() {
                                    // SAFETY: each worker writes its own frame range.
                                    unsafe {
                                        dx.add(
                                            input as usize * dx_stride + frame,
                                            g * coefficients[index * n + i],
                                        )
                                    };
                                }
                            }
                        }
                    }
                });
            })
        })??;
        Ok(grad_input)
    }

    #[cfg(feature = "cuda")]
    fn backward_binary_device(
        &mut self,
        patterns: super::device::DeviceArray,
        grad_output: &FrameBuffer,
        frames: usize,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::{DeviceArray, check};
        use crate::cuda::kernels::lut as k;
        let n = self.n;
        let nodes = self.output_node_size();
        let (lo, hi) = self.binary_levels();
        let device = self
            .device
            .as_ref()
            .ok_or(LayerError::NoForwardState("DifferentiableLut"))?;
        let (dy, dy_stride) = grad_output.f32_device_ptr()?;
        let counts = DeviceArray::new(nodes * 64 * 4)?;
        let sums = DeviceArray::new(nodes * 64 * 4)?;
        check(unsafe {
            k::bb5_lut_pattern_counts(
                patterns.ptr()?,
                nodes as u64,
                frames as u64,
                counts.mut_ptr()?,
            )
        })?;
        check(unsafe {
            k::bb5_lut_grad_sums(
                patterns.ptr()?,
                device.mask.ptr()?,
                dy,
                dy_stride as u64,
                nodes as u64,
                frames as u64,
                sums.mut_ptr()?,
            )
        })?;
        let scale = DeviceArray::new(nodes * 4)?;
        let offset = DeviceArray::new(nodes * 64 * 4)?;
        let coefficients = DeviceArray::new(nodes * 64 * n * 4)?;
        check(unsafe {
            k::bb5_lut_node_backward(
                device.w.ptr()?,
                device.table.ptr()?,
                device.mean.ptr()?,
                device.rstd.ptr()?,
                counts.ptr()?,
                sums.ptr()?,
                device.dw.mut_ptr_keep()?,
                scale.mut_ptr()?,
                offset.mut_ptr()?,
                coefficients.mut_ptr()?,
                nodes as u64,
                n as i32,
                i32::from(self.batch_norm),
                lo,
                hi,
                self.gamma,
                frames as u64,
                i32::from(self.lut_binarize),
            )
        })?;
        let reverse = self.device_reverse()?;
        let device = self
            .device
            .as_ref()
            .ok_or(LayerError::NoForwardState("DifferentiableLut"))?;
        let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
        let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
        check(unsafe {
            k::bb5_lut_backward_input(
                patterns.ptr()?,
                dy,
                dy_stride as u64,
                reverse,
                n as i32,
                scale.ptr()?,
                offset.ptr()?,
                device.mask.ptr()?,
                coefficients.ptr()?,
                dx,
                dx_stride as u64,
                node_size(&self.input_shape) as u64,
                nodes as u64,
                frames as u64,
            )
        })?;
        Ok(grad_input)
    }

    /// Generic (non binary mode) LUT output of every node and frame.
    fn lut_outputs(&self, input: &FrameBuffer) -> Result<Vec<f32>, LayerError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let mut outputs = vec![0.0f32; nodes * frames];
        let w_all = &*self.lut_weights();
        input.with_f32_host(|x, stride| {
            let out = SharedMut(outputs.as_mut_ptr());
            for_frame_ranges(frames, |range| {
                let mut xv = [0.0f32; 6];
                for node in 0..nodes {
                    let w = &w_all[node * size..(node + 1) * size];
                    let inputs = &self.input_table[node * n..(node + 1) * n];
                    for frame in range.clone() {
                        for (j, &input) in inputs.iter().enumerate() {
                            xv[j] = x[input as usize * stride + frame].clamp(0.0, 1.0);
                        }
                        let y = stochastic_lut(&xv[..n], w);
                        // SAFETY: each worker writes its own frame range.
                        unsafe { out.write(node * frames + frame, y) };
                    }
                }
            });
        })?;
        Ok(outputs)
    }

    fn forward_real(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            return self.forward_real_device(input, train);
        }
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        let outputs = self.lut_outputs(input)?;
        if self.batch_norm && train {
            for node in 0..nodes {
                let values = &outputs[node * frames..(node + 1) * frames];
                let s1: f64 = values.iter().map(|&v| v as f64).sum();
                let s2: f64 = values.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let (mean, var) = batch_stats(s1, s2, frames);
                self.mean[node] = mean;
                self.rstd[node] = 1.0 / var.sqrt();
                self.running_mean[node] =
                    self.running_mean[node] * self.momentum + mean * (1.0 - self.momentum);
                self.running_var[node] =
                    self.running_var[node] * self.momentum + var * (1.0 - self.momentum);
            }
        }
        let output = FrameBuffer::new(frames, self.output_shape.clone(), DType::F32, true)?;
        output.with_f32_host_mut(true, |y, stride| {
            for node in 0..nodes {
                let (mean, rstd) = if !self.batch_norm {
                    (0.0, 1.0)
                } else if train {
                    (self.mean[node], self.rstd[node])
                } else {
                    (
                        self.running_mean[node],
                        inference_rstd(self.running_var[node]),
                    )
                };
                for frame in 0..frames {
                    let mut v = outputs[node * frames + frame];
                    if self.batch_norm {
                        v = (v - mean) * rstd;
                        v = v * self.gamma + self.beta;
                    }
                    y[node * stride + frame] = v.clamp(0.0, 1.0);
                }
            }
        })?;
        Ok(output)
    }

    /// Real mode on the GPU (`bb5_stochastic_lut_forward`).
    #[cfg(feature = "cuda")]
    fn forward_real_device(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::check;
        use crate::cuda::kernels::lut as k;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        self.ensure_device()?;
        let input_table = self.device_table()?;
        let clamp = std::mem::take(&mut self.clamp_pending);
        let device = self.device.as_ref().expect("device state");
        if clamp {
            check(unsafe { k::bb5_clamp_unit(device.w.mut_ptr_keep()?, self.w.len() as u64) })?;
        }
        let raw = super::device::device_buffer(frames, &self.output_shape)?;
        let output = super::device::device_buffer(frames, &self.output_shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (r, r_stride) = raw.f32_device_mut_ptr(true)?;
        let (y, y_stride) = output.f32_device_mut_ptr(true)?;
        check(unsafe {
            k::bb5_stochastic_lut_forward(
                x,
                x_stride as u64,
                input_table,
                device.w.ptr()?,
                r,
                r_stride as u64,
                y,
                y_stride as u64,
                device.mean.mut_ptr_keep()?,
                device.rstd.mut_ptr_keep()?,
                device.running_mean.mut_ptr_keep()?,
                device.running_var.mut_ptr_keep()?,
                nodes as u64,
                self.n as i32,
                i32::from(self.lut_binarize),
                i32::from(self.batch_norm),
                i32::from(train),
                self.momentum,
                self.gamma,
                self.beta,
                frames as u64,
            )
        })?;
        if train && let Some(saved) = self.saved.top_mut() {
            saved.raw = Some(raw);
        }
        Ok(output)
    }

    /// Real mode backward on the GPU (`bb5_stochastic_lut_backward`).
    #[cfg(feature = "cuda")]
    fn backward_real_device(
        &mut self,
        input: &FrameBuffer,
        raw: FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::check;
        use crate::cuda::kernels::lut as k;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        let input_table = self.device_table()?;
        let device = self.device.as_ref().expect("device state");
        let grad_input = super::device::device_buffer(frames, &self.input_shape)?;
        let dyl = super::device::device_buffer(frames, &self.output_shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (r, r_stride) = raw.f32_device_ptr()?;
        let (dy, dy_stride) = grad_output.f32_device_ptr()?;
        let (l, l_stride) = dyl.f32_device_mut_ptr(true)?;
        let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
        check(unsafe {
            k::bb5_stochastic_lut_backward(
                x,
                x_stride as u64,
                input_table,
                device.w.ptr()?,
                r,
                r_stride as u64,
                dy,
                dy_stride as u64,
                l,
                l_stride as u64,
                device.mean.ptr()?,
                device.rstd.ptr()?,
                device.dw.mut_ptr_keep()?,
                dx,
                dx_stride as u64,
                node_size(&self.input_shape) as u64,
                nodes as u64,
                self.n as i32,
                i32::from(self.lut_binarize),
                i32::from(self.batch_norm),
                self.gamma,
                self.beta,
                frames as u64,
            )
        })?;
        Ok(grad_input)
    }

    fn backward_real(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] raw: Option<FrameBuffer>,
    ) -> Result<FrameBuffer, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(raw) = raw
            && self.device.is_some()
        {
            return self.backward_real_device(input, raw, grad_output);
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let outputs = self.lut_outputs(input)?;
        let grad_input = zeroed(frames, &self.input_shape)?;
        let x_values = input_values(input)?;
        let dy_values = input_values(grad_output)?;
        let reciprocal_frames = 1.0 / frames as f32;
        let lut_weights = self.lut_weights().into_owned();
        grad_input.with_f32_host_mut(false, |dx, dx_stride| {
            for node in 0..nodes {
                let values = &outputs[node * frames..(node + 1) * frames];
                let dy = &dy_values[node * frames..(node + 1) * frames];
                let mut dyl = vec![0.0f32; frames];
                if self.batch_norm {
                    let (mean, rstd) = (self.mean[node], self.rstd[node]);
                    let (mut dstd, mut dmeanx) = (0.0f32, 0.0f32);
                    let masked: Vec<f32> = values
                        .iter()
                        .zip(dy)
                        .map(|(&v, &g)| {
                            let t = (v - mean) * rstd * self.gamma + self.beta;
                            if t <= 0.0 || t >= 1.0 { 0.0 } else { g }
                        })
                        .collect();
                    for (&v, &g) in values.iter().zip(&masked) {
                        let dxn = self.gamma * g;
                        dstd += -(dxn * (v - mean) * rstd * rstd);
                        dmeanx += -(dxn * rstd);
                    }
                    let dvar = dstd * rstd;
                    let dmean = (dmeanx - mean * dvar) * reciprocal_frames;
                    for frame in 0..frames {
                        dyl[frame] = masked[frame] * self.gamma * rstd
                            + dmean
                            + values[frame] * dvar * reciprocal_frames;
                    }
                } else {
                    dyl.copy_from_slice(dy);
                }
                let w = &lut_weights[node * size..(node + 1) * size];
                let dw = &mut self.dw[node * size..(node + 1) * size];
                let inputs = &self.input_table[node * n..(node + 1) * n];
                let mut xv = [0.0f32; 6];
                let mut dxv = [0.0f32; 6];
                for frame in 0..frames {
                    for (j, &input) in inputs.iter().enumerate() {
                        xv[j] = x_values[input as usize * frames + frame].clamp(0.0, 1.0);
                    }
                    stochastic_lut_backward(&xv[..n], &mut dxv[..n], dyl[frame], w, dw);
                    for (j, &input) in inputs.iter().enumerate() {
                        dx[input as usize * dx_stride + frame] += dxv[j];
                    }
                }
            }
        })?;
        Ok(grad_input)
    }
}

impl Layer for DifferentiableLut {
    fn clear(&mut self) {
        self.saved.clear();
    }

    fn input_shape(&self) -> Vec<usize> {
        DifferentiableLut::input_shape(self).to_vec()
    }

    fn output_shape(&self) -> Vec<usize> {
        DifferentiableLut::output_shape(self).to_vec()
    }

    fn info_text(&self) -> String {
        format!(
            " binary : {} batch_norm : {}",
            u8::from(self.binary_mode),
            u8::from(self.batch_norm)
        )
    }

    fn name(&self) -> &'static str {
        "DifferentiableLut"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if self.input_shape.as_slice() == input_shape {
            return Ok(self.output_shape.clone());
        }
        let input_size = node_size(input_shape);
        if input_size == 0 {
            return Err(LayerError::InvalidParameter(
                "input shape must be non-empty".into(),
            ));
        }
        let nodes = self.output_node_size();
        let size = self.table_size();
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
            self.device_reverse = None;
            self.device = None;
        }
        self.w = (0..nodes * size)
            .map(|_| rng.normal(0.5, 0.01) as f32)
            .collect();
        self.dw = vec![0.0; nodes * size];
        self.mean = vec![0.0; nodes];
        self.rstd = vec![1.0; nodes];
        self.running_mean = vec![0.0; nodes];
        self.running_var = vec![1.0; nodes];
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        // Binary mode reads F32 or BIT input directly; real mode needs F32.
        let converted;
        let input = if self.binary_mode {
            require_binary(input)?;
            input
        } else {
            converted = f32_input(input)?;
            &converted
        };
        self.ensure_input_shape(input)?;
        #[cfg(feature = "cuda")]
        if !super::device::use_device(input) {
            self.pull_to_host()?;
        }
        self.clamp_if_pending();
        if train {
            self.saved.push(Saved::new(input.clone()));
        }
        let output = if self.binary_mode {
            self.forward_binary(input, train)
        } else {
            self.forward_real(input, train)
        };
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                if train {
                    self.saved.pop_last();
                }
                return Err(error);
            }
        };
        if train && self.batch_norm {
            let stats = self.batch_stats_snapshot()?;
            if let Some(saved) = self.saved.top_mut() {
                saved.stats = Some(stats);
            }
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let saved = self.saved.pop("DifferentiableLut")?;
        let input = saved.input;
        require_f32(grad_output)?;
        if grad_output.frame_size() != input.frame_size()
            || grad_output.node_size() != self.output_node_size()
        {
            return Err(LayerError::ShapeMismatch {
                expected: vec![input.frame_size(), self.output_node_size()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        // BinaryBrain4 clamps the parameters at the next forward pass.
        self.clamp_pending = true;
        if let Some(stats) = saved.stats {
            self.restore_batch_stats(stats);
        }
        if self.parameter_lock && self.batch_norm {
            self.use_running_stats_for_backward()?;
        }
        if self.binary_mode {
            self.backward_binary(&input, grad_output, saved.patterns, saved.table)
        } else {
            self.backward_real(&input, grad_output, saved.raw)
        }
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(super::Parameter<'_>)) {
        if self.parameter_lock {
            return;
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            if let (Ok(value), Ok(grad)) = (device.w.mut_ptr_keep(), device.dw.mut_ptr_keep()) {
                visitor(super::Parameter::Device {
                    value,
                    grad,
                    len: self.w.len(),
                });
            }
            return;
        }
        visitor(super::Parameter::Host {
            value: &mut self.w,
            grad: &mut self.dw,
        });
    }

    /// BinaryBrain4 `DifferentiableLutN::CommandProc`.
    fn command(&mut self, args: &[&str]) {
        super::parameter_lock_command(args, &mut self.parameter_lock);
        match args {
            // BinaryBrain4 ignores `binary` for BIT layers.
            ["binary", value] if !self.bit_dtype => {
                if let Some(value) = super::eval_bool(value) {
                    self.binary_mode = value;
                }
            }
            ["lut_binarize", value] => {
                if let Some(value) = super::eval_bool(value) {
                    self.lut_binarize = value;
                }
            }
            ["batch_norm", value] => {
                if let Some(value) = super::eval_bool(value) {
                    self.batch_norm = value;
                }
            }
            ["momentum", value] => {
                if let Ok(value) = value.parse() {
                    self.momentum = value;
                }
            }
            _ => {}
        }
    }

    /// BinaryBrain4 `SparseModel::GetLutTable`: every input pattern is passed
    /// through `DifferentiableLutN::ForwardNode` (inference with the running
    /// statistics, `rstd = 1 / sqrt(running_var + 1e-7)`, products
    /// in the order `W[i] * x0 * x1 * ...`) and the output is `>= 0.5`.
    fn lut_table(&self) -> Result<Option<LutTable>, LayerError> {
        if self.input_shape.is_empty() {
            return Err(LayerError::InvalidParameter(
                "DifferentiableLut: set the input shape before reading the LUT table".into(),
            ));
        }
        let n = self.n;
        let size = self.table_size();
        let nodes = self.output_node_size();
        let mut w = self.w()?;
        if self.clamp_pending {
            for value in &mut w {
                *value = value.clamp(0.0, 1.0);
            }
        }
        if self.lut_binarize {
            for value in &mut w {
                *value = if *value > 0.5 { 1.0 } else { 0.0 };
            }
        }
        let mean = self.running_mean()?;
        let var = self.running_var()?;
        let mut table = Vec::with_capacity(nodes * size);
        for node in 0..nodes {
            let weights = &w[node * size..(node + 1) * size];
            let rstd = inference_rstd(var[node]);
            for pattern in 0..size {
                let mut x = [0.0f32; 6];
                for (j, value) in x.iter_mut().enumerate().take(n) {
                    let bit = ((pattern >> j) & 1) as f32;
                    *value = if self.binary_mode {
                        0.5 + if bit > 0.5 {
                            self.unbinarize_bias
                        } else {
                            -self.unbinarize_bias
                        }
                    } else {
                        bit.clamp(0.0, 1.0)
                    };
                }
                let mut y = 0.0f32;
                for (i, &weight) in weights.iter().enumerate() {
                    let mut term = weight;
                    for (j, &xj) in x.iter().enumerate().take(n) {
                        term *= if (i >> j) & 1 == 1 { xj } else { 1.0 - xj };
                    }
                    y += term;
                }
                if self.batch_norm {
                    y = (y - mean[node]) * rstd;
                    y = y * self.gamma + self.beta;
                }
                y = if self.binary_mode {
                    if y > 0.5 { 1.0 } else { 0.0 }
                } else {
                    y.clamp(0.0, 1.0)
                };
                table.push(y >= 0.5);
            }
        }
        Ok(Some(LutTable {
            input_shape: self.input_shape.clone(),
            output_shape: self.output_shape.clone(),
            n,
            connections: self.input_table.iter().map(|&c| c as usize).collect(),
            table,
        }))
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        let n = self.n;
        w.header(&format!(
            "DifferentiableLut{n}_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.bool(self.lut_binarize);
        w.bool(self.binary_mode);
        w.bool(self.batch_norm);
        w.bool(self.clamp_pending);
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        // FixedSizeConnectionTable
        let nodes = self.output_node_size();
        w.header(&format!("FixedSizeConnectionTable{n}_int32"));
        w.i64(1);
        w.i64(1);
        w.i64(0);
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        let table: Vec<i32> = self.input_table.iter().map(|&c| c as i32).collect();
        w.tensor_i32(&[nodes, n], &table);
        w.tensor_any_f32(&[nodes, self.table_size()], &self.w()?);
        w.f32(self.unbinarize_bias);
        w.f32(self.momentum);
        w.f32(self.gamma);
        w.f32(self.beta);
        w.tensor_f32(&self.output_shape, &self.running_mean()?);
        w.tensor_f32(&self.output_shape, &self.running_var()?);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        let bit = object::parse_binary_name(&name, &format!("DifferentiableLut{}_", self.n))?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let lut_binarize = r.bool()?;
        let binary_mode = r.bool()?;
        let batch_norm = r.bool()?;
        let clamp_pending = r.bool()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        object::check_shape(
            "DifferentiableLut output",
            &self.output_shape,
            &output_shape,
        )?;
        r.expect_header(&[&format!("FixedSizeConnectionTable{}_int32", self.n)])?;
        r.version(&[1])?;
        r.version(&[1])?;
        r.version(&[0])?;
        r.indices()?;
        r.indices()?;
        let (_, table) = r.tensor_i32()?;
        let (_, w) = r.tensor_any_f32()?;
        let unbinarize_bias = r.f32()?;
        let momentum = r.f32()?;
        let gamma = r.f32()?;
        let beta = r.f32()?;
        let (_, running_mean) = r.tensor_f32()?;
        let (_, running_var) = r.tensor_f32()?;
        let nodes = node_size(&output_shape);
        if table.len() != nodes * self.n
            || w.len() != nodes * self.table_size()
            || running_mean.len() != nodes
            || running_var.len() != nodes
        {
            return Err(LayerError::InvalidParameter(
                "DifferentiableLut object: parameter size mismatch".into(),
            ));
        }
        // Allocate the state for the input shape, then overwrite it.
        self.output_shape = output_shape;
        self.input_shape.clear();
        self.set_input_shape(&input_shape)?;
        self.bit_dtype = bit;
        self.lut_binarize = lut_binarize;
        self.binary_mode = binary_mode;
        self.batch_norm = batch_norm;
        self.clamp_pending = clamp_pending;
        self.unbinarize_bias = unbinarize_bias;
        self.momentum = momentum;
        self.gamma = gamma;
        self.beta = beta;
        self.input_table = table.iter().map(|&c| c as u32).collect();
        self.w = w;
        self.running_mean = running_mean;
        self.running_var = running_var;
        self.saved.clear();
        Ok(())
    }
}

/// Batch mean and variance in BinaryBrain4's float operation order.
///
/// The sums are taken in `f64` (BinaryBrain4 uses Kahan-compensated `f32`
/// sums, which give the correctly rounded `f32` sum in practice), then
/// `rstd` of the inference (and of the LUT table): `1 / sqrt(running_var + 1e-7)`
/// (the fixed BinaryBrain4; it added no epsilon on the host and in
/// `ForwardNode`, and `1 / (sqrt(var) + 1e-7)` in CUDA).
#[inline]
pub(crate) fn inference_rstd(running_var: f32) -> f32 {
    1.0 / (running_var + 1.0e-7).sqrt()
}

/// `mean = sum * (1 / frames)` and `var = max(1e-5, sum2 * (1 / frames) - mean^2)`
/// are evaluated in `f32`. Following the rounding exactly matters: when all
/// frames of a node produce the same LUT output, `y - mean` is a rounding
/// residue whose sign decides the binarized output.
fn batch_stats(s1: f64, s2: f64, frames: usize) -> (f32, f32) {
    let reciprocal = 1.0f32 / frames as f32;
    let mean = s1 as f32 * reciprocal;
    let var = (s2 as f32 * reciprocal - mean * mean).max(1.0e-5);
    (mean, var)
}

/// `Σ_k W[k] Π_j (bit_j(k) ? x_j : 1 - x_j)`.
fn stochastic_lut(x: &[f32], w: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (k, &weight) in w.iter().enumerate() {
        let mut value = weight;
        for (j, &xj) in x.iter().enumerate() {
            value *= if (k >> j) & 1 == 1 { xj } else { 1.0 - xj };
        }
        acc += value;
    }
    acc
}

/// BinaryBrain4 `StochasticOperation_Lut_Backward`.
fn stochastic_lut_backward(x: &[f32], dx: &mut [f32], dy: f32, w: &[f32], dw: &mut [f32]) {
    for (k, dw_k) in dw.iter_mut().enumerate() {
        let mut value = dy;
        for (j, &xj) in x.iter().enumerate() {
            value *= if (k >> j) & 1 == 1 { xj } else { 1.0 - xj };
        }
        *dw_k += value;
    }
    for i in 0..x.len() {
        let mut d = 0.0f32;
        for (k, &weight) in w.iter().enumerate() {
            let mut value = if (k >> i) & 1 == 1 { weight } else { -weight };
            for (j, &xj) in x.iter().enumerate() {
                if j != i {
                    value *= if (k >> j) & 1 == 1 { xj } else { 1.0 - xj };
                }
            }
            d += value;
        }
        dx[i] = d * dy;
    }
}

pub(crate) fn zeroed(frames: usize, shape: &[usize]) -> Result<FrameBuffer, LayerError> {
    let buffer = FrameBuffer::new(frames, shape.to_vec(), DType::F32, true)?;
    buffer.with_f32_host_mut(true, |values, _| values.fill(0.0))?;
    Ok(buffer)
}

/// Copies an F32 frame buffer to a dense `[node][frame]` vector.
fn input_values(buffer: &FrameBuffer) -> Result<Vec<f32>, LayerError> {
    let frames = buffer.frame_size();
    let nodes = buffer.node_size();
    Ok(buffer.with_f32_host(|values, stride| {
        let mut dense = Vec::with_capacity(nodes * frames);
        for node in 0..nodes {
            dense.extend_from_slice(&values[node * stride..node * stride + frames]);
        }
        dense
    })?)
}

/// Multilinear evaluation transform transposed: turns per pattern values
/// `g[pattern]` into `Σ_pattern g[pattern] Π_j (bit_j(k) ? x_j : 1 - x_j)`
/// for every table entry `k`, where `x_j = bit_j(pattern) ? hi : lo`.
fn transpose_transform(values: &mut [f64], n: usize, lo: f64, hi: f64) {
    for j in 0..n {
        let half = 1 << j;
        for base in (0..values.len()).step_by(2 * half) {
            for t in base..base + half {
                let (a, b) = (values[t], values[t + half]);
                values[t] = (1.0 - lo) * a + (1.0 - hi) * b;
                values[t + half] = lo * a + hi * b;
            }
        }
    }
}

/// Turns the table `w[k]` into `∂y/∂x_i` at every binary pattern, where
/// `y(x) = Σ_k w[k] Π_j (bit_j(k) ? x_j : 1 - x_j)` and
/// `x_j = bit_j(pattern) ? hi : lo`.
fn derivative_transform(values: &mut [f32], n: usize, i: usize, lo: f32, hi: f32) {
    for j in 0..n {
        let half = 1 << j;
        for base in (0..values.len()).step_by(2 * half) {
            for t in base..base + half {
                let (a, b) = (values[t], values[t + half]);
                if j == i {
                    let d = b - a;
                    values[t] = d;
                    values[t + half] = d;
                } else {
                    values[t] = (1.0 - lo) * a + lo * b;
                    values[t + half] = (1.0 - hi) * a + hi * b;
                }
            }
        }
    }
}

#[cfg(test)]
mod pattern_table_tests {
    use super::*;

    /// The vectorized pattern table is bit-identical to BinaryBrain4's CUDA
    /// operation order `(W[k] * (x5x4 * x3x2)) * x1x0`, accumulated in `k`.
    #[test]
    fn pattern_outputs_match_binarybrain4_operation_order() {
        let mut layer = DifferentiableLut::new(vec![37]).unwrap();
        layer.set_input_shape(&[50]).unwrap();
        let mut rng = Rng::new(3);
        let w: Vec<f32> = (0..37 * 64).map(|_| rng.next_f64() as f32).collect();
        layer.set_w(&w).unwrap();
        let table = layer.pattern_outputs();
        let (lo, hi) = layer.binary_levels();
        for node in 0..37 {
            for pattern in 0..64 {
                let x = |j: usize| if (pattern >> j) & 1 == 1 { hi } else { lo };
                let f = |k: usize, j: usize| if (k >> j) & 1 == 1 { x(j) } else { 1.0 - x(j) };
                let mut acc = 0.0f32;
                for k in 0..64 {
                    let x0 = f(k, 1) * f(k, 0);
                    let x1 = f(k, 3) * f(k, 2);
                    let x2 = f(k, 5) * f(k, 4);
                    acc += w[node * 64 + k] * (x2 * x1) * x0;
                }
                assert_eq!(table[node * 64 + pattern].to_bits(), acc.to_bits());
            }
        }
    }
}
