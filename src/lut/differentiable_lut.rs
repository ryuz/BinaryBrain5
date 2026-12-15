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

use super::parallel::{SharedMut, for_frame_ranges, for_item_ranges, tiles};
use super::random::Rng;
use super::{Connection, Layer, LutError, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct DifferentiableLut {
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    n: usize,
    connection: Connection,
    batch_norm: bool,
    binary_mode: bool,
    momentum: f32,
    gamma: f32,
    beta: f32,
    unbinarize_bias: f32,
    seed: u64,
    input_table: Vec<u32>,
    w: Vec<f32>,
    dw: Vec<f32>,
    mean: Vec<f32>,
    rstd: Vec<f32>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    clamp_pending: bool,
    saved_input: Option<FrameBuffer>,
    /// Binary mode: input patterns of the last training forward.
    saved_patterns: Option<Vec<u8>>,
}

impl DifferentiableLut {
    /// Creates a 6-input LUT layer with BinaryBrain4's Python defaults:
    /// random connection, batch normalization, binary output,
    /// `momentum = 0.0`, `gamma = 0.3`, `beta = 0.5`, `seed = 1`.
    pub fn new(output_shape: Vec<usize>) -> Result<Self, LutError> {
        if output_shape.is_empty() || output_shape.contains(&0) {
            return Err(LutError::InvalidParameter(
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
            momentum: 0.0,
            gamma: 0.3,
            beta: 0.5,
            unbinarize_bias: 0.25,
            seed: 1,
            input_table: Vec::new(),
            w: Vec::new(),
            dw: Vec::new(),
            mean: Vec::new(),
            rstd: Vec::new(),
            running_mean: Vec::new(),
            running_var: Vec::new(),
            clamp_pending: false,
            saved_input: None,
            saved_patterns: None,
        })
    }

    /// Number of LUT inputs (2..=6).
    pub fn with_n(mut self, n: usize) -> Result<Self, LutError> {
        if !(2..=6).contains(&n) {
            return Err(LutError::InvalidParameter("N must be in 2..=6".into()));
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

    /// Binary mode (BinaryBrain4 `binarize`): binarized inputs and outputs.
    pub fn with_binarize(mut self, binarize: bool) -> Self {
        self.binary_mode = binarize;
        self
    }

    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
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

    /// LUT entries, `[output_node][2^n]`.
    pub fn w(&self) -> &[f32] {
        &self.w
    }

    pub fn set_w(&mut self, w: &[f32]) -> Result<(), LutError> {
        if w.len() != self.w.len() {
            return Err(LutError::ShapeMismatch {
                expected: vec![self.w.len()],
                actual: vec![w.len()],
            });
        }
        self.w.copy_from_slice(w);
        Ok(())
    }

    /// Accumulated gradients of [`Self::w`].
    pub fn dw(&self) -> &[f32] {
        &self.dw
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
    ) -> Result<(), LutError> {
        let input_size = node_size(&self.input_shape);
        if output_node >= self.output_node_size()
            || input_index >= self.n
            || input_node >= input_size
        {
            return Err(LutError::InvalidParameter(
                "connection index out of range".into(),
            ));
        }
        self.input_table[output_node * self.n + input_index] = input_node as u32;
        Ok(())
    }

    pub fn running_mean(&self) -> &[f32] {
        &self.running_mean
    }

    pub fn running_var(&self) -> &[f32] {
        &self.running_var
    }

    pub fn set_running_stats(&mut self, mean: &[f32], var: &[f32]) -> Result<(), LutError> {
        if mean.len() != self.running_mean.len() || var.len() != self.running_var.len() {
            return Err(LutError::ShapeMismatch {
                expected: vec![self.running_mean.len()],
                actual: vec![mean.len(), var.len()],
            });
        }
        self.running_mean.copy_from_slice(mean);
        self.running_var.copy_from_slice(var);
        Ok(())
    }

    fn ensure_input_shape(&mut self, input: &FrameBuffer) -> Result<(), LutError> {
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        Ok(())
    }

    fn clamp_if_pending(&mut self) {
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

    /// Per node and pattern LUT output `[node][pattern]`, computed in
    /// BinaryBrain4's operation order.
    fn pattern_outputs(&self) -> Vec<f32> {
        let n = self.n;
        let size = self.table_size();
        let (lo, hi) = self.binary_levels();
        let nodes = self.output_node_size();
        let mut table = vec![0.0f32; nodes * size];
        for node in 0..nodes {
            let w = &self.w[node * size..(node + 1) * size];
            for pattern in 0..size {
                let mut acc = 0.0f32;
                for (k, &weight) in w.iter().enumerate() {
                    let mut value = weight;
                    for j in 0..n {
                        let x = if (pattern >> j) & 1 == 1 { hi } else { lo };
                        value *= if (k >> j) & 1 == 1 { x } else { 1.0 - x };
                    }
                    acc += value;
                }
                table[node * size + pattern] = acc;
            }
        }
        table
    }

    /// Input pattern (`bit j` = input `j` is 1) of every node and frame,
    /// laid out `[node][frame]`.
    fn compute_patterns(&self, input: &FrameBuffer) -> Result<Vec<u8>, LutError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        let mut patterns = vec![0u8; nodes * frames];
        let out = SharedMut(patterns.as_mut_ptr());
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

    fn forward_binary(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LutError> {
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let table = self.pattern_outputs();
        let patterns = self.compute_patterns(input)?;

        // Output bit of every node and pattern.
        let mut out_bits = vec![0.0f32; nodes * size];
        if self.batch_norm {
            if train {
                let counts = self.pattern_counts(&patterns, frames);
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
                    (self.running_mean[node], 1.0 / self.running_var[node].sqrt())
                };
                for pattern in 0..size {
                    let mut y = table[node * size + pattern];
                    y = (y - mean) * rstd;
                    y = y * self.gamma + self.beta;
                    out_bits[node * size + pattern] = if y > 0.5 { 1.0 } else { 0.0 };
                }
            }
        } else {
            for (bit, &y) in out_bits.iter_mut().zip(&table) {
                *bit = if y > 0.5 { 1.0 } else { 0.0 };
            }
        }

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
        if train {
            self.saved_patterns = Some(patterns);
        }
        Ok(output)
    }

    fn backward_binary(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, LutError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let table = self.pattern_outputs();
        let (lo, hi) = self.binary_levels();

        // Pass 1: per node and pattern, the frame count and the sum of the
        // (hard-tanh masked) output gradients.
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
        let patterns = match self.saved_patterns.take() {
            Some(patterns) if patterns.len() == nodes * frames => patterns,
            _ => self.compute_patterns(input)?,
        };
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

        // Per pattern: dy_lut = a * dy_masked + c[pattern].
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

        // dW and the input derivative coefficients per node and pattern.
        let mut coefficients = vec![0.0f32; nodes * size * n];
        for node in 0..nodes {
            let w = &self.w[node * size..(node + 1) * size];
            let dw = &mut self.dw[node * size..(node + 1) * size];
            for pattern in 0..size {
                let index = node * size + pattern;
                let x: Vec<f32> = (0..n)
                    .map(|j| if (pattern >> j) & 1 == 1 { hi } else { lo })
                    .collect();
                // Sum of dy_lut over the frames having this pattern.
                let g =
                    scale[node] as f64 * sums[index] + counts[index] as f64 * offset[index] as f64;
                if g != 0.0 {
                    for (k, dw_k) in dw.iter_mut().enumerate() {
                        let mut p = 1.0f32;
                        for (j, &xj) in x.iter().enumerate() {
                            p *= if (k >> j) & 1 == 1 { xj } else { 1.0 - xj };
                        }
                        *dw_k += (g * p as f64) as f32;
                    }
                }
                for i in 0..n {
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
                    coefficients[index * n + i] = d;
                }
            }
        }

        // Pass 2: input gradients.
        let grad_input = zeroed(frames, &self.input_shape)?;
        {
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
        }
        Ok(grad_input)
    }

    /// Generic (non binary mode) LUT output of every node and frame.
    fn lut_outputs(&self, input: &FrameBuffer) -> Result<Vec<f32>, LutError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let mut outputs = vec![0.0f32; nodes * frames];
        input.with_f32_host(|x, stride| {
            let out = SharedMut(outputs.as_mut_ptr());
            for_frame_ranges(frames, |range| {
                let mut xv = [0.0f32; 6];
                for node in 0..nodes {
                    let w = &self.w[node * size..(node + 1) * size];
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

    fn forward_real(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LutError> {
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
                    (self.running_mean[node], 1.0 / self.running_var[node].sqrt())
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

    fn backward_real(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, LutError> {
        let n = self.n;
        let nodes = self.output_node_size();
        let size = self.table_size();
        let frames = input.frame_size();
        let outputs = self.lut_outputs(input)?;
        let grad_input = zeroed(frames, &self.input_shape)?;
        let x_values = input_values(input)?;
        let dy_values = input_values(grad_output)?;
        let reciprocal_frames = 1.0 / frames as f32;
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
                let w = &self.w[node * size..(node + 1) * size];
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
    fn name(&self) -> &'static str {
        "DifferentiableLut"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LutError> {
        if self.input_shape.as_slice() == input_shape {
            return Ok(self.output_shape.clone());
        }
        let input_size = node_size(input_shape);
        if input_size == 0 {
            return Err(LutError::InvalidParameter(
                "input shape must be non-empty".into(),
            ));
        }
        let nodes = self.output_node_size();
        let size = self.table_size();
        let mut rng = Rng::new(self.seed);
        self.input_shape = input_shape.to_vec();
        self.input_table = self
            .connection
            .build(input_size, nodes, self.n, rng.next_u64());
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

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LutError> {
        require_f32(input)?;
        self.ensure_input_shape(input)?;
        self.clamp_if_pending();
        let output = if self.binary_mode {
            self.forward_binary(input, train)?
        } else {
            self.forward_real(input, train)?
        };
        if train {
            self.saved_input = Some(input.clone());
        }
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LutError> {
        let input = self
            .saved_input
            .take()
            .ok_or(LutError::NoForwardState("DifferentiableLut"))?;
        require_f32(grad_output)?;
        if grad_output.frame_size() != input.frame_size()
            || grad_output.node_size() != self.output_node_size()
        {
            return Err(LutError::ShapeMismatch {
                expected: vec![input.frame_size(), self.output_node_size()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        // BinaryBrain4 clamps the parameters at the next forward pass.
        self.clamp_pending = true;
        if self.binary_mode {
            self.backward_binary(&input, grad_output)
        } else {
            self.backward_real(&input, grad_output)
        }
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(&mut [f32], &mut [f32])) {
        visitor(&mut self.w, &mut self.dw);
    }
}

/// Batch mean and variance in BinaryBrain4's float operation order.
///
/// The sums are taken in `f64` (BinaryBrain4 uses Kahan-compensated `f32`
/// sums, which give the correctly rounded `f32` sum in practice), then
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

pub(crate) fn zeroed(frames: usize, shape: &[usize]) -> Result<FrameBuffer, LutError> {
    let buffer = FrameBuffer::new(frames, shape.to_vec(), DType::F32, true)?;
    buffer.with_f32_host_mut(true, |values, _| values.fill(0.0))?;
    Ok(buffer)
}

/// Copies an F32 frame buffer to a dense `[node][frame]` vector.
fn input_values(buffer: &FrameBuffer) -> Result<Vec<f32>, LutError> {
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
