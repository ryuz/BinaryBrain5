//! BinaryBrain4 compatible `AverageLut`.
//!
//! Each output node takes `n` inputs. With binarization (default) the output
//! is the majority vote of the binary inputs: `1` when more inputs are `1`
//! than `0` (ties give `0`), as BinaryBrain4's `BIT` implementation.
//! Without binarization the output is the mean of the inputs.
//! Backward passes `dy / n` to every input.

use super::differentiable_lut::zeroed;
use super::parallel::{SharedMut, for_frame_ranges, tiles};
use super::random::Rng;
use super::{Connection, Layer, LutError, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

pub struct AverageLut {
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    n: usize,
    connection: Connection,
    binarize: bool,
    seed: u64,
    input_table: Vec<u32>,
    saved_frames: Option<usize>,
}

impl AverageLut {
    /// 6-input average LUT with serial connection and binary output
    /// (BinaryBrain4 defaults).
    pub fn new(output_shape: Vec<usize>) -> Result<Self, LutError> {
        if output_shape.is_empty() || output_shape.contains(&0) {
            return Err(LutError::InvalidParameter(
                "AverageLut output shape must be non-empty".into(),
            ));
        }
        Ok(Self {
            output_shape,
            input_shape: Vec::new(),
            n: 6,
            connection: Connection::Serial,
            binarize: true,
            seed: 1,
            input_table: Vec::new(),
            saved_frames: None,
        })
    }

    pub fn with_n(mut self, n: usize) -> Result<Self, LutError> {
        if n == 0 {
            return Err(LutError::InvalidParameter("N must be nonzero".into()));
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

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn output_node_size(&self) -> usize {
        node_size(&self.output_shape)
    }

    pub fn connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.input_table[output_node * self.n + input_index] as usize
    }
}

impl Layer for AverageLut {
    fn name(&self) -> &'static str {
        "AverageLut"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LutError> {
        if self.input_shape.as_slice() != input_shape {
            let input_size = node_size(input_shape);
            if input_size == 0 {
                return Err(LutError::InvalidParameter(
                    "input shape must be non-empty".into(),
                ));
            }
            let mut rng = Rng::new(self.seed);
            self.input_shape = input_shape.to_vec();
            self.input_table =
                self.connection
                    .build(input_size, self.output_node_size(), self.n, rng.next_u64());
        }
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LutError> {
        require_f32(input)?;
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let frames = input.frame_size();
        let output = FrameBuffer::new(frames, self.output_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                let y = SharedMut(y.as_mut_ptr());
                for_frame_ranges(frames, |range| {
                    for tile in tiles(range) {
                        for node in 0..nodes {
                            let inputs = &self.input_table[node * n..(node + 1) * n];
                            for frame in tile.clone() {
                                let value = if self.binarize {
                                    let ones = inputs
                                        .iter()
                                        .filter(|&&i| x[i as usize * x_stride + frame] > 0.5)
                                        .count();
                                    if 2 * ones > n { 1.0 } else { 0.0 }
                                } else {
                                    inputs
                                        .iter()
                                        .map(|&i| x[i as usize * x_stride + frame])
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
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LutError> {
        let frames = self
            .saved_frames
            .take()
            .ok_or(LutError::NoForwardState("AverageLut"))?;
        require_f32(grad_output)?;
        if grad_output.frame_size() != frames || grad_output.node_size() != self.output_node_size()
        {
            return Err(LutError::ShapeMismatch {
                expected: vec![frames, self.output_node_size()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        let n = self.n;
        let nodes = self.output_node_size();
        let scale = 1.0 / n as f32;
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
}
