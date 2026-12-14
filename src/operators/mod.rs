#[cfg(feature = "cuda")]
use crate::tensor::Tensor;
use crate::tensor::{DType, FrameBuffer, TensorError};
use std::fmt;

#[cfg(feature = "cuda")]
mod cuda_ops {
    #[link(name = "bb5_cuda_kernels", kind = "static")]
    unsafe extern "C" {
        fn bb5_lut_forward_f32(
            input: *const f32,
            input_stride: u64,
            input_nodes: u64,
            table: *const f32,
            table_size: u64,
            lut_input_size: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            outputs: u64,
            threshold: f32,
            seed: u64,
            random_connection: i32,
            binarize: i32,
        ) -> i32;
        fn bb5_lut_backward_f32(
            input: *const f32,
            input_stride: u64,
            input_nodes: u64,
            grad_output: *const f32,
            grad_stride: u64,
            grad_table: *mut f32,
            table_size: u64,
            lut_input_size: u64,
            grad_input: *mut f32,
            grad_input_stride: u64,
            frames: u64,
            outputs: u64,
            threshold: f32,
            seed: u64,
            random_connection: i32,
        ) -> i32;
    }

    pub fn forward(
        input: *const f32,
        input_stride: usize,
        input_nodes: usize,
        table: *const f32,
        table_size: usize,
        lut_input_size: usize,
        output: *mut f32,
        output_stride: usize,
        frames: usize,
        outputs: usize,
        threshold: f32,
        seed: u64,
        random_connection: bool,
        binarize: bool,
    ) -> i32 {
        unsafe {
            bb5_lut_forward_f32(
                input,
                input_stride as u64,
                input_nodes as u64,
                table,
                table_size as u64,
                lut_input_size as u64,
                output,
                output_stride as u64,
                frames as u64,
                outputs as u64,
                threshold,
                seed,
                random_connection as i32,
                binarize as i32,
            )
        }
    }

    pub fn backward(
        input: *const f32,
        input_stride: usize,
        input_nodes: usize,
        grad_output: *const f32,
        grad_stride: usize,
        grad_table: *mut f32,
        table_size: usize,
        lut_input_size: usize,
        grad_input: *mut f32,
        grad_input_stride: usize,
        frames: usize,
        outputs: usize,
        threshold: f32,
        seed: u64,
        random_connection: bool,
    ) -> i32 {
        unsafe {
            bb5_lut_backward_f32(
                input,
                input_stride as u64,
                input_nodes as u64,
                grad_output,
                grad_stride as u64,
                grad_table,
                table_size as u64,
                lut_input_size as u64,
                grad_input,
                grad_input_stride as u64,
                frames as u64,
                outputs as u64,
                threshold,
                seed,
                random_connection as i32,
            )
        }
    }
}

pub trait FrameBufferOperator {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError>;
    fn backward(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError>;
}

#[derive(Debug)]
pub enum OperatorError {
    Tensor(TensorError),
    InvalidParameter(String),
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}
impl fmt::Display for OperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::InvalidParameter(m) => write!(f, "{m}"),
            Self::ShapeMismatch { expected, actual } => write!(
                f,
                "operator shape mismatch: expected {expected:?}, got {actual:?}"
            ),
        }
    }
}
impl std::error::Error for OperatorError {}
impl From<TensorError> for OperatorError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

pub struct RealToBinary {
    threshold: f64,
    frame_modulation_size: usize,
}
impl RealToBinary {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            frame_modulation_size: 1,
        }
    }
    pub fn with_frame_modulation(threshold: f64, frame_modulation_size: usize) -> Self {
        assert!(frame_modulation_size > 0);
        Self {
            threshold,
            frame_modulation_size,
        }
    }
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    pub fn frame_modulation_size(&self) -> usize {
        self.frame_modulation_size
    }
}
impl Default for RealToBinary {
    fn default() -> Self {
        Self::new(0.0)
    }
}
impl FrameBufferOperator for RealToBinary {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        let mut values =
            Vec::with_capacity(input.frame_size() * self.frame_modulation_size * input.node_size());
        for frame in 0..input.frame_size() {
            for modulation in 0..self.frame_modulation_size {
                let threshold = if self.frame_modulation_size == 1 {
                    self.threshold
                } else {
                    (modulation + 1) as f64 / (self.frame_modulation_size + 1) as f64
                };
                for node in 0..input.node_size() {
                    let value = input.get(frame, node)?;
                    values.push(if value > threshold { 1.0 } else { 0.0 });
                }
            }
        }
        Ok(FrameBuffer::from_values(
            input.frame_size() * self.frame_modulation_size,
            input.node_shape().to_vec(),
            DType::F32,
            values,
            false,
        )?)
    }
    fn backward(
        &mut self,
        _input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError> {
        if grad_output.frame_size() % self.frame_modulation_size != 0 {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![grad_output.frame_size() / self.frame_modulation_size],
                actual: vec![grad_output.frame_size()],
            });
        }
        let input_frames = grad_output.frame_size() / self.frame_modulation_size;
        let mut values = vec![0.0; input_frames * grad_output.node_size()];
        for frame in 0..input_frames {
            for modulation in 0..self.frame_modulation_size {
                for node in 0..grad_output.node_size() {
                    values[frame * grad_output.node_size() + node] +=
                        grad_output.get(frame * self.frame_modulation_size + modulation, node)?;
                }
            }
        }
        Ok(FrameBuffer::from_values(
            input_frames,
            grad_output.node_shape().to_vec(),
            DType::F32,
            values,
            true,
        )?)
    }
}

pub struct BinaryToReal {
    negative: f64,
    positive: f64,
    frame_integration_size: usize,
}
impl BinaryToReal {
    pub fn new(negative: f64, positive: f64) -> Self {
        Self {
            negative,
            positive,
            frame_integration_size: 1,
        }
    }
    pub fn with_frame_integration(
        negative: f64,
        positive: f64,
        frame_integration_size: usize,
    ) -> Self {
        assert!(frame_integration_size > 0);
        Self {
            negative,
            positive,
            frame_integration_size,
        }
    }
    pub fn negative(&self) -> f64 {
        self.negative
    }
    pub fn positive(&self) -> f64 {
        self.positive
    }
    pub fn frame_integration_size(&self) -> usize {
        self.frame_integration_size
    }
}
impl Default for BinaryToReal {
    fn default() -> Self {
        Self::new(0.0, 1.0)
    }
}
impl FrameBufferOperator for BinaryToReal {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        if input.frame_size() % self.frame_integration_size != 0 {
            return Err(OperatorError::InvalidParameter(
                "input frame count must be divisible by frame_integration_size".into(),
            ));
        }
        let output_frames = input.frame_size() / self.frame_integration_size;
        let mut values = vec![0.0; output_frames * input.node_size()];
        for frame in 0..output_frames {
            for node in 0..input.node_size() {
                let mut sum = 0.0;
                for modulation in 0..self.frame_integration_size {
                    sum += if input.get(frame * self.frame_integration_size + modulation, node)?
                        > 0.0
                    {
                        self.positive
                    } else {
                        self.negative
                    };
                }
                values[frame * input.node_size() + node] = sum / self.frame_integration_size as f64;
            }
        }
        Ok(FrameBuffer::from_values(
            output_frames,
            input.node_shape().to_vec(),
            DType::F32,
            values,
            false,
        )?)
    }
    fn backward(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError> {
        if input.node_shape() != grad_output.node_shape() {
            return Err(OperatorError::ShapeMismatch {
                expected: input.node_shape().to_vec(),
                actual: grad_output.node_shape().to_vec(),
            });
        }
        if grad_output.frame_size() * self.frame_integration_size != input.frame_size() {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![input.frame_size() / self.frame_integration_size],
                actual: vec![grad_output.frame_size()],
            });
        }
        let gain = 1.0 / self.frame_integration_size as f64;
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        for frame in 0..grad_output.frame_size() {
            for modulation in 0..self.frame_integration_size {
                for node in 0..input.node_size() {
                    values[(frame * self.frame_integration_size + modulation)
                        * input.node_size()
                        + node] = grad_output.get(frame, node)? * gain;
                }
            }
        }
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            input.node_shape().to_vec(),
            DType::F32,
            values,
            false,
        )?)
    }
}

pub struct DifferentiableLut {
    output_node_size: usize,
    lut_input_size: usize,
    input_threshold: f64,
    connection_seed: u64,
    random_connection: bool,
    binarize_output: bool,
    table: Vec<f32>,
    grad_table: Vec<f32>,
}
impl DifferentiableLut {
    pub fn new(output_node_size: usize, lut_input_size: usize) -> Result<Self, OperatorError> {
        Self::with_threshold(output_node_size, lut_input_size, 0.5)
    }
    pub fn with_threshold(
        output_node_size: usize,
        lut_input_size: usize,
        input_threshold: f64,
    ) -> Result<Self, OperatorError> {
        if output_node_size == 0 || lut_input_size == 0 || lut_input_size > 16 {
            return Err(OperatorError::InvalidParameter(
                "output_node_size must be nonzero and lut_input_size must be in 1..=16".into(),
            ));
        }
        let table_size = 1usize << lut_input_size;
        let mut state = 1u64;
        let mut table = Vec::with_capacity(output_node_size * table_size);
        for _ in 0..output_node_size * table_size {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) - 1) as f32;
            table.push((0.5 + 0.01 * (unit * 2.0 - 1.0)).clamp(0.0, 1.0));
        }
        Ok(Self {
            output_node_size,
            lut_input_size,
            input_threshold,
            connection_seed: 1,
            random_connection: false,
            binarize_output: true,
            table,
            grad_table: vec![0.0; output_node_size * table_size],
        })
    }
    pub fn output_node_size(&self) -> usize {
        self.output_node_size
    }
    pub fn lut_input_size(&self) -> usize {
        self.lut_input_size
    }
    pub fn input_threshold(&self) -> f64 {
        self.input_threshold
    }
    pub fn set_connection(&mut self, random: bool, seed: u64) {
        self.random_connection = random;
        self.connection_seed = seed;
    }
    pub fn set_binarize_output(&mut self, value: bool) {
        self.binarize_output = value;
    }
    pub fn table(&self) -> &[f32] {
        &self.table
    }
    pub(crate) fn set_table(&mut self, values: &[f32]) {
        self.table.copy_from_slice(values);
    }
    pub fn gradients(&self) -> &[f32] {
        &self.grad_table
    }
    pub fn zero_grad(&mut self) {
        self.grad_table.fill(0.0);
    }
    pub fn step(&mut self, learning_rate: f32) {
        for (value, gradient) in self.table.iter_mut().zip(&self.grad_table) {
            *value -= learning_rate * gradient;
        }
    }
    pub fn set_table_value(
        &mut self,
        output_node: usize,
        index: usize,
        value: f32,
    ) -> Result<(), OperatorError> {
        let size = 1usize << self.lut_input_size;
        if output_node >= self.output_node_size || index >= size {
            return Err(OperatorError::InvalidParameter(
                "LUT table index is out of bounds".into(),
            ));
        }
        self.table[output_node * size + index] = value;
        Ok(())
    }
    fn index(
        &self,
        input: &FrameBuffer,
        frame: usize,
        output: usize,
    ) -> Result<usize, OperatorError> {
        let mut index = 0;
        for bit in 0..self.lut_input_size {
            let node = self.connection_node(output, bit, input.node_size());
            if input.get(frame, node)? >= self.input_threshold {
                index |= 1 << bit;
            }
        }
        Ok(index)
    }
    fn connection_node(&self, output: usize, bit: usize, input_size: usize) -> usize {
        if self.random_connection {
            let mut value = self
                .connection_seed
                .wrapping_add((output as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_add((bit as u64).wrapping_mul(0xbf58476d1ce4e5b9));
            value ^= value >> 30;
            value = value.wrapping_mul(0xbf58476d1ce4e5b9);
            value ^= value >> 27;
            (value as usize) % input_size
        } else {
            (output * self.lut_input_size + bit) % input_size
        }
    }
}
impl FrameBufferOperator for DifferentiableLut {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        if input.node_size() < self.lut_input_size {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![self.lut_input_size],
                actual: vec![input.node_size()],
            });
        }
        let table_size = 1usize << self.lut_input_size;
        #[cfg(feature = "cuda")]
        if input.dtype() == DType::F32 && input.is_device_available() {
            let table_tensor = Tensor::from_values(
                vec![self.table.len()],
                DType::F32,
                self.table.iter().map(|v| *v as f64).collect(),
                false,
            )?;
            let output = FrameBuffer::new(
                input.frame_size(),
                vec![self.output_node_size],
                DType::F32,
                false,
            )?;
            let code = input.with_f32_device_ptr(|ip, is| {
                table_tensor.with_device_ptr(|tp| {
                    output.with_f32_device_mut_ptr(|op, os| {
                        Ok(cuda_ops::forward(
                            ip,
                            is,
                            input.node_size(),
                            tp.cast(),
                            table_size,
                            self.lut_input_size,
                            op,
                            os,
                            input.frame_size(),
                            self.output_node_size,
                            self.input_threshold as f32,
                            self.connection_seed,
                            self.random_connection,
                            self.binarize_output,
                        ))
                    })
                })
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output);
        }
        let mut values = Vec::with_capacity(input.frame_size() * self.output_node_size);
        for frame in 0..input.frame_size() {
            for output in 0..self.output_node_size {
                let value = self.table[output * table_size + self.index(input, frame, output)?];
                values.push(if self.binarize_output {
                    if value > 0.5 { 1.0 } else { 0.0 }
                } else {
                    value as f64
                });
            }
        }

        Ok(FrameBuffer::from_values(
            input.frame_size(),
            vec![self.output_node_size],
            DType::F32,
            values,
            true,
        )?)
    }
    fn backward(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError> {
        if input.node_size() < self.lut_input_size
            || grad_output.frame_size() != input.frame_size()
            || grad_output.node_size() != self.output_node_size
        {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![input.frame_size(), self.output_node_size],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        let table_size = 1usize << self.lut_input_size;
        #[cfg(feature = "cuda")]
        if input.dtype() == DType::F32
            && input.is_device_available()
            && grad_output.is_device_available()
        {
            let grad_table = Tensor::from_values(
                vec![self.grad_table.len()],
                DType::F32,
                self.grad_table.iter().map(|v| *v as f64).collect(),
                false,
            )?;
            let grad_input = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = input.with_f32_device_ptr(|ip, is| {
                grad_output.with_f32_device_ptr(|gp, gs| {
                    grad_table.with_existing_device_mut_ptr(|gt| {
                        grad_input.with_f32_device_mut_ptr(|gi, gis| {
                            Ok(cuda_ops::backward(
                                ip,
                                is,
                                input.node_size(),
                                gp,
                                gs,
                                gt.cast(),
                                table_size,
                                self.lut_input_size,
                                gi,
                                gis,
                                input.frame_size(),
                                self.output_node_size,
                                self.input_threshold as f32,
                                self.connection_seed,
                                self.random_connection,
                            ))
                        })
                    })
                })
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            for (dst, value) in self.grad_table.iter_mut().zip(grad_table.to_vec()?) {
                *dst = value as f32;
            }
            return Ok(grad_input);
        }
        let mut grad_input = vec![0.0_f64; input.frame_size() * input.node_size()];
        for frame in 0..input.frame_size() {
            for output in 0..self.output_node_size {
                let idx = self.index(input, frame, output)?;
                let gradient = grad_output.get(frame, output)? as f32;
                self.grad_table[output * table_size + idx] += gradient;
                for bit in 0..self.lut_input_size {
                    let node = self.connection_node(output, bit, input.node_size());
                    grad_input[frame * input.node_size() + node] += gradient as f64;
                }
            }
        }
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            input.node_shape().to_vec(),
            DType::F32,
            grad_input,
            !input.is_device_available(),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_backward_accumulates_table_gradient_and_sgd_updates() {
        let input =
            FrameBuffer::from_values(2, vec![2], DType::F32, vec![0.0, 1.0, 1.0, 1.0], true)
                .unwrap();
        let mut lut = DifferentiableLut::new(1, 2).unwrap();
        let _output = lut.forward(&input).unwrap();
        let grad = FrameBuffer::from_values(2, vec![1], DType::F32, vec![2.0, 3.0], true).unwrap();
        let input_grad = lut.backward(&input, &grad).unwrap();
        assert_eq!(input_grad.to_vec().unwrap(), vec![2.0, 2.0, 3.0, 3.0]);
        assert_eq!(lut.gradients()[2], 2.0);
        assert_eq!(lut.gradients()[3], 3.0);
        let before = lut.table()[2];
        lut.step(0.1);
        lut.zero_grad();
        assert!((lut.table()[2] - (before - 0.2)).abs() < 1e-6);
    }
}
