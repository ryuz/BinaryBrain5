use crate::tensor::{DType, FrameBuffer, TensorError};
use std::fmt;

/// A stateless or stateful operator whose input and output are FrameBuffers.
pub trait FrameBufferOperator {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError>;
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
            Self::Tensor(error) => write!(f, "{error}"),
            Self::InvalidParameter(message) => write!(f, "{message}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "operator shape mismatch: expected {expected:?}, got {actual:?}"
                )
            }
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
}

impl RealToBinary {
    pub fn new(threshold: f64) -> Self {
        Self { threshold }
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }
}

impl Default for RealToBinary {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl FrameBufferOperator for RealToBinary {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| if value >= self.threshold { 1.0 } else { 0.0 })
            .collect();
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            input.node_shape().to_vec(),
            DType::Bit,
            values,
            true,
        )?)
    }
}

pub struct BinaryToReal {
    negative: f64,
    positive: f64,
}

impl BinaryToReal {
    pub fn new(negative: f64, positive: f64) -> Self {
        Self { negative, positive }
    }

    pub fn negative(&self) -> f64 {
        self.negative
    }

    pub fn positive(&self) -> f64 {
        self.positive
    }
}

impl Default for BinaryToReal {
    fn default() -> Self {
        Self::new(0.0, 1.0)
    }
}

impl FrameBufferOperator for BinaryToReal {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| {
                if value > 0.0 {
                    self.positive
                } else {
                    self.negative
                }
            })
            .collect();
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            input.node_shape().to_vec(),
            DType::F32,
            values,
            true,
        )?)
    }
}

/// Forward-only LUT operator. It has no gradient or parameter update support.
pub struct DifferentiableLut {
    output_node_size: usize,
    lut_input_size: usize,
    input_threshold: f64,
    table: Vec<f32>,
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
                "output_node_size must be nonzero and lut_input_size must be in 1..=16".to_owned(),
            ));
        }
        let table_size = 1usize << lut_input_size;
        let mut table = Vec::with_capacity(output_node_size * table_size);
        for _ in 0..output_node_size {
            table.extend((0..table_size).map(|index| {
                if table_size == 1 {
                    0.0
                } else {
                    index as f32 / (table_size - 1) as f32
                }
            }));
        }
        Ok(Self {
            output_node_size,
            lut_input_size,
            input_threshold,
            table,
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

    pub fn table(&self) -> &[f32] {
        &self.table
    }

    pub fn set_table_value(
        &mut self,
        output_node: usize,
        index: usize,
        value: f32,
    ) -> Result<(), OperatorError> {
        let table_size = 1usize << self.lut_input_size;
        if output_node >= self.output_node_size || index >= table_size {
            return Err(OperatorError::InvalidParameter(
                "LUT table index is out of bounds".to_owned(),
            ));
        }
        self.table[output_node * table_size + index] = value;
        Ok(())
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
        let mut values = Vec::with_capacity(input.frame_size() * self.output_node_size);
        for frame in 0..input.frame_size() {
            for output_node in 0..self.output_node_size {
                let mut index = 0usize;
                for bit in 0..self.lut_input_size {
                    let node = (output_node * self.lut_input_size + bit) % input.node_size();
                    if input.get(frame, node)? >= self.input_threshold {
                        index |= 1 << bit;
                    }
                }
                values.push(self.table[output_node * table_size + index] as f64);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operators_chain_framebuffers() {
        let input = FrameBuffer::from_values(
            2,
            vec![3],
            DType::F32,
            vec![-1.0, 0.5, 2.0, 1.0, -2.0, 0.0],
            true,
        )
        .unwrap();
        let binary = RealToBinary::default().forward(&input).unwrap();
        assert_eq!(binary.dtype(), DType::Bit);
        let lut = DifferentiableLut::new(1, 2).unwrap();
        let output = lut.forward(&binary).unwrap();
        let output_values = output.to_vec().unwrap();
        assert!((output_values[0] - 2.0 / 3.0).abs() < 1e-6);
        assert!((output_values[1] - 1.0 / 3.0).abs() < 1e-6);
        let real = BinaryToReal::new(-1.0, 1.0).forward(&binary).unwrap();
        assert_eq!(real.to_vec().unwrap(), vec![-1.0, 1.0, 1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn lut_outputs_can_feed_another_lut_and_binary_to_real() {
        let input = FrameBuffer::from_values(
            2,
            vec![4],
            DType::Bit,
            vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            true,
        )
        .unwrap();
        let first = DifferentiableLut::new(2, 2).unwrap();
        let first_output = first.forward(&input).unwrap();
        assert_eq!(first_output.dtype(), DType::F32);

        let second = DifferentiableLut::new(1, 2).unwrap();
        let second_output = second.forward(&first_output).unwrap();
        let second_values = second_output.to_vec().unwrap();
        assert_eq!(second_values[0], 0.0);
        assert!((second_values[1] - 2.0 / 3.0).abs() < 1e-6);

        let real = BinaryToReal::new(-1.0, 1.0)
            .forward(&second_output)
            .unwrap();
        assert_eq!(real.to_vec().unwrap(), vec![-1.0, 1.0]);
    }
}
