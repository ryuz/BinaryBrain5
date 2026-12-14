//! Basic trainable models used by the BinaryBrain5 CPU pipeline.

use crate::tensor::{DType, FrameBuffer, TensorError};

#[derive(Debug)]
pub enum ModelError {
    Tensor(TensorError),
    InvalidParameter(&'static str),
    ShapeMismatch,
    MissingForwardState,
    UnsupportedDType(DType),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "{error}"),
            Self::InvalidParameter(message) => write!(f, "{message}"),
            Self::ShapeMismatch => write!(f, "model input and gradient shapes do not match"),
            Self::MissingForwardState => write!(f, "backward was called before forward"),
            Self::UnsupportedDType(dtype) => {
                write!(
                    f,
                    "model supports f32 FrameBuffer only, got {}",
                    dtype.name()
                )
            }
        }
    }
}

impl std::error::Error for ModelError {}

impl From<TensorError> for ModelError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

fn require_f32(buffer: &FrameBuffer) -> Result<(), ModelError> {
    if buffer.dtype() != DType::F32 {
        return Err(ModelError::UnsupportedDType(buffer.dtype()));
    }
    Ok(())
}

fn output_buffer(
    frame_size: usize,
    node_size: usize,
    values: Vec<f64>,
    device_available: bool,
) -> Result<FrameBuffer, ModelError> {
    Ok(FrameBuffer::from_values(
        frame_size,
        vec![node_size],
        DType::F32,
        values,
        !device_available,
    )?)
}

/// Fully connected affine layer: `y = x W^T + b`.
pub struct DenseAffine {
    input_size: usize,
    output_size: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
    grad_weights: Vec<f32>,
    grad_bias: Vec<f32>,
    cached_input: Option<FrameBuffer>,
}

impl DenseAffine {
    pub fn new(input_size: usize, output_size: usize) -> Result<Self, ModelError> {
        if input_size == 0 || output_size == 0 {
            return Err(ModelError::InvalidParameter(
                "DenseAffine dimensions must be nonzero",
            ));
        }
        Ok(Self {
            input_size,
            output_size,
            weights: vec![0.0; input_size * output_size],
            bias: vec![0.0; output_size],
            grad_weights: vec![0.0; input_size * output_size],
            grad_bias: vec![0.0; output_size],
            cached_input: None,
        })
    }

    pub fn with_seed(input_size: usize, output_size: usize, seed: u64) -> Result<Self, ModelError> {
        let mut layer = Self::new(input_size, output_size)?;
        let mut state = seed.max(1);
        let scale = (1.0 / input_size as f32).sqrt();
        for value in &mut layer.weights {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) - 1) as f32;
            *value = (unit * 2.0 - 1.0) * scale;
        }
        Ok(layer)
    }

    pub fn input_size(&self) -> usize {
        self.input_size
    }

    pub fn output_size(&self) -> usize {
        self.output_size
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    pub fn gradients(&self) -> (&[f32], &[f32]) {
        (&self.grad_weights, &self.grad_bias)
    }

    pub fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> Result<(), ModelError> {
        if weights.len() != self.weights.len() || bias.len() != self.bias.len() {
            return Err(ModelError::InvalidParameter(
                "DenseAffine parameter length does not match layer shape",
            ));
        }
        self.weights = weights;
        self.bias = bias;
        Ok(())
    }

    pub fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
        self.grad_bias.fill(0.0);
    }

    pub fn step(&mut self, learning_rate: f32) {
        for (weight, gradient) in self.weights.iter_mut().zip(&self.grad_weights) {
            *weight -= learning_rate * gradient;
        }
        for (bias, gradient) in self.bias.iter_mut().zip(&self.grad_bias) {
            *bias -= learning_rate * gradient;
        }
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        if input.node_size() != self.input_size {
            return Err(ModelError::ShapeMismatch);
        }
        let input_values = input.to_vec()?;
        let mut output = Vec::with_capacity(input.frame_size() * self.output_size);
        for frame in 0..input.frame_size() {
            let input_offset = frame * self.input_size;
            for output_node in 0..self.output_size {
                let weight_offset = output_node * self.input_size;
                let value = self.bias[output_node]
                    + (0..self.input_size)
                        .map(|input_node| {
                            self.weights[weight_offset + input_node]
                                * input_values[input_offset + input_node] as f32
                        })
                        .sum::<f32>();
                output.push(value as f64);
            }
        }
        self.cached_input = Some(input.deep_clone()?);
        output_buffer(
            input.frame_size(),
            self.output_size,
            output,
            input.is_device_available(),
        )
    }

    pub fn backward(&mut self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != input.frame_size() || gradient.node_size() != self.output_size {
            return Err(ModelError::ShapeMismatch);
        }
        let input_values = input.to_vec()?;
        let gradient_values = gradient.to_vec()?;
        let mut input_gradient = vec![0.0f64; input.frame_size() * self.input_size];
        for frame in 0..input.frame_size() {
            let input_offset = frame * self.input_size;
            let gradient_offset = frame * self.output_size;
            for output_node in 0..self.output_size {
                let dy = gradient_values[gradient_offset + output_node] as f32;
                self.grad_bias[output_node] += dy;
                let weight_offset = output_node * self.input_size;
                for input_node in 0..self.input_size {
                    self.grad_weights[weight_offset + input_node] +=
                        dy * input_values[input_offset + input_node] as f32;
                    input_gradient[input_offset + input_node] +=
                        (self.weights[weight_offset + input_node] * dy) as f64;
                }
            }
        }
        output_buffer(
            input.frame_size(),
            self.input_size,
            input_gradient,
            input.is_device_available(),
        )
    }
}

/// Rectified linear activation with a straight derivative at positive inputs.
#[derive(Default)]
pub struct ReLU {
    cached_input: Option<FrameBuffer>,
}

impl ReLU {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| value.max(0.0))
            .collect();
        self.cached_input = Some(input.deep_clone()?);
        output_buffer(
            input.frame_size(),
            input.node_size(),
            values,
            input.is_device_available(),
        )
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != input.frame_size() || gradient.node_size() != input.node_size()
        {
            return Err(ModelError::ShapeMismatch);
        }
        let input_values = input.to_vec()?;
        let gradient_values = gradient.to_vec()?;
        let values = input_values
            .into_iter()
            .zip(gradient_values)
            .map(|(value, gradient)| if value > 0.0 { gradient } else { 0.0 })
            .collect();
        output_buffer(
            input.frame_size(),
            input.node_size(),
            values,
            input.is_device_available(),
        )
    }
}

/// Element-wise sigmoid activation.
#[derive(Default)]
pub struct Sigmoid {
    cached_output: Option<FrameBuffer>,
}

impl Sigmoid {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| 1.0 / (1.0 + (-value).exp()))
            .collect();
        let output = output_buffer(
            input.frame_size(),
            input.node_size(),
            values,
            input.is_device_available(),
        )?;
        self.cached_output = Some(output.deep_clone()?);
        Ok(output)
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let output = self
            .cached_output
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != output.frame_size()
            || gradient.node_size() != output.node_size()
        {
            return Err(ModelError::ShapeMismatch);
        }
        let values = output
            .to_vec()?
            .into_iter()
            .zip(gradient.to_vec()?)
            .map(|(value, gradient)| gradient * value * (1.0 - value))
            .collect();
        output_buffer(
            output.frame_size(),
            output.node_size(),
            values,
            output.is_device_available(),
        )
    }
}

/// Numerically stable softmax over nodes for each frame.
#[derive(Default)]
pub struct Softmax {
    cached_output: Option<FrameBuffer>,
}

impl Softmax {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        let input_values = input.to_vec()?;
        let mut values = Vec::with_capacity(input_values.len());
        for frame in 0..input.frame_size() {
            let offset = frame * input.node_size();
            let row = &input_values[offset..offset + input.node_size()];
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exponentials: Vec<f64> = row.iter().map(|value| (value - max).exp()).collect();
            let sum = exponentials.iter().sum::<f64>().max(f64::EPSILON);
            values.extend(exponentials.into_iter().map(|value| value / sum));
        }
        let output = output_buffer(
            input.frame_size(),
            input.node_size(),
            values,
            input.is_device_available(),
        )?;
        self.cached_output = Some(output.deep_clone()?);
        Ok(output)
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let output = self
            .cached_output
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != output.frame_size()
            || gradient.node_size() != output.node_size()
        {
            return Err(ModelError::ShapeMismatch);
        }
        let probabilities = output.to_vec()?;
        let gradients = gradient.to_vec()?;
        let mut values = Vec::with_capacity(probabilities.len());
        for frame in 0..output.frame_size() {
            let offset = frame * output.node_size();
            let dot = probabilities[offset..offset + output.node_size()]
                .iter()
                .zip(&gradients[offset..offset + output.node_size()])
                .map(|(probability, gradient)| probability * gradient)
                .sum::<f64>();
            for node in 0..output.node_size() {
                values.push(probabilities[offset + node] * (gradients[offset + node] - dot));
            }
        }
        output_buffer(
            output.frame_size(),
            output.node_size(),
            values,
            output.is_device_available(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_affine_matches_reference_and_accumulates_gradients() {
        let mut layer = DenseAffine::new(2, 3).unwrap();
        layer
            .set_parameters(
                vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0],
                vec![1000.0, 2000.0, 3000.0],
            )
            .unwrap();
        let input = FrameBuffer::from_values(1, vec![2], DType::F32, vec![1.0, 2.0], true).unwrap();
        let output = layer.forward(&input).unwrap();
        assert_eq!(output.to_vec().unwrap(), vec![1005.0, 2050.0, 3500.0]);

        let gradient =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![998.0, 2042.0, 3491.0], true)
                .unwrap();
        let input_gradient = layer.backward(&gradient).unwrap();
        assert_eq!(input_gradient.to_vec().unwrap(), vec![370518.0, 741036.0]);
        assert_eq!(
            layer.gradients().0,
            &[998.0, 1996.0, 2042.0, 4084.0, 3491.0, 6982.0]
        );
    }

    #[test]
    fn relu_forward_and_backward_zero_negative_values() {
        let mut relu = ReLU::new();
        let input =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![-1.0, 0.0, 2.0], true).unwrap();
        assert_eq!(
            relu.forward(&input).unwrap().to_vec().unwrap(),
            vec![0.0, 0.0, 2.0]
        );
        let gradient =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![4.0, 5.0, 6.0], true).unwrap();
        assert_eq!(
            relu.backward(&gradient).unwrap().to_vec().unwrap(),
            vec![0.0, 0.0, 6.0]
        );
    }

    #[test]
    fn sigmoid_forward_and_backward_match_reference() {
        let mut sigmoid = Sigmoid::new();
        let input = FrameBuffer::from_values(1, vec![2], DType::F32, vec![0.0, 2.0], true).unwrap();
        let output = sigmoid.forward(&input).unwrap();
        let values = output.to_vec().unwrap();
        assert!((values[0] - 0.5).abs() < 1.0e-6);
        assert!((values[1] - 0.880797).abs() < 1.0e-5);

        let gradient =
            FrameBuffer::from_values(1, vec![2], DType::F32, vec![1.0, 1.0], true).unwrap();
        let backward = sigmoid.backward(&gradient).unwrap().to_vec().unwrap();
        assert!((backward[0] - 0.25).abs() < 1.0e-6);
        assert!((backward[1] - 0.104994).abs() < 1.0e-5);
    }

    #[test]
    fn softmax_is_stable_and_backward_uses_jacobian() {
        let mut softmax = Softmax::new();
        let input =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![1000.0, 1001.0, 1002.0], true)
                .unwrap();
        let output = softmax.forward(&input).unwrap();
        let values = output.to_vec().unwrap();
        assert!((values.iter().sum::<f64>() - 1.0).abs() < 1.0e-6);
        assert!(values.iter().all(|value| value.is_finite()));

        let gradient =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![1.0, 0.0, 0.0], true).unwrap();
        let backward = softmax.backward(&gradient).unwrap().to_vec().unwrap();
        assert!(backward.iter().sum::<f64>().abs() < 1.0e-6);
    }
}
