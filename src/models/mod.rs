//! FP32 layers (`DenseAffine`, activations, pooling, reshape).
//!
//! Every layer implements [`crate::layers::Layer`], so it can be combined
//! with the LUT layers in a `Sequential` or a `Convolution2d`, as in
//! BinaryBrain4.

#[cfg(feature = "cuda")]
use crate::tensor::Tensor;
use crate::tensor::{DType, FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
use crate::cuda::kernels::models as cuda_ops;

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

fn f32_model_input(buffer: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
    if buffer.dtype() == DType::Bit {
        return Ok(buffer.to_f32()?);
    }
    require_f32(buffer)?;
    Ok(buffer.clone())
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

fn output_buffer_with_shape(
    frame_size: usize,
    node_shape: Vec<usize>,
    values: Vec<f64>,
    device_available: bool,
) -> Result<FrameBuffer, ModelError> {
    Ok(FrameBuffer::from_values(
        frame_size,
        node_shape,
        DType::F32,
        values,
        !device_available,
    )?)
}

/// Fully connected affine layer: `y = x W^T + b`.
#[cfg(feature = "cuda")]
fn tensor_to_f32_vec(tensor: &Tensor) -> Result<Vec<f32>, ModelError> {
    Ok(tensor
        .to_vec()?
        .into_iter()
        .map(|value| value as f32)
        .collect())
}

pub struct DenseAffine {
    input_size: usize,
    output_size: usize,
    output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    initializer: String,
    seed: u64,
    weights: Vec<f32>,
    bias: Vec<f32>,
    grad_weights: Vec<f32>,
    grad_bias: Vec<f32>,
    cached_input: Option<FrameBuffer>,
    #[cfg(feature = "cuda")]
    weights_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    bias_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    grad_weights_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    grad_bias_device: Option<Tensor>,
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
            output_shape: vec![output_size],
            input_shape: vec![input_size],
            initializer: String::new(),
            seed: 1,
            weights: vec![0.0; input_size * output_size],
            bias: vec![0.0; output_size],
            grad_weights: vec![0.0; input_size * output_size],
            grad_bias: vec![0.0; output_size],
            cached_input: None,
            #[cfg(feature = "cuda")]
            weights_device: None,
            #[cfg(feature = "cuda")]
            bias_device: None,
            #[cfg(feature = "cuda")]
            grad_weights_device: None,
            #[cfg(feature = "cuda")]
            grad_bias_device: None,
        })
    }

    #[cfg(feature = "cuda")]
    fn ensure_device_state(&mut self) -> Result<(), ModelError> {
        if self.weights_device.is_none() {
            self.weights_device = Some(Tensor::from_values(
                vec![self.weights.len()],
                DType::F32,
                self.weights.iter().map(|&v| v as f64).collect(),
                false,
            )?);
            self.bias_device = Some(Tensor::from_values(
                vec![self.bias.len()],
                DType::F32,
                self.bias.iter().map(|&v| v as f64).collect(),
                false,
            )?);
            self.grad_weights_device = Some(Tensor::with_dtype(
                vec![self.grad_weights.len()],
                DType::F32,
                false,
            )?);
            self.grad_bias_device = Some(Tensor::with_dtype(
                vec![self.grad_bias.len()],
                DType::F32,
                false,
            )?);
        }
        Ok(())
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

    /// BinaryBrain4 style constructor: the input size is fixed later by
    /// [`Layer::set_input_shape`] (or the first forward pass), which also
    /// initializes the parameters.
    ///
    /// `initializer` is one of BinaryBrain4's `""` (uniform
    /// `±sqrt(1 / input)`), `"he"`, `"xavier"`, `"normal"`, `"uniform"`; the
    /// last two use `initialize_std`.
    pub fn with_output_shape(output_shape: Vec<usize>) -> Result<Self, ModelError> {
        let output_size = output_shape.iter().product::<usize>();
        if output_size == 0 {
            return Err(ModelError::InvalidParameter(
                "DenseAffine output shape must be nonzero",
            ));
        }
        let mut layer = Self::new(1, output_size)?;
        layer.input_size = 0;
        layer.input_shape = Vec::new();
        layer.output_shape = output_shape;
        layer.weights.clear();
        layer.grad_weights.clear();
        Ok(layer)
    }

    pub fn with_initializer(mut self, initializer: &str, initialize_std: f32, seed: u64) -> Self {
        self.initializer = format!("{}:{initialize_std}", initializer.to_ascii_lowercase());
        self.seed = seed;
        self
    }

    /// Re-initializes the parameters for `input_size` inputs.
    fn initialize(&mut self, input_size: usize) -> Result<(), ModelError> {
        if input_size == 0 {
            return Err(ModelError::InvalidParameter(
                "DenseAffine input size must be nonzero",
            ));
        }
        let (kind, std) = self
            .initializer
            .split_once(':')
            .map(|(kind, std)| (kind.to_string(), std.parse::<f64>().unwrap_or(0.01)))
            .unwrap_or_default();
        let mut rng = crate::layers::Rng::new(self.seed);
        let n = input_size as f64;
        let sample = |rng: &mut crate::layers::Rng| -> f32 {
            match kind.as_str() {
                "he" => rng.normal(0.0, (2.0 / n).sqrt()) as f32,
                "xavier" => rng.normal(0.0, (1.0 / n).sqrt()) as f32,
                "normal" => rng.normal(0.0, std) as f32,
                "uniform" => {
                    let k = std * 3.0f64.sqrt();
                    (rng.next_f64() * 2.0 * k - k) as f32
                }
                _ => {
                    let k = (1.0 / n).sqrt();
                    (rng.next_f64() * 2.0 * k - k) as f32
                }
            }
        };
        self.input_size = input_size;
        self.weights = (0..input_size * self.output_size)
            .map(|_| sample(&mut rng))
            .collect();
        self.bias = (0..self.output_size).map(|_| sample(&mut rng)).collect();
        self.grad_weights = vec![0.0; self.weights.len()];
        self.grad_bias = vec![0.0; self.output_size];
        self.cached_input = None;
        #[cfg(feature = "cuda")]
        {
            self.weights_device = None;
            self.bias_device = None;
            self.grad_weights_device = None;
            self.grad_bias_device = None;
        }
        Ok(())
    }

    pub fn input_size(&self) -> usize {
        self.input_size
    }

    pub fn output_size(&self) -> usize {
        self.output_size
    }

    /// Current weights. When the layer runs on CUDA the device copy is the
    /// authoritative one, so it is read back from the device.
    pub fn weights(&self) -> Result<Vec<f32>, ModelError> {
        #[cfg(feature = "cuda")]
        if let Some(weights) = &self.weights_device {
            return tensor_to_f32_vec(weights);
        }
        Ok(self.weights.clone())
    }

    /// Current bias (read back from the device when it is authoritative).
    pub fn bias(&self) -> Result<Vec<f32>, ModelError> {
        #[cfg(feature = "cuda")]
        if let Some(bias) = &self.bias_device {
            return tensor_to_f32_vec(bias);
        }
        Ok(self.bias.clone())
    }

    /// Accumulated weight and bias gradients (read back from the device when
    /// the layer runs on CUDA).
    pub fn gradients(&self) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        #[cfg(feature = "cuda")]
        if let (Some(weights), Some(bias)) = (&self.grad_weights_device, &self.grad_bias_device) {
            return Ok((tensor_to_f32_vec(weights)?, tensor_to_f32_vec(bias)?));
        }
        Ok((self.grad_weights.clone(), self.grad_bias.clone()))
    }

    /// Moves parameters and gradients from the device back to the host and
    /// drops the device copies; they are uploaded again on the next CUDA
    /// forward pass.
    #[cfg(feature = "cuda")]
    fn pull_device_state_to_host(&mut self) -> Result<(), ModelError> {
        if let (Some(weights), Some(bias), Some(grad_weights), Some(grad_bias)) = (
            &self.weights_device,
            &self.bias_device,
            &self.grad_weights_device,
            &self.grad_bias_device,
        ) {
            self.weights = tensor_to_f32_vec(weights)?;
            self.bias = tensor_to_f32_vec(bias)?;
            self.grad_weights = tensor_to_f32_vec(grad_weights)?;
            self.grad_bias = tensor_to_f32_vec(grad_bias)?;
        }
        self.weights_device = None;
        self.bias_device = None;
        self.grad_weights_device = None;
        self.grad_bias_device = None;
        Ok(())
    }

    pub fn set_parameters(&mut self, weights: Vec<f32>, bias: Vec<f32>) -> Result<(), ModelError> {
        if weights.len() != self.weights.len() || bias.len() != self.bias.len() {
            return Err(ModelError::InvalidParameter(
                "DenseAffine parameter length does not match layer shape",
            ));
        }
        self.weights = weights;
        self.bias = bias;
        #[cfg(feature = "cuda")]
        {
            self.weights_device = None;
            self.bias_device = None;
            self.grad_weights_device = None;
            self.grad_bias_device = None;
        }
        Ok(())
    }

    pub fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
        self.grad_bias.fill(0.0);
        #[cfg(feature = "cuda")]
        {
            if let Some(gradient) = &self.grad_weights_device {
                gradient
                    .zero_device()
                    .expect("CUDA gradient zeroing failed");
            }
            if let Some(gradient) = &self.grad_bias_device {
                gradient
                    .zero_device()
                    .expect("CUDA gradient zeroing failed");
            }
        }
    }

    /// Plain SGD update. On CUDA the parameters and gradients are pulled
    /// back to the host first, so the update is applied to the values the
    /// next forward pass uses.
    pub fn step(&mut self, learning_rate: f32) -> Result<(), ModelError> {
        #[cfg(feature = "cuda")]
        self.pull_device_state_to_host()?;
        for (weight, gradient) in self.weights.iter_mut().zip(&self.grad_weights) {
            *weight -= learning_rate * gradient;
        }
        for (bias, gradient) in self.bias.iter_mut().zip(&self.grad_bias) {
            *bias -= learning_rate * gradient;
        }
        Ok(())
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
        if input.node_size() != self.input_size {
            return Err(ModelError::ShapeMismatch);
        }
        #[cfg(feature = "cuda")]
        if !input.is_device_available() && self.weights_device.is_some() {
            let device_input = FrameBuffer::from_values(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                input.to_vec()?,
                false,
            )?;
            return self.forward_impl(&device_input);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            self.ensure_device_state()?;
            let weights = self.weights_device.as_ref().unwrap();
            let bias = self.bias_device.as_ref().unwrap();
            let output = FrameBuffer::new(
                input.frame_size(),
                vec![self.output_size],
                DType::F32,
                false,
            )?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                    weights.with_device_ptr(|weights_ptr| {
                        bias.with_device_ptr(|bias_ptr| unsafe {
                            Ok(cuda_ops::bb5_dense_forward_f32(
                                input_ptr,
                                input_stride as u64,
                                output_ptr,
                                output_stride as u64,
                                weights_ptr.cast(),
                                bias_ptr.cast(),
                                input.frame_size() as u64,
                                self.input_size as u64,
                                self.output_size as u64,
                            ))
                        })
                    })
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            self.cached_input = Some(input.clone());
            return Ok(output);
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
        self.cached_input = Some(input.clone());
        output_buffer(
            input.frame_size(),
            self.output_size,
            output,
            input.is_device_available(),
        )
    }

    fn backward_impl(&mut self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        #[cfg(feature = "cuda")]
        if self
            .cached_input
            .as_ref()
            .is_some_and(FrameBuffer::is_device_available)
        {
            self.ensure_device_state()?;
        }
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != input.frame_size() || gradient.node_size() != self.output_size {
            return Err(ModelError::ShapeMismatch);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() && !gradient.is_device_available() {
            let device_gradient = FrameBuffer::from_values(
                gradient.frame_size(),
                gradient.node_shape().to_vec(),
                DType::F32,
                gradient.to_vec()?,
                false,
            )?;
            return self.backward_impl(&device_gradient);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() && gradient.is_device_available() {
            let weights = self.weights_device.as_ref().unwrap();
            let output_gradient =
                FrameBuffer::new(input.frame_size(), vec![self.input_size], DType::F32, false)?;
            let grad_weights = self.grad_weights_device.as_ref().unwrap();
            let grad_bias = self.grad_bias_device.as_ref().unwrap();
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                gradient.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                    output_gradient.with_f32_device_mut_ptr(
                        |input_gradient_ptr, input_gradient_stride| {
                            weights.with_device_ptr(|weights_ptr| {
                                grad_weights.with_existing_device_mut_ptr(|grad_weights_ptr| {
                                    grad_bias.with_existing_device_mut_ptr(|grad_bias_ptr| unsafe {
                                        Ok(cuda_ops::bb5_dense_backward_f32(
                                            input_ptr,
                                            input_stride as u64,
                                            gradient_ptr,
                                            gradient_stride as u64,
                                            input_gradient_ptr,
                                            input_gradient_stride as u64,
                                            grad_weights_ptr.cast(),
                                            grad_bias_ptr.cast(),
                                            weights_ptr.cast(),
                                            input.frame_size() as u64,
                                            self.input_size as u64,
                                            self.output_size as u64,
                                        ))
                                    })
                                })
                            })
                        },
                    )
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output_gradient);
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
    /// Node shape of the last input (saved by serialization).
    shape: Vec<usize>,
}

impl ReLU {
    pub fn new() -> Self {
        Self::default()
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            let output = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                output.with_f32_device_mut_ptr(|output_ptr, output_stride| unsafe {
                    Ok(cuda_ops::bb5_relu_forward_f32(
                        input_ptr,
                        input_stride as u64,
                        output_ptr,
                        output_stride as u64,
                        input.frame_size() as u64,
                        input.node_size() as u64,
                    ))
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            self.cached_input = Some(input.clone());
            return Ok(output);
        }
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| value.max(0.0))
            .collect();
        self.cached_input = Some(input.clone());
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size() != input.frame_size() || gradient.node_size() != input.node_size()
        {
            return Err(ModelError::ShapeMismatch);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            let device_gradient = if gradient.is_device_available() {
                gradient.clone()
            } else {
                FrameBuffer::from_values(
                    gradient.frame_size(),
                    gradient.node_shape().to_vec(),
                    DType::F32,
                    gradient.to_vec()?,
                    false,
                )?
            };
            let output = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                device_gradient.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                    output.with_f32_device_mut_ptr(|output_ptr, output_stride| unsafe {
                        Ok(cuda_ops::bb5_relu_backward_f32(
                            input_ptr,
                            input_stride as u64,
                            gradient_ptr,
                            gradient_stride as u64,
                            output_ptr,
                            output_stride as u64,
                            input.frame_size() as u64,
                            input.node_size() as u64,
                        ))
                    })
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output);
        }
        let input_values = input.to_vec()?;
        let gradient_values = gradient.to_vec()?;
        let values = input_values
            .into_iter()
            .zip(gradient_values)
            .map(|(value, gradient)| if value > 0.0 { gradient } else { 0.0 })
            .collect();
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )
    }
}

/// Element-wise sigmoid activation.
#[derive(Default)]
pub struct Sigmoid {
    cached_output: Option<FrameBuffer>,
    /// Node shape of the last input (saved by serialization).
    shape: Vec<usize>,
}

impl Sigmoid {
    pub fn new() -> Self {
        Self::default()
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| 1.0 / (1.0 + (-value).exp()))
            .collect();
        let output = output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )?;
        self.cached_output = Some(output.clone());
        Ok(output)
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
        output_buffer_with_shape(
            output.frame_size(),
            output.node_shape().to_vec(),
            values,
            output.is_device_available(),
        )
    }
}

/// Numerically stable softmax over nodes for each frame.
#[derive(Default)]
pub struct Softmax {
    cached_output: Option<FrameBuffer>,
    /// Node shape of the last input (saved by serialization).
    shape: Vec<usize>,
}

impl Softmax {
    pub fn new() -> Self {
        Self::default()
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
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
        let output = output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )?;
        self.cached_output = Some(output.clone());
        Ok(output)
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
        output_buffer_with_shape(
            output.frame_size(),
            output.node_shape().to_vec(),
            values,
            output.is_device_available(),
        )
    }
}

/// 2D average pooling over a `[channels, height, width]` node shape.
pub struct AveragePooling2d {
    filter_height: usize,
    filter_width: usize,
    input_shape: Option<[usize; 3]>,
    cached_input: Option<FrameBuffer>,
}

impl AveragePooling2d {
    pub fn new(filter_height: usize, filter_width: usize) -> Result<Self, ModelError> {
        if filter_height == 0 || filter_width == 0 {
            return Err(ModelError::InvalidParameter(
                "pooling filter dimensions must be nonzero",
            ));
        }
        Ok(Self {
            filter_height,
            filter_width,
            input_shape: None,
            cached_input: None,
        })
    }

    pub fn output_shape(&self) -> Option<Vec<usize>> {
        self.input_shape.map(|[channels, height, width]| {
            vec![
                channels,
                height.div_ceil(self.filter_height),
                width.div_ceil(self.filter_width),
            ]
        })
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
        let shape = input.node_shape();
        if shape.len() != 3 {
            return Err(ModelError::InvalidParameter(
                "AveragePooling2d requires node shape [channels, height, width]",
            ));
        }
        let input_shape = [shape[0], shape[1], shape[2]];
        let output_height = input_shape[1].div_ceil(self.filter_height);
        let output_width = input_shape[2].div_ceil(self.filter_width);
        let values = input.to_vec()?;
        let mut output =
            Vec::with_capacity(input.frame_size() * input_shape[0] * output_height * output_width);
        for frame in 0..input.frame_size() {
            for channel in 0..input_shape[0] {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let y_start = output_y * self.filter_height;
                        let x_start = output_x * self.filter_width;
                        let mut sum = 0.0;
                        let mut count = 0usize;
                        for filter_y in 0..self.filter_height {
                            let y = y_start + filter_y;
                            if y >= input_shape[1] {
                                continue;
                            }
                            for filter_x in 0..self.filter_width {
                                let x = x_start + filter_x;
                                if x >= input_shape[2] {
                                    continue;
                                }
                                let node = (channel * input_shape[1] + y) * input_shape[2] + x;
                                sum += values[frame * input.node_size() + node];
                                count += 1;
                            }
                        }
                        output.push(sum / count as f64);
                    }
                }
            }
        }
        self.input_shape = Some(input_shape);
        self.cached_input = Some(input.clone());
        output_buffer_with_shape(
            input.frame_size(),
            vec![input_shape[0], output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        let input_shape = self.input_shape.ok_or(ModelError::MissingForwardState)?;
        let output_height = input_shape[1].div_ceil(self.filter_height);
        let output_width = input_shape[2].div_ceil(self.filter_width);
        if gradient.frame_size() != input.frame_size()
            || gradient.node_shape() != [input_shape[0], output_height, output_width]
        {
            return Err(ModelError::ShapeMismatch);
        }
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        for frame in 0..input.frame_size() {
            for channel in 0..input_shape[0] {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let y_start = output_y * self.filter_height;
                        let x_start = output_x * self.filter_width;
                        let output_node =
                            (channel * output_height + output_y) * output_width + output_x;
                        let gradient_value = gradient.get(frame, output_node)?;
                        let mut count = 0usize;
                        for filter_y in 0..self.filter_height {
                            let y = y_start + filter_y;
                            if y >= input_shape[1] {
                                continue;
                            }
                            for filter_x in 0..self.filter_width {
                                let x = x_start + filter_x;
                                if x < input_shape[2] {
                                    count += 1;
                                }
                            }
                        }
                        for filter_y in 0..self.filter_height {
                            let y = y_start + filter_y;
                            if y >= input_shape[1] {
                                continue;
                            }
                            for filter_x in 0..self.filter_width {
                                let x = x_start + filter_x;
                                if x >= input_shape[2] {
                                    continue;
                                }
                                let node = (channel * input_shape[1] + y) * input_shape[2] + x;
                                values[frame * input.node_size() + node] +=
                                    gradient_value / count as f64;
                            }
                        }
                    }
                }
            }
        }
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )
    }
}

/// Changes only the logical node shape while preserving flattened values.
pub struct Reshape {
    target_shape: Vec<usize>,
    input_shape: Option<Vec<usize>>,
    input_frame_size: Option<usize>,
    input_dtype: Option<DType>,
}

impl Reshape {
    pub fn new(target_shape: Vec<usize>) -> Result<Self, ModelError> {
        if target_shape.is_empty() || target_shape.iter().any(|size| *size == 0) {
            return Err(ModelError::InvalidParameter(
                "reshape target dimensions must be nonzero",
            ));
        }
        Ok(Self {
            target_shape,
            input_shape: None,
            input_frame_size: None,
            input_dtype: None,
        })
    }

    pub fn target_shape(&self) -> &[usize] {
        &self.target_shape
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        let target_size = self
            .target_shape
            .iter()
            .try_fold(1usize, |size, value| size.checked_mul(*value))
            .ok_or(ModelError::InvalidParameter("reshape size overflow"))?;
        if target_size != input.node_size() {
            return Err(ModelError::ShapeMismatch);
        }
        let output = input.reshape(self.target_shape.clone())?;
        self.input_shape = Some(input.node_shape().to_vec());
        self.input_frame_size = Some(input.frame_size());
        self.input_dtype = Some(input.dtype());
        Ok(output)
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        let input_shape = self
            .input_shape
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        if gradient.frame_size()
            != self
                .input_frame_size
                .ok_or(ModelError::MissingForwardState)?
            || gradient.node_size()
                != input_shape
                    .iter()
                    .try_fold(1usize, |size, value| size.checked_mul(*value))
                    .ok_or(ModelError::ShapeMismatch)?
            || Some(gradient.dtype()) != self.input_dtype
        {
            return Err(ModelError::ShapeMismatch);
        }
        gradient
            .reshape(input_shape.clone())
            .map_err(ModelError::from)
    }
}

/// Nearest-neighbor upsampling for `[channels, height, width]` node shapes.
pub struct UpSampling2d {
    scale_height: usize,
    scale_width: usize,
    input_shape: Option<[usize; 3]>,
    cached_input: Option<FrameBuffer>,
}

impl UpSampling2d {
    pub fn new(scale_height: usize, scale_width: usize) -> Result<Self, ModelError> {
        if scale_height == 0 || scale_width == 0 {
            return Err(ModelError::InvalidParameter(
                "upsampling scales must be nonzero",
            ));
        }
        Ok(Self {
            scale_height,
            scale_width,
            input_shape: None,
            cached_input: None,
        })
    }

    pub fn output_shape(&self) -> Option<Vec<usize>> {
        self.input_shape.map(|[channels, height, width]| {
            vec![
                channels,
                height * self.scale_height,
                width * self.scale_width,
            ]
        })
    }

    fn forward_impl(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        // BIT inputs (from LUT layers with `bin_dtype=BIT`) are unpacked to F32.
        let input = &f32_model_input(input)?;
        let shape = input.node_shape();
        if shape.len() != 3 {
            return Err(ModelError::InvalidParameter(
                "UpSampling2d requires node shape [channels, height, width]",
            ));
        }
        let input_shape = [shape[0], shape[1], shape[2]];
        let output_height = input_shape[1] * self.scale_height;
        let output_width = input_shape[2] * self.scale_width;
        let input_values = input.to_vec()?;
        let mut output =
            Vec::with_capacity(input.frame_size() * input_shape[0] * output_height * output_width);
        for frame in 0..input.frame_size() {
            for channel in 0..input_shape[0] {
                for output_y in 0..output_height {
                    let input_y = output_y / self.scale_height;
                    for output_x in 0..output_width {
                        let input_x = output_x / self.scale_width;
                        let input_node =
                            (channel * input_shape[1] + input_y) * input_shape[2] + input_x;
                        output.push(input_values[frame * input.node_size() + input_node]);
                    }
                }
            }
        }
        self.input_shape = Some(input_shape);
        self.cached_input = Some(input.clone());
        output_buffer_with_shape(
            input.frame_size(),
            vec![input_shape[0], output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    fn backward_impl(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(gradient)?;
        let input = self
            .cached_input
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        let input_shape = self.input_shape.ok_or(ModelError::MissingForwardState)?;
        let output_height = input_shape[1] * self.scale_height;
        let output_width = input_shape[2] * self.scale_width;
        if gradient.frame_size() != input.frame_size()
            || gradient.node_shape() != [input_shape[0], output_height, output_width]
        {
            return Err(ModelError::ShapeMismatch);
        }
        let gradient_values = gradient.to_vec()?;
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        for frame in 0..gradient.frame_size() {
            for channel in 0..input_shape[0] {
                for output_y in 0..output_height {
                    let input_y = output_y / self.scale_height;
                    for output_x in 0..output_width {
                        let input_x = output_x / self.scale_width;
                        let input_node =
                            (channel * input_shape[1] + input_y) * input_shape[2] + input_x;
                        let output_node =
                            (channel * output_height + output_y) * output_width + output_x;
                        values[frame * input.node_size() + input_node] +=
                            gradient_values[frame * gradient.node_size() + output_node];
                    }
                }
            }
        }
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
        )
    }
}

// ---------------------------------------------------------------------------
// Layer implementations (BinaryBrain4 compatible model interface)
// ---------------------------------------------------------------------------

use crate::layers::{Layer, LayerError, ObjectReader, ObjectWriter, Parameter};

fn pooled_shape(
    name: &'static str,
    input_shape: &[usize],
    output: impl Fn(usize, usize) -> (usize, usize),
) -> Result<Vec<usize>, LayerError> {
    if input_shape.len() != 3 {
        return Err(LayerError::InvalidParameter(format!(
            "{name} input shape must be [channels, height, width], got {input_shape:?}"
        )));
    }
    let (h, w) = output(input_shape[1], input_shape[2]);
    Ok(vec![input_shape[0], h, w])
}

impl Layer for DenseAffine {
    fn name(&self) -> &'static str {
        "DenseAffine"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let input_size = crate::layers::node_size(input_shape);
        if input_size != self.input_size {
            self.initialize(input_size)?;
        }
        self.input_shape = input_shape.to_vec();
        Ok(self.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, _train: bool) -> Result<FrameBuffer, LayerError> {
        if input.node_size() != self.input_size || input.node_shape() != self.input_shape {
            self.set_input_shape(input.node_shape())?;
        }
        let output = DenseAffine::forward_impl(self, input)?;
        Ok(output.reshape(self.output_shape.clone())?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let grad_input = DenseAffine::backward_impl(self, grad_output)?;
        Ok(grad_input.reshape(self.input_shape.clone())?)
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(Parameter<'_>)) {
        #[cfg(feature = "cuda")]
        if let (Some(w), Some(b), Some(dw), Some(db)) = (
            &self.weights_device,
            &self.bias_device,
            &self.grad_weights_device,
            &self.grad_bias_device,
        ) {
            for (value, grad, len) in [(w, dw, self.weights.len()), (b, db, self.bias.len())] {
                let _ = value.with_existing_device_mut_ptr(|value| {
                    grad.with_existing_device_mut_ptr(|grad| {
                        visitor(Parameter::Device {
                            value: value.cast(),
                            grad: grad.cast(),
                            len,
                        });
                        Ok(())
                    })
                });
            }
            return;
        }
        visitor(Parameter::Host {
            value: &mut self.weights,
            grad: &mut self.grad_weights,
        });
        visitor(Parameter::Host {
            value: &mut self.bias,
            grad: &mut self.grad_bias,
        });
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        let (kind, std) = self
            .initializer
            .split_once(':')
            .map(|(kind, std)| (kind.to_string(), std.parse::<f32>().unwrap_or(0.01)))
            .unwrap_or((String::new(), 0.01));
        w.header("DenseAffine_fp32");
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.bool(false); // binary_mode
        w.f32(std);
        w.string(&kind);
        w.indices(&self.input_shape);
        w.indices(&self.output_shape);
        w.bool(cfg!(feature = "cuda")); // cublasEnable
        w.tensor_any_f32(&[self.output_size, self.input_size], &self.weights()?);
        w.tensor_any_f32(&[self.output_size], &self.bias()?);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["DenseAffine_fp32"])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        r.bool()?; // binary_mode
        let std = r.f32()?;
        let kind = r.string()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        r.bool()?; // cublasEnable
        let (_, weights) = r.tensor_any_f32()?;
        let (_, bias) = r.tensor_any_f32()?;
        let input_size = crate::layers::node_size(&input_shape);
        let output_size = crate::layers::node_size(&output_shape);
        crate::layers::object::check_shape(
            "DenseAffine output",
            &self.output_shape,
            &output_shape,
        )?;
        if weights.len() != input_size * output_size || bias.len() != output_size {
            return Err(LayerError::InvalidParameter(
                "DenseAffine object: parameter size mismatch".into(),
            ));
        }
        self.initializer = format!("{kind}:{std}");
        self.output_size = output_size;
        self.output_shape = output_shape;
        self.initialize(input_size)?;
        self.input_shape = input_shape;
        self.set_parameters(weights, bias)?;
        Ok(())
    }
}

/// Activations: BinaryBrain4 serializes ReLU and Sigmoid as `Binarize`
/// subclasses (`binary_th = 0`, hard-tanh range `[-1, 1]`, `binary_mode`)
/// and Softmax as an `Activation`.
macro_rules! shape_preserving_layer {
    ($ty:ident, $name:literal, $object:literal, $binarize_base:literal) => {
        impl Layer for $ty {
            fn name(&self) -> &'static str {
                $name
            }

            fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
                self.shape = input_shape.to_vec();
                Ok(input_shape.to_vec())
            }

            fn forward(
                &mut self,
                input: &FrameBuffer,
                _train: bool,
            ) -> Result<FrameBuffer, LayerError> {
                if self.shape.as_slice() != input.node_shape() {
                    self.shape = input.node_shape().to_vec();
                }
                Ok($ty::forward_impl(self, input)?)
            }

            fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
                Ok($ty::backward_impl(self, grad_output)?)
            }

            fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
                w.header($object);
                w.i64(1);
                if $binarize_base {
                    w.binarize_base(&self.shape, 0.0, -1.0, 1.0);
                    w.bool(false); // binary_mode
                } else {
                    w.activation_base(&self.shape);
                }
                Ok(())
            }

            fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
                r.expect_header(&[$object])?;
                r.version(&[1])?;
                self.shape = if $binarize_base {
                    let (shape, ..) = r.binarize_base()?;
                    if r.bool()? {
                        return Err(LayerError::InvalidParameter(
                            concat!($name, " object: binary_mode is not supported").into(),
                        ));
                    }
                    shape
                } else {
                    r.activation_base()?
                };
                Ok(())
            }
        }
    };
}

shape_preserving_layer!(ReLU, "ReLU", "ReLU_fp32_fp32", true);
shape_preserving_layer!(Sigmoid, "Sigmoid", "Sigmoid_fp32_fp32", true);
shape_preserving_layer!(Softmax, "Softmax", "Softmax_fp32", false);

impl Layer for AveragePooling2d {
    fn name(&self) -> &'static str {
        "AveragePooling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let (fh, fw) = (self.filter_height, self.filter_width);
        pooled_shape("AveragePooling", input_shape, |h, w| {
            (h.div_ceil(fh), w.div_ceil(fw))
        })
    }

    fn forward(&mut self, input: &FrameBuffer, _train: bool) -> Result<FrameBuffer, LayerError> {
        Ok(AveragePooling2d::forward_impl(self, input)?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        Ok(AveragePooling2d::backward_impl(self, grad_output)?)
    }

    /// BinaryBrain4's `AveragePooling` saves only the model base.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("AveragePooling");
        w.model_base("");
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["AveragePooling"])?;
        r.model_base()?;
        Ok(())
    }
}

impl Layer for UpSampling2d {
    fn name(&self) -> &'static str {
        "UpSampling"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let (sh, sw) = (self.scale_height, self.scale_width);
        pooled_shape("UpSampling", input_shape, |h, w| (h * sh, w * sw))
    }

    fn forward(&mut self, input: &FrameBuffer, _train: bool) -> Result<FrameBuffer, LayerError> {
        Ok(UpSampling2d::forward_impl(self, input)?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        Ok(UpSampling2d::backward_impl(self, grad_output)?)
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("UpSampling_fp32_fp32");
        w.i64(1);
        w.model_base("");
        w.bool(false); // host_only
        w.indices(&self.input_shape.map(|s| s.to_vec()).unwrap_or_default());
        w.index(self.scale_height);
        w.index(self.scale_width);
        w.bool(true); // fill
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["UpSampling_fp32_fp32"])?;
        r.version(&[1])?;
        r.model_base()?;
        r.bool()?; // host_only
        let input_shape = r.indices()?;
        let (h, w) = (r.index()?, r.index()?);
        if !r.bool()? || h == 0 || w == 0 {
            return Err(LayerError::InvalidParameter(
                "UpSampling object: only fill=True with nonzero sizes is supported".into(),
            ));
        }
        self.scale_height = h;
        self.scale_width = w;
        self.input_shape = <[usize; 3]>::try_from(input_shape.as_slice()).ok();
        Ok(())
    }
}

impl Layer for Reshape {
    fn name(&self) -> &'static str {
        "Reshape"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if crate::layers::node_size(input_shape) != crate::layers::node_size(&self.target_shape) {
            return Err(LayerError::ShapeMismatch {
                expected: self.target_shape.clone(),
                actual: input_shape.to_vec(),
            });
        }
        Ok(self.target_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, _train: bool) -> Result<FrameBuffer, LayerError> {
        Ok(Reshape::forward_impl(self, input)?)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        Ok(Reshape::backward_impl(self, grad_output)?)
    }

    /// BinaryBrain4's `Reshape` saves only the model base.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("Reshape");
        w.model_base("");
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["Reshape"])?;
        r.model_base()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Layer;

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
        let output = layer.forward(&input, true).unwrap();
        assert_eq!(output.to_vec().unwrap(), vec![1005.0, 2050.0, 3500.0]);

        let gradient =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![998.0, 2042.0, 3491.0], true)
                .unwrap();
        let input_gradient = layer.backward(&gradient).unwrap();
        assert_eq!(input_gradient.to_vec().unwrap(), vec![370518.0, 741036.0]);
        assert_eq!(
            layer.gradients().unwrap().0,
            &[998.0, 1996.0, 2042.0, 4084.0, 3491.0, 6982.0]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gradients_match_cpu_across_batches() {
        let inputs = [
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.5, -1.0, 2.0, 1.5],
            vec![-2.0, 0.25, 1.0, -0.5],
        ];
        let output_gradients = [
            vec![0.5, -0.25, 0.75, -0.5],
            vec![-0.2, 0.4, -0.6, 0.8],
            vec![0.1, 0.3, -0.7, 0.2],
        ];
        let mut cpu = DenseAffine::new(2, 2).unwrap();
        let mut gpu = DenseAffine::new(2, 2).unwrap();
        let parameters = (vec![0.2, -0.3, 0.4, 0.1], vec![0.05, -0.02]);
        cpu.set_parameters(parameters.0.clone(), parameters.1.clone())
            .unwrap();
        gpu.set_parameters(parameters.0, parameters.1).unwrap();
        for (values, gradient_values) in inputs.iter().zip(output_gradients.iter()) {
            let cpu_input =
                FrameBuffer::from_values(2, vec![2], DType::F32, values.clone(), true).unwrap();
            let gpu_input =
                FrameBuffer::from_values(2, vec![2], DType::F32, values.clone(), false).unwrap();
            if !gpu_input.is_device_available() {
                return;
            }
            cpu.zero_grad();
            gpu.zero_grad();
            cpu.forward(&cpu_input, true).unwrap();
            gpu.forward(&gpu_input, true).unwrap();
            let cpu_gradient =
                FrameBuffer::from_values(2, vec![2], DType::F32, gradient_values.clone(), true)
                    .unwrap();
            let gpu_gradient =
                FrameBuffer::from_values(2, vec![2], DType::F32, gradient_values.clone(), false)
                    .unwrap();
            cpu.backward(&cpu_gradient).unwrap();
            gpu.backward(&gpu_gradient).unwrap();
            let gpu_weights = gpu.grad_weights_device.as_ref().unwrap().to_vec().unwrap();
            let gpu_bias = gpu.grad_bias_device.as_ref().unwrap().to_vec().unwrap();
            for (actual, expected) in gpu_weights.iter().zip(cpu.grad_weights.iter()) {
                assert!(
                    (actual - *expected as f64).abs() < 1.0e-5,
                    "{actual} != {expected}"
                );
            }
            for (actual, expected) in gpu_bias.iter().zip(cpu.grad_bias.iter()) {
                assert!(
                    (actual - *expected as f64).abs() < 1.0e-5,
                    "{actual} != {expected}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_relu_forward_and_backward_matches_cpu() {
        let values = vec![-2.0, -0.5, 0.0, 0.25, 3.0, -1.0];
        let cpu_input =
            FrameBuffer::from_values(2, vec![3], DType::F32, values.clone(), true).unwrap();
        let gpu_input = FrameBuffer::from_values(2, vec![3], DType::F32, values, false).unwrap();
        if !gpu_input.is_device_available() {
            return;
        }
        let gradient_values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cpu_gradient =
            FrameBuffer::from_values(2, vec![3], DType::F32, gradient_values.clone(), true)
                .unwrap();
        let gpu_gradient =
            FrameBuffer::from_values(2, vec![3], DType::F32, gradient_values, false).unwrap();
        let mut cpu = ReLU::new();
        let mut gpu = ReLU::new();
        let cpu_output = cpu.forward(&cpu_input, true).unwrap().to_vec().unwrap();
        let gpu_output = gpu.forward(&gpu_input, true).unwrap().to_vec().unwrap();
        assert_eq!(cpu_output, gpu_output);
        assert!(gpu.cached_input.as_ref().unwrap().is_device_available());
        let cpu_backward = cpu.backward(&cpu_gradient).unwrap().to_vec().unwrap();
        let gpu_backward = gpu.backward(&gpu_gradient).unwrap().to_vec().unwrap();
        assert_eq!(cpu_backward, gpu_backward);
    }

    #[test]
    fn relu_forward_and_backward_zero_negative_values() {
        let mut relu = ReLU::new();
        let input =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![-1.0, 0.0, 2.0], true).unwrap();
        assert_eq!(
            relu.forward(&input, true).unwrap().to_vec().unwrap(),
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
        let output = sigmoid.forward(&input, true).unwrap();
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
        let output = softmax.forward(&input, true).unwrap();
        let values = output.to_vec().unwrap();
        assert!((values.iter().sum::<f64>() - 1.0).abs() < 1.0e-6);
        assert!(values.iter().all(|value| value.is_finite()));

        let gradient =
            FrameBuffer::from_values(1, vec![3], DType::F32, vec![1.0, 0.0, 0.0], true).unwrap();
        let backward = softmax.backward(&gradient).unwrap().to_vec().unwrap();
        assert!(backward.iter().sum::<f64>().abs() < 1.0e-6);
    }

    #[test]
    fn average_pooling_matches_binarybrain4_layout_and_backward() {
        let input = FrameBuffer::from_values(
            1,
            vec![1, 2, 4],
            DType::F32,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            true,
        )
        .unwrap();
        let max_gradient =
            FrameBuffer::from_values(1, vec![1, 1, 2], DType::F32, vec![10.0, 20.0], true).unwrap();
        let mut average_pool = AveragePooling2d::new(2, 2).unwrap();
        let average_output = average_pool.forward(&input, true).unwrap();
        assert_eq!(average_output.to_vec().unwrap(), vec![3.5, 5.5]);
        assert_eq!(
            average_pool
                .backward(&max_gradient)
                .unwrap()
                .to_vec()
                .unwrap(),
            vec![2.5, 2.5, 5.0, 5.0, 2.5, 2.5, 5.0, 5.0]
        );
    }

    #[test]
    fn reshape_and_upsampling_restore_expected_shapes_and_gradients() {
        let input =
            FrameBuffer::from_values(1, vec![1, 2, 2], DType::F32, vec![1.0, 2.0, 3.0, 4.0], true)
                .unwrap();
        let mut reshape = Reshape::new(vec![4]).unwrap();
        let reshaped = reshape.forward(&input, true).unwrap();
        assert_eq!(reshaped.node_shape(), &[4]);
        assert_eq!(
            reshape.backward(&reshaped).unwrap().node_shape(),
            &[1, 2, 2]
        );

        let mut upsampling = UpSampling2d::new(2, 2).unwrap();
        let upsampled = upsampling.forward(&input, true).unwrap();
        assert_eq!(upsampled.node_shape(), &[1, 4, 4]);
        assert_eq!(
            upsampled.to_vec().unwrap(),
            vec![
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
            ]
        );
        let gradient =
            FrameBuffer::from_values(1, vec![1, 4, 4], DType::F32, vec![1.0; 16], true).unwrap();
        assert_eq!(
            upsampling.backward(&gradient).unwrap().to_vec().unwrap(),
            vec![4.0, 4.0, 4.0, 4.0]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_reshape_matches_cpu_and_preserves_device_storage() {
        let values = vec![
            0.25, -1.5, 2.0, 3.75, -4.5, 5.25, 6.0, -7.0, 1.25, -2.5, 3.0, 4.75, -5.5, 6.25, 7.0,
            -8.0,
        ];
        let cpu_input =
            FrameBuffer::from_values(2, vec![2, 2, 2], DType::F32, values.clone(), true).unwrap();
        let gpu_input =
            FrameBuffer::from_values(2, vec![2, 2, 2], DType::F32, values, false).unwrap();
        if !gpu_input.is_device_available() {
            return;
        }

        let mut cpu_reshape = Reshape::new(vec![4, 2]).unwrap();
        let mut gpu_reshape = Reshape::new(vec![4, 2]).unwrap();
        let cpu_output = cpu_reshape.forward(&cpu_input, true).unwrap();
        let gpu_output = gpu_reshape.forward(&gpu_input, true).unwrap();
        assert!(gpu_output.is_device_available());
        assert_eq!(gpu_output.node_shape(), cpu_output.node_shape());
        assert_eq!(gpu_output.to_vec().unwrap(), cpu_output.to_vec().unwrap());

        let gradient_values = vec![
            1.0, -2.0, 0.5, 3.0, -4.0, 5.0, 6.0, -7.0, 2.0, -3.0, 1.5, 4.0, -5.0, 6.0, 7.0, -8.0,
        ];
        let cpu_gradient =
            FrameBuffer::from_values(2, vec![4, 2], DType::F32, gradient_values.clone(), true)
                .unwrap();
        let gpu_gradient =
            FrameBuffer::from_values(2, vec![4, 2], DType::F32, gradient_values, false).unwrap();
        let cpu_input_gradient = cpu_reshape.backward(&cpu_gradient).unwrap();
        let gpu_input_gradient = gpu_reshape.backward(&gpu_gradient).unwrap();
        assert!(gpu_input_gradient.is_device_available());
        assert_eq!(
            gpu_input_gradient.node_shape(),
            cpu_input_gradient.node_shape()
        );
        assert_eq!(
            gpu_input_gradient.to_vec().unwrap(),
            cpu_input_gradient.to_vec().unwrap()
        );
    }
}
