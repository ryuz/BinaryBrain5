//! Basic trainable models used by the BinaryBrain5 CPU pipeline.

#[cfg(feature = "cuda")]
use crate::tensor::Tensor;
use crate::tensor::{DType, FrameBuffer, TensorError};

#[cfg(feature = "cuda")]
mod cuda_ops {
    #[link(name = "bb5_cuda_kernels", kind = "static")]
    unsafe extern "C" {
        pub fn bb5_dense_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            weights: *const f32,
            bias: *const f32,
            frames: u64,
            input_size: u64,
            output_size: u64,
        ) -> i32;
        pub fn bb5_dense_backward_f32(
            input: *const f32,
            input_stride: u64,
            gradient: *const f32,
            gradient_stride: u64,
            input_gradient: *mut f32,
            input_gradient_stride: u64,
            grad_weights: *mut f32,
            grad_bias: *mut f32,
            weights: *const f32,
            frames: u64,
            input_size: u64,
            output_size: u64,
        ) -> i32;
        pub fn bb5_conv2d_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            weights: *const f32,
            bias: *const f32,
            frames: u64,
            input_channels: u64,
            input_height: u64,
            input_width: u64,
            output_channels: u64,
            output_height: u64,
            output_width: u64,
            filter_height: u64,
            filter_width: u64,
            stride_height: u64,
            stride_width: u64,
            pad_y: u64,
            pad_x: u64,
        ) -> i32;
        pub fn bb5_conv2d_backward_f32(
            input: *const f32,
            input_stride: u64,
            gradient: *const f32,
            gradient_stride: u64,
            input_gradient: *mut f32,
            input_gradient_stride: u64,
            grad_weights: *mut f32,
            grad_bias: *mut f32,
            weights: *const f32,
            frames: u64,
            input_channels: u64,
            input_height: u64,
            input_width: u64,
            output_channels: u64,
            output_height: u64,
            output_width: u64,
            filter_height: u64,
            filter_width: u64,
            stride_height: u64,
            stride_width: u64,
            pad_y: u64,
            pad_x: u64,
        ) -> i32;
        pub fn bb5_adam_update_f32(
            table: *mut f32,
            gradient: *mut f32,
            first_moment: *mut f32,
            second_moment: *mut f32,
            size: u64,
            learning_rate: f32,
            beta1: f32,
            beta2: f32,
            correction1: f32,
            correction2: f32,
            epsilon: f32,
        ) -> i32;
        pub fn bb5_max_pooling2d_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            argmax: *mut f32,
            frames: u64,
            channels: u64,
            input_height: u64,
            input_width: u64,
            output_height: u64,
            output_width: u64,
            filter_height: u64,
            filter_width: u64,
        ) -> i32;
        pub fn bb5_relu_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            nodes: u64,
        ) -> i32;
        pub fn bb5_relu_backward_f32(
            input: *const f32,
            input_stride: u64,
            gradient: *const f32,
            gradient_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            nodes: u64,
        ) -> i32;
        pub fn bb5_max_pooling2d_backward_f32(
            gradient: *const f32,
            gradient_stride: u64,
            input_gradient: *mut f32,
            input_gradient_stride: u64,
            argmax: *const f32,
            frames: u64,
            channels: u64,
            input_height: u64,
            input_width: u64,
            output_height: u64,
            output_width: u64,
        ) -> i32;
    }
}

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
    Ok(tensor.to_vec()?.into_iter().map(|value| value as f32).collect())
}

pub struct DenseAffine {
    input_size: usize,
    output_size: usize,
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

    #[cfg(feature = "cuda")]
    pub(crate) fn adam_update_cuda(
        &mut self,
        m_weights: &Tensor,
        v_weights: &Tensor,
        m_bias: &Tensor,
        v_bias: &Tensor,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        correction1: f32,
        correction2: f32,
    ) -> Result<(), ModelError> {
        self.ensure_device_state()?;
        let update = |table: &Tensor, gradient: &Tensor, m: &Tensor, v: &Tensor, size: usize| {
            table.with_existing_device_mut_ptr(|table_ptr| {
                gradient.with_existing_device_mut_ptr(|gradient_ptr| {
                    m.with_existing_device_mut_ptr(|m_ptr| {
                        v.with_existing_device_mut_ptr(|v_ptr| {
                            let code = unsafe {
                                cuda_ops::bb5_adam_update_f32(
                                    table_ptr.cast(),
                                    gradient_ptr.cast(),
                                    m_ptr.cast(),
                                    v_ptr.cast(),
                                    size as u64,
                                    learning_rate,
                                    beta1,
                                    beta2,
                                    correction1,
                                    correction2,
                                    1.0e-7,
                                )
                            };
                            if code == 0 {
                                Ok(())
                            } else {
                                Err(TensorError::Cuda { code })
                            }
                        })
                    })
                })
            })
        };
        update(
            self.weights_device.as_ref().unwrap(),
            self.grad_weights_device.as_ref().unwrap(),
            m_weights,
            v_weights,
            self.weights.len(),
        )?;
        update(
            self.bias_device.as_ref().unwrap(),
            self.grad_bias_device.as_ref().unwrap(),
            m_bias,
            v_bias,
            self.bias.len(),
        )?;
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

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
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
            return self.forward(&device_input);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            self.ensure_device_state()?;
            let weights = self.weights_device.as_ref().unwrap();
            let bias = self.bias_device.as_ref().unwrap();
            let output = output_buffer(
                input.frame_size(),
                self.output_size,
                vec![0.0; input.frame_size() * self.output_size],
                true,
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
            self.cached_input = Some(input.deep_clone()?);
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
            return self.backward(&device_gradient);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() && gradient.is_device_available() {
            let weights = self.weights_device.as_ref().unwrap();
            let output_gradient = output_buffer(
                input.frame_size(),
                self.input_size,
                vec![0.0; input.frame_size() * self.input_size],
                true,
            )?;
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

/// CPU 2D convolution over `[channels, height, width]` node shapes.
pub struct Convolution2d {
    input_channels: usize,
    output_channels: usize,
    filter_height: usize,
    filter_width: usize,
    stride_height: usize,
    stride_width: usize,
    padding: String,
    weights: Vec<f32>,
    bias: Vec<f32>,
    grad_weights: Vec<f32>,
    grad_bias: Vec<f32>,
    input_shape: Option<[usize; 3]>,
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

impl Convolution2d {
    pub fn new(
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
    ) -> Result<Self, ModelError> {
        Self::with_stride(
            input_channels,
            output_channels,
            filter_height,
            filter_width,
            1,
            1,
            "valid",
        )
    }

    pub fn with_stride(
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
    ) -> Result<Self, ModelError> {
        if input_channels == 0
            || output_channels == 0
            || filter_height == 0
            || filter_width == 0
            || stride_height == 0
            || stride_width == 0
        {
            return Err(ModelError::InvalidParameter(
                "Convolution2d dimensions must be nonzero",
            ));
        }
        if padding != "valid" && padding != "same" {
            return Err(ModelError::InvalidParameter(
                "Convolution2d padding must be 'valid' or 'same'",
            ));
        }
        let weight_size = output_channels * input_channels * filter_height * filter_width;
        Ok(Self {
            input_channels,
            output_channels,
            filter_height,
            filter_width,
            stride_height,
            stride_width,
            padding: padding.to_owned(),
            weights: vec![0.0; weight_size],
            bias: vec![0.0; output_channels],
            grad_weights: vec![0.0; weight_size],
            grad_bias: vec![0.0; output_channels],
            input_shape: None,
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

    #[cfg(feature = "cuda")]
    pub(crate) fn adam_update_cuda(
        &mut self,
        m_weights: &Tensor,
        v_weights: &Tensor,
        m_bias: &Tensor,
        v_bias: &Tensor,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        correction1: f32,
        correction2: f32,
    ) -> Result<(), ModelError> {
        self.ensure_device_state()?;
        let update = |table: &Tensor, gradient: &Tensor, m: &Tensor, v: &Tensor, size: usize| {
            table.with_existing_device_mut_ptr(|table_ptr| {
                gradient.with_existing_device_mut_ptr(|gradient_ptr| {
                    m.with_existing_device_mut_ptr(|m_ptr| {
                        v.with_existing_device_mut_ptr(|v_ptr| {
                            let code = unsafe {
                                cuda_ops::bb5_adam_update_f32(
                                    table_ptr.cast(),
                                    gradient_ptr.cast(),
                                    m_ptr.cast(),
                                    v_ptr.cast(),
                                    size as u64,
                                    learning_rate,
                                    beta1,
                                    beta2,
                                    correction1,
                                    correction2,
                                    1.0e-7,
                                )
                            };
                            if code == 0 {
                                Ok(())
                            } else {
                                Err(TensorError::Cuda { code })
                            }
                        })
                    })
                })
            })
        };
        update(
            self.weights_device.as_ref().unwrap(),
            self.grad_weights_device.as_ref().unwrap(),
            m_weights,
            v_weights,
            self.weights.len(),
        )?;
        update(
            self.bias_device.as_ref().unwrap(),
            self.grad_bias_device.as_ref().unwrap(),
            m_bias,
            v_bias,
            self.bias.len(),
        )?;
        Ok(())
    }

    pub fn with_seed(
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
        seed: u64,
    ) -> Result<Self, ModelError> {
        let mut layer = Self::with_stride(
            input_channels,
            output_channels,
            filter_height,
            filter_width,
            stride_height,
            stride_width,
            padding,
        )?;
        let mut state = seed.max(1);
        let scale = (2.0 / (input_channels * filter_height * filter_width) as f32).sqrt();
        for value in &mut layer.weights {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) - 1) as f32;
            *value = (unit * 2.0 - 1.0) * scale;
        }
        Ok(layer)
    }

    pub fn output_shape(&self) -> Option<Vec<usize>> {
        self.input_shape.map(|[_, height, width]| {
            let (output_height, output_width) = self.output_dimensions(height, width);
            vec![self.output_channels, output_height, output_width]
        })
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
                "Convolution2d parameter length does not match layer shape",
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

    fn output_dimensions(&self, height: usize, width: usize) -> (usize, usize) {
        if self.padding == "same" {
            (
                height.div_ceil(self.stride_height),
                width.div_ceil(self.stride_width),
            )
        } else {
            (
                (height.saturating_sub(self.filter_height) + self.stride_height)
                    / self.stride_height,
                (width.saturating_sub(self.filter_width) + self.stride_width) / self.stride_width,
            )
        }
    }

    fn padding_before(&self, input: usize, filter: usize, stride: usize, output: usize) -> usize {
        if self.padding == "same" {
            let total = (output.saturating_sub(1) * stride + filter).saturating_sub(input);
            total / 2
        } else {
            0
        }
    }

    fn weight_index(&self, output: usize, input: usize, y: usize, x: usize) -> usize {
        (((output * self.input_channels + input) * self.filter_height + y) * self.filter_width) + x
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        if input.node_shape().len() != 3 || input.node_shape()[0] != self.input_channels {
            return Err(ModelError::ShapeMismatch);
        }
        let input_shape = [
            input.node_shape()[0],
            input.node_shape()[1],
            input.node_shape()[2],
        ];
        let (output_height, output_width) = self.output_dimensions(input_shape[1], input_shape[2]);
        if output_height == 0 || output_width == 0 {
            return Err(ModelError::ShapeMismatch);
        }
        let pad_y = self.padding_before(
            input_shape[1],
            self.filter_height,
            self.stride_height,
            output_height,
        );
        let pad_x = self.padding_before(
            input_shape[2],
            self.filter_width,
            self.stride_width,
            output_width,
        );
        #[cfg(feature = "cuda")]
        if !input.is_device_available() && self.weights_device.is_some() {
            let device_input = FrameBuffer::from_values(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                input.to_vec()?,
                false,
            )?;
            return self.forward(&device_input);
        }
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            self.ensure_device_state()?;
            let weights = self.weights_device.as_ref().unwrap();
            let bias = self.bias_device.as_ref().unwrap();
            let output = output_buffer_with_shape(
                input.frame_size(),
                vec![self.output_channels, output_height, output_width],
                vec![0.0; input.frame_size() * self.output_channels * output_height * output_width],
                true,
            )?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                    weights.with_device_ptr(|weights_ptr| {
                        bias.with_device_ptr(|bias_ptr| unsafe {
                            Ok(cuda_ops::bb5_conv2d_forward_f32(
                                input_ptr,
                                input_stride as u64,
                                output_ptr,
                                output_stride as u64,
                                weights_ptr.cast(),
                                bias_ptr.cast(),
                                input.frame_size() as u64,
                                self.input_channels as u64,
                                input_shape[1] as u64,
                                input_shape[2] as u64,
                                self.output_channels as u64,
                                output_height as u64,
                                output_width as u64,
                                self.filter_height as u64,
                                self.filter_width as u64,
                                self.stride_height as u64,
                                self.stride_width as u64,
                                pad_y as u64,
                                pad_x as u64,
                            ))
                        })
                    })
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            self.input_shape = Some(input_shape);
            self.cached_input = Some(input.deep_clone()?);
            return Ok(output);
        }
        let input_values = input.to_vec()?;
        let mut output = Vec::with_capacity(
            input.frame_size() * self.output_channels * output_height * output_width,
        );
        for frame in 0..input.frame_size() {
            for output_channel in 0..self.output_channels {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let mut value = self.bias[output_channel];
                        for input_channel in 0..self.input_channels {
                            for filter_y in 0..self.filter_height {
                                let y = output_y * self.stride_height + filter_y;
                                if y < pad_y || y - pad_y >= input_shape[1] {
                                    continue;
                                }
                                for filter_x in 0..self.filter_width {
                                    let x = output_x * self.stride_width + filter_x;
                                    if x < pad_x || x - pad_x >= input_shape[2] {
                                        continue;
                                    }
                                    let input_node = (input_channel * input_shape[1] + y - pad_y)
                                        * input_shape[2]
                                        + x
                                        - pad_x;
                                    value += self.weights[self.weight_index(
                                        output_channel,
                                        input_channel,
                                        filter_y,
                                        filter_x,
                                    )] * input_values
                                        [frame * input.node_size() + input_node]
                                        as f32;
                                }
                            }
                        }
                        output.push(value as f64);
                    }
                }
            }
        }
        self.input_shape = Some(input_shape);
        self.cached_input = Some(input.deep_clone()?);
        output_buffer_with_shape(
            input.frame_size(),
            vec![self.output_channels, output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    pub fn backward(&mut self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
        let input_shape = self.input_shape.ok_or(ModelError::MissingForwardState)?;
        let (output_height, output_width) = self.output_dimensions(input_shape[1], input_shape[2]);
        if gradient.frame_size() != input.frame_size()
            || gradient.node_shape() != [self.output_channels, output_height, output_width]
        {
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
            return self.backward(&device_gradient);
        }
        let pad_y = self.padding_before(
            input_shape[1],
            self.filter_height,
            self.stride_height,
            output_height,
        );
        let pad_x = self.padding_before(
            input_shape[2],
            self.filter_width,
            self.stride_width,
            output_width,
        );
        #[cfg(feature = "cuda")]
        if input.is_device_available() && gradient.is_device_available() {
            let weights = self.weights_device.as_ref().unwrap();
            let input_gradient = output_buffer_with_shape(
                input.frame_size(),
                input.node_shape().to_vec(),
                vec![0.0; input.frame_size() * input.node_size()],
                true,
            )?;
            let grad_weights = self.grad_weights_device.as_ref().unwrap();
            let grad_bias = self.grad_bias_device.as_ref().unwrap();
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                gradient.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                    input_gradient.with_f32_device_mut_ptr(
                        |input_gradient_ptr, input_gradient_stride| {
                            weights.with_device_ptr(|weights_ptr| {
                                grad_weights.with_existing_device_mut_ptr(|grad_weights_ptr| {
                                    grad_bias.with_existing_device_mut_ptr(|grad_bias_ptr| unsafe {
                                        Ok(cuda_ops::bb5_conv2d_backward_f32(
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
                                            self.input_channels as u64,
                                            input_shape[1] as u64,
                                            input_shape[2] as u64,
                                            self.output_channels as u64,
                                            output_height as u64,
                                            output_width as u64,
                                            self.filter_height as u64,
                                            self.filter_width as u64,
                                            self.stride_height as u64,
                                            self.stride_width as u64,
                                            pad_y as u64,
                                            pad_x as u64,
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
            return Ok(input_gradient);
        }
        let input_values = input.to_vec()?;
        let gradient_values = gradient.to_vec()?;
        let mut input_gradient = vec![0.0; input.frame_size() * input.node_size()];
        for frame in 0..input.frame_size() {
            for output_channel in 0..self.output_channels {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let output_node =
                            (output_channel * output_height + output_y) * output_width + output_x;
                        let dy = gradient_values[frame * gradient.node_size() + output_node] as f32;
                        self.grad_bias[output_channel] += dy;
                        for input_channel in 0..self.input_channels {
                            for filter_y in 0..self.filter_height {
                                let y = output_y * self.stride_height + filter_y;
                                if y < pad_y || y - pad_y >= input_shape[1] {
                                    continue;
                                }
                                for filter_x in 0..self.filter_width {
                                    let x = output_x * self.stride_width + filter_x;
                                    if x < pad_x || x - pad_x >= input_shape[2] {
                                        continue;
                                    }
                                    let input_node = (input_channel * input_shape[1] + y - pad_y)
                                        * input_shape[2]
                                        + x
                                        - pad_x;
                                    let weight_index = self.weight_index(
                                        output_channel,
                                        input_channel,
                                        filter_y,
                                        filter_x,
                                    );
                                    let value =
                                        input_values[frame * input.node_size() + input_node] as f32;
                                    self.grad_weights[weight_index] += dy * value;
                                    input_gradient[frame * input.node_size() + input_node] +=
                                        (dy * self.weights[weight_index]) as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            input_gradient,
            input.is_device_available(),
        )
    }
}

enum Layer {
    DenseAffine(DenseAffine),
    Convolution2d(Convolution2d),
    ReLU(ReLU),
    Sigmoid(Sigmoid),
    Softmax(Softmax),
    MaxPooling2d(MaxPooling2d),
    AveragePooling2d(AveragePooling2d),
    Reshape(Reshape),
    UpSampling2d(UpSampling2d),
}

struct AdamState {
    first_moment: Vec<f32>,
    second_moment: Vec<f32>,
    #[cfg(feature = "cuda")]
    first_moment_weights_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    second_moment_weights_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    first_moment_bias_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    second_moment_bias_device: Option<Tensor>,
}

/// Ordered model pipeline with reverse-order backpropagation.
pub struct Sequential {
    layers: Vec<Layer>,
    adam_step: usize,
    adam_states: Vec<Option<AdamState>>,
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            adam_step: 0,
            adam_states: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn add_dense(
        &mut self,
        input_size: usize,
        output_size: usize,
        seed: Option<u64>,
    ) -> Result<(), ModelError> {
        let layer = match seed {
            Some(seed) => DenseAffine::with_seed(input_size, output_size, seed)?,
            None => DenseAffine::new(input_size, output_size)?,
        };
        self.layers.push(Layer::DenseAffine(layer));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn add_convolution(
        &mut self,
        input_channels: usize,
        output_channels: usize,
        filter_height: usize,
        filter_width: usize,
        stride_height: usize,
        stride_width: usize,
        padding: &str,
        seed: Option<u64>,
    ) -> Result<(), ModelError> {
        let layer = match seed {
            Some(seed) => Convolution2d::with_seed(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
                seed,
            )?,
            None => Convolution2d::with_stride(
                input_channels,
                output_channels,
                filter_height,
                filter_width,
                stride_height,
                stride_width,
                padding,
            )?,
        };
        self.layers.push(Layer::Convolution2d(layer));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn add_relu(&mut self) {
        self.layers.push(Layer::ReLU(ReLU::new()));
        self.adam_states.push(None);
    }

    pub fn add_sigmoid(&mut self) {
        self.layers.push(Layer::Sigmoid(Sigmoid::new()));
        self.adam_states.push(None);
    }

    pub fn add_softmax(&mut self) {
        self.layers.push(Layer::Softmax(Softmax::new()));
        self.adam_states.push(None);
    }

    pub fn add_max_pooling(
        &mut self,
        filter_height: usize,
        filter_width: usize,
    ) -> Result<(), ModelError> {
        self.layers.push(Layer::MaxPooling2d(MaxPooling2d::new(
            filter_height,
            filter_width,
        )?));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn add_average_pooling(
        &mut self,
        filter_height: usize,
        filter_width: usize,
    ) -> Result<(), ModelError> {
        self.layers
            .push(Layer::AveragePooling2d(AveragePooling2d::new(
                filter_height,
                filter_width,
            )?));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn add_reshape(&mut self, target_shape: Vec<usize>) -> Result<(), ModelError> {
        self.layers
            .push(Layer::Reshape(Reshape::new(target_shape)?));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn add_upsampling(
        &mut self,
        scale_height: usize,
        scale_width: usize,
    ) -> Result<(), ModelError> {
        self.layers.push(Layer::UpSampling2d(UpSampling2d::new(
            scale_height,
            scale_width,
        )?));
        self.adam_states.push(None);
        Ok(())
    }

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        let mut value = input.deep_clone()?;
        for layer in &mut self.layers {
            value = match layer {
                Layer::DenseAffine(layer) => layer.forward(&value)?,
                Layer::Convolution2d(layer) => layer.forward(&value)?,
                Layer::ReLU(layer) => layer.forward(&value)?,
                Layer::Sigmoid(layer) => layer.forward(&value)?,
                Layer::Softmax(layer) => layer.forward(&value)?,
                Layer::MaxPooling2d(layer) => layer.forward(&value)?,
                Layer::AveragePooling2d(layer) => layer.forward(&value)?,
                Layer::Reshape(layer) => layer.forward(&value)?,
                Layer::UpSampling2d(layer) => layer.forward(&value)?,
            };
        }
        Ok(value)
    }

    pub fn backward(&mut self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        let mut value = gradient.deep_clone()?;
        for layer in self.layers.iter_mut().rev() {
            value = match layer {
                Layer::DenseAffine(layer) => layer.backward(&value)?,
                Layer::Convolution2d(layer) => layer.backward(&value)?,
                Layer::ReLU(layer) => layer.backward(&value)?,
                Layer::Sigmoid(layer) => layer.backward(&value)?,
                Layer::Softmax(layer) => layer.backward(&value)?,
                Layer::MaxPooling2d(layer) => layer.backward(&value)?,
                Layer::AveragePooling2d(layer) => layer.backward(&value)?,
                Layer::Reshape(layer) => layer.backward(&value)?,
                Layer::UpSampling2d(layer) => layer.backward(&value)?,
            };
        }
        Ok(value)
    }

    pub fn zero_grad(&mut self) {
        for layer in &mut self.layers {
            match layer {
                Layer::DenseAffine(layer) => layer.zero_grad(),
                Layer::Convolution2d(layer) => layer.zero_grad(),
                Layer::ReLU(_)
                | Layer::Sigmoid(_)
                | Layer::Softmax(_)
                | Layer::MaxPooling2d(_)
                | Layer::AveragePooling2d(_)
                | Layer::Reshape(_)
                | Layer::UpSampling2d(_) => {}
            }
        }
    }

    pub fn step(&mut self, learning_rate: f32) -> Result<(), ModelError> {
        for layer in &mut self.layers {
            match layer {
                Layer::DenseAffine(layer) => layer.step(learning_rate)?,
                Layer::Convolution2d(layer) => layer.step(learning_rate)?,
                Layer::ReLU(_)
                | Layer::Sigmoid(_)
                | Layer::Softmax(_)
                | Layer::MaxPooling2d(_)
                | Layer::AveragePooling2d(_)
                | Layer::Reshape(_)
                | Layer::UpSampling2d(_) => {}
            }
        }
        Ok(())
    }

    pub fn step_adam(
        &mut self,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
    ) -> Result<(), ModelError> {
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(ModelError::InvalidParameter(
                "Adam beta values must be between 0 and 1",
            ));
        }
        if self.adam_states.len() != self.layers.len() {
            self.adam_states.resize_with(self.layers.len(), || None);
        }
        self.adam_step = self.adam_step.saturating_add(1);
        let correction1 = 1.0 - beta1.powi(self.adam_step as i32);
        let correction2 = 1.0 - beta2.powi(self.adam_step as i32);
        let epsilon = 1.0e-7;

        for index in 0..self.layers.len() {
            let parameter_count = match &self.layers[index] {
                Layer::DenseAffine(layer) => layer.weights.len() + layer.bias.len(),
                Layer::Convolution2d(layer) => layer.weights.len() + layer.bias.len(),
                _ => continue,
            };
            let state = self.adam_states[index].get_or_insert_with(|| AdamState {
                first_moment: vec![0.0; parameter_count],
                second_moment: vec![0.0; parameter_count],
                #[cfg(feature = "cuda")]
                first_moment_weights_device: None,
                #[cfg(feature = "cuda")]
                second_moment_weights_device: None,
                #[cfg(feature = "cuda")]
                first_moment_bias_device: None,
                #[cfg(feature = "cuda")]
                second_moment_bias_device: None,
            });
            if state.first_moment.len() != parameter_count {
                state.first_moment = vec![0.0; parameter_count];
                state.second_moment = vec![0.0; parameter_count];
            }
            #[cfg(feature = "cuda")]
            {
                let mut gpu_updated = false;
                match &mut self.layers[index] {
                    Layer::DenseAffine(layer) if layer.weights_device.is_some() => {
                        if state.first_moment_weights_device.is_none() {
                            let first_weights = Tensor::with_dtype(
                                vec![layer.weights.len()],
                                DType::F32,
                                false,
                            )?;
                            first_weights.fill(0.0)?;
                            state.first_moment_weights_device = Some(first_weights);
                            let second_weights = Tensor::with_dtype(
                                vec![layer.weights.len()],
                                DType::F32,
                                false,
                            )?;
                            second_weights.fill(0.0)?;
                            state.second_moment_weights_device = Some(second_weights);
                            let first_bias = Tensor::with_dtype(
                                vec![layer.bias.len()],
                                DType::F32,
                                false,
                            )?;
                            first_bias.fill(0.0)?;
                            state.first_moment_bias_device = Some(first_bias);
                            let second_bias = Tensor::with_dtype(
                                vec![layer.bias.len()],
                                DType::F32,
                                false,
                            )?;
                            second_bias.fill(0.0)?;
                            state.second_moment_bias_device = Some(second_bias);
                        }
                        layer.adam_update_cuda(
                            state.first_moment_weights_device.as_ref().unwrap(),
                            state.second_moment_weights_device.as_ref().unwrap(),
                            state.first_moment_bias_device.as_ref().unwrap(),
                            state.second_moment_bias_device.as_ref().unwrap(),
                            learning_rate,
                            beta1,
                            beta2,
                            correction1,
                            correction2,
                        )?;
                        gpu_updated = true;
                    }
                    Layer::Convolution2d(layer) if layer.weights_device.is_some() => {
                        if state.first_moment_weights_device.is_none() {
                            let first_weights = Tensor::with_dtype(
                                vec![layer.weights.len()],
                                DType::F32,
                                false,
                            )?;
                            first_weights.fill(0.0)?;
                            state.first_moment_weights_device = Some(first_weights);
                            let second_weights = Tensor::with_dtype(
                                vec![layer.weights.len()],
                                DType::F32,
                                false,
                            )?;
                            second_weights.fill(0.0)?;
                            state.second_moment_weights_device = Some(second_weights);
                            let first_bias = Tensor::with_dtype(
                                vec![layer.bias.len()],
                                DType::F32,
                                false,
                            )?;
                            first_bias.fill(0.0)?;
                            state.first_moment_bias_device = Some(first_bias);
                            let second_bias = Tensor::with_dtype(
                                vec![layer.bias.len()],
                                DType::F32,
                                false,
                            )?;
                            second_bias.fill(0.0)?;
                            state.second_moment_bias_device = Some(second_bias);
                        }
                        layer.adam_update_cuda(
                            state.first_moment_weights_device.as_ref().unwrap(),
                            state.second_moment_weights_device.as_ref().unwrap(),
                            state.first_moment_bias_device.as_ref().unwrap(),
                            state.second_moment_bias_device.as_ref().unwrap(),
                            learning_rate,
                            beta1,
                            beta2,
                            correction1,
                            correction2,
                        )?;
                        gpu_updated = true;
                    }
                    _ => {}
                }
                if gpu_updated {
                    continue;
                }
            }
            // Host path: the layer has no device state, so the host copies
            // are authoritative.
            let (parameters, gradients) = match &self.layers[index] {
                Layer::DenseAffine(layer) => (
                    [layer.weights.as_slice(), layer.bias.as_slice()].concat(),
                    [layer.grad_weights.as_slice(), layer.grad_bias.as_slice()].concat(),
                ),
                Layer::Convolution2d(layer) => (
                    [layer.weights.as_slice(), layer.bias.as_slice()].concat(),
                    [layer.grad_weights.as_slice(), layer.grad_bias.as_slice()].concat(),
                ),
                _ => unreachable!(),
            };
            let mut updated = parameters;
            for parameter_index in 0..updated.len() {
                let gradient = gradients[parameter_index];
                state.first_moment[parameter_index] =
                    beta1 * state.first_moment[parameter_index] + (1.0 - beta1) * gradient;
                state.second_moment[parameter_index] = beta2 * state.second_moment[parameter_index]
                    + (1.0 - beta2) * gradient * gradient;
                let first = state.first_moment[parameter_index] / correction1;
                let second = (state.second_moment[parameter_index] / correction2).sqrt();
                updated[parameter_index] -= learning_rate * first / (second + epsilon);
            }
            let split = match &self.layers[index] {
                Layer::DenseAffine(layer) => layer.weights.len(),
                Layer::Convolution2d(layer) => layer.weights.len(),
                _ => unreachable!(),
            };
            match &mut self.layers[index] {
                Layer::DenseAffine(layer) => {
                    layer.set_parameters(updated[..split].to_vec(), updated[split..].to_vec())?
                }
                Layer::Convolution2d(layer) => {
                    layer.set_parameters(updated[..split].to_vec(), updated[split..].to_vec())?
                }
                _ => unreachable!(),
            }
        }
        Ok(())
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
            self.cached_input = Some(input.deep_clone()?);
            return Ok(output);
        }
        let values = input
            .to_vec()?
            .into_iter()
            .map(|value| value.max(0.0))
            .collect();
        self.cached_input = Some(input.deep_clone()?);
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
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
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            let device_gradient = if gradient.is_device_available() {
                gradient.deep_clone()?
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

/// 2D max pooling over a `[channels, height, width]` node shape.
pub struct MaxPooling2d {
    filter_height: usize,
    filter_width: usize,
    input_shape: Option<[usize; 3]>,
    cached_input: Option<FrameBuffer>,
    argmax: Option<Vec<usize>>,
    #[cfg(feature = "cuda")]
    argmax_device: Option<Tensor>,
}

impl MaxPooling2d {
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
            argmax: None,
            #[cfg(feature = "cuda")]
            argmax_device: None,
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

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
        let shape = input.node_shape();
        if shape.len() != 3 {
            return Err(ModelError::InvalidParameter(
                "MaxPooling2d requires node shape [channels, height, width]",
            ));
        }
        let input_shape = [shape[0], shape[1], shape[2]];
        let output_height = input_shape[1].div_ceil(self.filter_height);
        let output_width = input_shape[2].div_ceil(self.filter_width);
        #[cfg(feature = "cuda")]
        if input.is_device_available() {
            let output_nodes = input_shape[0] * output_height * output_width;
            let output = output_buffer_with_shape(
                input.frame_size(),
                vec![input_shape[0], output_height, output_width],
                vec![0.0; input.frame_size() * output_nodes],
                true,
            )?;
            let argmax_device =
                Tensor::with_dtype(vec![input.frame_size() * output_nodes], DType::F32, false)?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                    argmax_device.with_existing_device_mut_ptr(|argmax_ptr| unsafe {
                        Ok(cuda_ops::bb5_max_pooling2d_forward_f32(
                            input_ptr,
                            input_stride as u64,
                            output_ptr,
                            output_stride as u64,
                            argmax_ptr.cast(),
                            input.frame_size() as u64,
                            input_shape[0] as u64,
                            input_shape[1] as u64,
                            input_shape[2] as u64,
                            output_height as u64,
                            output_width as u64,
                            self.filter_height as u64,
                            self.filter_width as u64,
                        ))
                    })
                })
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            self.input_shape = Some(input_shape);
            self.cached_input = Some(input.deep_clone()?);
            self.argmax = None;
            self.argmax_device = Some(argmax_device);
            return Ok(output);
        }
        let values = input.to_vec()?;
        let mut output =
            Vec::with_capacity(input.frame_size() * input_shape[0] * output_height * output_width);
        let mut argmax = Vec::with_capacity(output.capacity());
        for frame in 0..input.frame_size() {
            for channel in 0..input_shape[0] {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let mut best = f64::NEG_INFINITY;
                        let mut best_node = 0;
                        let y_start = output_y * self.filter_height;
                        let x_start = output_x * self.filter_width;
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
                                let value = values[frame * input.node_size() + node];
                                if value > best {
                                    best = value;
                                    best_node = node;
                                }
                            }
                        }
                        output.push(best);
                        argmax.push(best_node);
                    }
                }
            }
        }
        self.input_shape = Some(input_shape);
        self.cached_input = Some(input.deep_clone()?);
        self.argmax = Some(argmax);
        #[cfg(feature = "cuda")]
        {
            self.argmax_device = None;
        }
        output_buffer_with_shape(
            input.frame_size(),
            vec![input_shape[0], output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
        #[cfg(feature = "cuda")]
        if input.is_device_available() && gradient.is_device_available() {
            let argmax_device = self
                .argmax_device
                .as_ref()
                .ok_or(ModelError::MissingForwardState)?;
            let input_gradient = output_buffer_with_shape(
                input.frame_size(),
                input.node_shape().to_vec(),
                vec![0.0; input.frame_size() * input.node_size()],
                true,
            )?;
            let code = gradient.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                input_gradient.with_f32_device_mut_ptr(
                    |input_gradient_ptr, input_gradient_stride| {
                        argmax_device.with_device_ptr(|argmax_ptr| unsafe {
                            Ok(cuda_ops::bb5_max_pooling2d_backward_f32(
                                gradient_ptr,
                                gradient_stride as u64,
                                input_gradient_ptr,
                                input_gradient_stride as u64,
                                argmax_ptr.cast(),
                                input.frame_size() as u64,
                                input_shape[0] as u64,
                                input_shape[1] as u64,
                                input_shape[2] as u64,
                                output_height as u64,
                                output_width as u64,
                            ))
                        })
                    },
                )
            })?;
            if code != 0 {
                return Err(ModelError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(input_gradient);
        }
        let argmax = self
            .argmax
            .as_ref()
            .ok_or(ModelError::MissingForwardState)?;
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        for (index, gradient) in gradient.to_vec()?.into_iter().enumerate() {
            let frame = index / (input_shape[0] * output_height * output_width);
            let node = argmax[index];
            values[frame * input.node_size() + node] += gradient;
        }
        output_buffer_with_shape(
            input.frame_size(),
            input.node_shape().to_vec(),
            values,
            input.is_device_available(),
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

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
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
        self.cached_input = Some(input.deep_clone()?);
        output_buffer_with_shape(
            input.frame_size(),
            vec![input_shape[0], output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
        gradient.reshape(input_shape.clone()).map_err(ModelError::from)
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

    pub fn forward(&mut self, input: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
        require_f32(input)?;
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
        self.cached_input = Some(input.deep_clone()?);
        output_buffer_with_shape(
            input.frame_size(),
            vec![input_shape[0], output_height, output_width],
            output,
            input.is_device_available(),
        )
    }

    pub fn backward(&self, gradient: &FrameBuffer) -> Result<FrameBuffer, ModelError> {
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
            layer.gradients().unwrap().0,
            &[998.0, 1996.0, 2042.0, 4084.0, 3491.0, 6982.0]
        );
    }

    #[test]
    fn convolution_matches_binarybrain4_reference_and_backward() {
        let mut convolution = Convolution2d::new(1, 1, 2, 2).unwrap();
        convolution
            .set_parameters(vec![0.1, 0.2, 0.3, 0.4], vec![0.321])
            .unwrap();
        let input = FrameBuffer::from_values(
            1,
            vec![1, 3, 3],
            DType::F32,
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            true,
        )
        .unwrap();
        let output = convolution.forward(&input).unwrap();
        assert_eq!(output.node_shape(), &[1, 2, 2]);
        let expected = vec![
            0.321 + 0.1 * 0.1 + 0.2 * 0.2 + 0.3 * 0.4 + 0.4 * 0.5,
            0.321 + 0.1 * 0.2 + 0.2 * 0.3 + 0.3 * 0.5 + 0.4 * 0.6,
            0.321 + 0.1 * 0.4 + 0.2 * 0.5 + 0.3 * 0.7 + 0.4 * 0.8,
            0.321 + 0.1 * 0.5 + 0.2 * 0.6 + 0.3 * 0.8 + 0.4 * 0.9,
        ];
        for (actual, expected) in output.to_vec().unwrap().into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1.0e-6);
        }

        let gradient =
            FrameBuffer::from_values(1, vec![1, 2, 2], DType::F32, vec![1.0; 4], true).unwrap();
        let input_gradient = convolution.backward(&gradient).unwrap().to_vec().unwrap();
        for (actual, expected) in input_gradient
            .into_iter()
            .zip([0.1, 0.3, 0.2, 0.4, 1.0, 0.6, 0.3, 0.7, 0.4])
        {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        for (actual, expected) in convolution
            .gradients().unwrap()
            .0
            .iter()
            .copied()
            .zip([1.2, 1.6, 2.4, 2.8])
        {
            assert!((actual - expected).abs() < 1.0e-5);
        }
        assert!((convolution.gradients().unwrap().1[0] - 4.0).abs() < 1.0e-6);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_adam_matches_cpu_for_dense_and_convolution() {
        let cpu_input =
            FrameBuffer::from_values(2, vec![2], DType::F32, vec![1.0, 2.0, 3.0, 4.0], true)
                .unwrap();
        let gpu_input =
            FrameBuffer::from_values(2, vec![2], DType::F32, vec![1.0, 2.0, 3.0, 4.0], false)
                .unwrap();
        if !gpu_input.is_device_available() {
            return;
        }
        let gradients = vec![0.5, -0.25, 0.75, -0.5];
        let mut cpu = DenseAffine::new(2, 2).unwrap();
        let mut gpu = DenseAffine::new(2, 2).unwrap();
        let weights = vec![0.2, -0.3, 0.4, 0.1];
        let bias = vec![0.05, -0.02];
        cpu.set_parameters(weights.clone(), bias.clone()).unwrap();
        gpu.set_parameters(weights, bias).unwrap();
        let mut cpu_model = Sequential {
            layers: vec![Layer::DenseAffine(cpu)],
            adam_step: 0,
            adam_states: vec![None],
        };
        let mut gpu_model = Sequential {
            layers: vec![Layer::DenseAffine(gpu)],
            adam_step: 0,
            adam_states: vec![None],
        };
        for _ in 0..2 {
            cpu_model.zero_grad();
            gpu_model.zero_grad();
            cpu_model.forward(&cpu_input).unwrap();
            gpu_model.forward(&gpu_input).unwrap();
            let cpu_gradient =
                FrameBuffer::from_values(2, vec![2], DType::F32, gradients.clone(), true).unwrap();
            let gpu_gradient =
                FrameBuffer::from_values(2, vec![2], DType::F32, gradients.clone(), false).unwrap();
            cpu_model.backward(&cpu_gradient).unwrap();
            gpu_model.backward(&gpu_gradient).unwrap();
            cpu_model.step_adam(0.01, 0.9, 0.999).unwrap();
            gpu_model.step_adam(0.01, 0.9, 0.999).unwrap();
        }
        let cpu_output = cpu_model.forward(&cpu_input).unwrap().to_vec().unwrap();
        let gpu_output = gpu_model.forward(&gpu_input).unwrap().to_vec().unwrap();
        for (cpu, gpu) in cpu_output.into_iter().zip(gpu_output) {
            assert!((cpu - gpu).abs() < 2.0e-5, "{cpu} != {gpu}");
        }

        let cpu_input = FrameBuffer::from_values(
            1,
            vec![1, 3, 3],
            DType::F32,
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            true,
        )
        .unwrap();
        let gpu_input = FrameBuffer::from_values(
            1,
            vec![1, 3, 3],
            DType::F32,
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            false,
        )
        .unwrap();
        let mut cpu = Convolution2d::new(1, 1, 2, 2).unwrap();
        let mut gpu = Convolution2d::new(1, 1, 2, 2).unwrap();
        cpu.set_parameters(vec![0.1, 0.2, -0.1, 0.3], vec![0.05])
            .unwrap();
        gpu.set_parameters(vec![0.1, 0.2, -0.1, 0.3], vec![0.05])
            .unwrap();
        let mut cpu_model = Sequential {
            layers: vec![Layer::Convolution2d(cpu)],
            adam_step: 0,
            adam_states: vec![None],
        };
        let mut gpu_model = Sequential {
            layers: vec![Layer::Convolution2d(gpu)],
            adam_step: 0,
            adam_states: vec![None],
        };
        let gradient = vec![0.5, -0.25, 0.75, -0.5];
        cpu_model.forward(&cpu_input).unwrap();
        gpu_model.forward(&gpu_input).unwrap();
        cpu_model
            .backward(
                &FrameBuffer::from_values(1, vec![1, 2, 2], DType::F32, gradient.clone(), true)
                    .unwrap(),
            )
            .unwrap();
        gpu_model
            .backward(
                &FrameBuffer::from_values(1, vec![1, 2, 2], DType::F32, gradient, false).unwrap(),
            )
            .unwrap();
        cpu_model.step_adam(0.01, 0.9, 0.999).unwrap();
        gpu_model.step_adam(0.01, 0.9, 0.999).unwrap();
        let cpu_output = cpu_model.forward(&cpu_input).unwrap().to_vec().unwrap();
        let gpu_output = gpu_model.forward(&gpu_input).unwrap().to_vec().unwrap();
        for (cpu, gpu) in cpu_output.into_iter().zip(gpu_output) {
            assert!((cpu - gpu).abs() < 2.0e-5, "{cpu} != {gpu}");
        }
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
        cpu.set_parameters(parameters.0.clone(), parameters.1.clone()).unwrap();
        gpu.set_parameters(parameters.0, parameters.1).unwrap();
        for (values, gradient_values) in inputs.iter().zip(output_gradients.iter()) {
            let cpu_input = FrameBuffer::from_values(
                2, vec![2], DType::F32, values.clone(), true,
            ).unwrap();
            let gpu_input = FrameBuffer::from_values(
                2, vec![2], DType::F32, values.clone(), false,
            ).unwrap();
            if !gpu_input.is_device_available() {
                return;
            }
            cpu.zero_grad();
            gpu.zero_grad();
            cpu.forward(&cpu_input).unwrap();
            gpu.forward(&gpu_input).unwrap();
            let cpu_gradient = FrameBuffer::from_values(
                2, vec![2], DType::F32, gradient_values.clone(), true,
            ).unwrap();
            let gpu_gradient = FrameBuffer::from_values(
                2, vec![2], DType::F32, gradient_values.clone(), false,
            ).unwrap();
            cpu.backward(&cpu_gradient).unwrap();
            gpu.backward(&gpu_gradient).unwrap();
            let gpu_weights = gpu.grad_weights_device.as_ref().unwrap().to_vec().unwrap();
            let gpu_bias = gpu.grad_bias_device.as_ref().unwrap().to_vec().unwrap();
            for (actual, expected) in gpu_weights.iter().zip(cpu.grad_weights.iter()) {
                assert!((actual - *expected as f64).abs() < 1.0e-5, "{actual} != {expected}");
            }
            for (actual, expected) in gpu_bias.iter().zip(cpu.grad_bias.iter()) {
                assert!((actual - *expected as f64).abs() < 1.0e-5, "{actual} != {expected}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_convolution_gradients_match_cpu_across_batches() {
            let inputs = [
                vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                vec![-0.2, 0.5, 1.0, 0.25, -0.75, 0.4, 0.8, 0.1, -0.3],
                vec![1.0, -0.5, 0.25, 0.75, 0.2, -0.1, 0.6, 0.9, -0.8],
            ];
            let output_gradients = [
                vec![0.5, -0.25, 0.75, -0.5],
                vec![-0.2, 0.4, -0.6, 0.8],
                vec![0.1, 0.3, -0.7, 0.2],
            ];
            let mut cpu = Convolution2d::new(1, 1, 2, 2).unwrap();
            let mut gpu = Convolution2d::new(1, 1, 2, 2).unwrap();
            let parameters = (vec![0.1, 0.2, -0.1, 0.3], vec![0.05]);
            cpu.set_parameters(parameters.0.clone(), parameters.1.clone()).unwrap();
            gpu.set_parameters(parameters.0, parameters.1).unwrap();
            for (values, gradient_values) in inputs.iter().zip(output_gradients.iter()) {
                let cpu_input = FrameBuffer::from_values(
                    1, vec![1, 3, 3], DType::F32, values.clone(), true,
                ).unwrap();
                let gpu_input = FrameBuffer::from_values(
                    1, vec![1, 3, 3], DType::F32, values.clone(), false,
                ).unwrap();
                if !gpu_input.is_device_available() {
                    return;
                }
                cpu.zero_grad();
                gpu.zero_grad();
                cpu.forward(&cpu_input).unwrap();
                gpu.forward(&gpu_input).unwrap();
                let cpu_gradient = FrameBuffer::from_values(
                    1, vec![1, 2, 2], DType::F32, gradient_values.clone(), true,
                ).unwrap();
                let gpu_gradient = FrameBuffer::from_values(
                    1, vec![1, 2, 2], DType::F32, gradient_values.clone(), false,
                ).unwrap();
                cpu.backward(&cpu_gradient).unwrap();
                gpu.backward(&gpu_gradient).unwrap();
                let gpu_weights = gpu.grad_weights_device.as_ref().unwrap().to_vec().unwrap();
                let gpu_bias = gpu.grad_bias_device.as_ref().unwrap().to_vec().unwrap();
                for (actual, expected) in gpu_weights.iter().zip(cpu.grad_weights.iter()) {
                    assert!((actual - *expected as f64).abs() < 1.0e-5, "{actual} != {expected}");
                }
                for (actual, expected) in gpu_bias.iter().zip(cpu.grad_bias.iter()) {
                    assert!((actual - *expected as f64).abs() < 1.0e-5, "{actual} != {expected}");
                }
            }
        }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_sequential_adam_matches_cpu_across_batches() {
            let mut cpu_layer = DenseAffine::new(2, 2).unwrap();
            let mut gpu_layer = DenseAffine::new(2, 2).unwrap();
            cpu_layer
                .set_parameters(vec![0.2, -0.3, 0.4, 0.1], vec![0.05, -0.02])
                .unwrap();
            gpu_layer
                .set_parameters(vec![0.2, -0.3, 0.4, 0.1], vec![0.05, -0.02])
                .unwrap();
            let mut cpu = Sequential {
                layers: vec![Layer::DenseAffine(cpu_layer)],
                adam_step: 0,
                adam_states: vec![None],
            };
            let mut gpu = Sequential {
                layers: vec![Layer::DenseAffine(gpu_layer)],
                adam_step: 0,
                adam_states: vec![None],
            };
            let batches = [
                (vec![1.0, 2.0, 3.0, 4.0], vec![0.5, -0.25, 0.75, -0.5]),
                (vec![-1.0, 0.5, 2.0, -3.0], vec![-0.2, 0.4, -0.6, 0.8]),
                (vec![0.25, -2.0, 1.5, 0.75], vec![0.1, 0.3, -0.7, 0.2]),
            ];
            for (values, gradient_values) in batches {
                let cpu_input =
                    FrameBuffer::from_values(2, vec![2], DType::F32, values.clone(), true).unwrap();
                let gpu_input =
                    FrameBuffer::from_values(2, vec![2], DType::F32, values, false).unwrap();
                if !gpu_input.is_device_available() {
                    return;
                }
                cpu.zero_grad();
                gpu.zero_grad();
                cpu.forward(&cpu_input).unwrap();
                gpu.forward(&gpu_input).unwrap();
                let cpu_gradient = FrameBuffer::from_values(
                    2, vec![2], DType::F32, gradient_values.clone(), true,
                ).unwrap();
                let gpu_gradient =
                    FrameBuffer::from_values(2, vec![2], DType::F32, gradient_values, false).unwrap();
                cpu.backward(&cpu_gradient).unwrap();
                gpu.backward(&gpu_gradient).unwrap();
                cpu.step_adam(0.001, 0.9, 0.999).unwrap();
                gpu.step_adam(0.001, 0.9, 0.999).unwrap();
                let cpu_output = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
                let gpu_output = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
                for (actual, expected) in gpu_output.iter().zip(cpu_output.iter()) {
                    assert!((actual - expected).abs() < 2.0e-4, "{actual} != {expected}");
                }
            }
        }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_sequential_dense_relu_adam_matches_cpu() {
            let mut cpu = Sequential::new();
            let mut gpu = Sequential::new();
            cpu.add_dense(2, 3, Some(11)).unwrap();
            cpu.add_relu();
            cpu.add_dense(3, 2, Some(17)).unwrap();
            gpu.add_dense(2, 3, Some(11)).unwrap();
            gpu.add_relu();
            gpu.add_dense(3, 2, Some(17)).unwrap();
            let batches = [
                (vec![1.0, 0.5, -0.5, 2.0], vec![0.4, -0.2, 0.1, -0.3]),
                (vec![-1.0, 2.0, 0.25, -0.75], vec![-0.1, 0.5, -0.4, 0.2]),
                (vec![2.0, -1.5, 0.75, 0.5], vec![0.2, -0.6, 0.3, -0.1]),
            ];
            for (values, gradient_values) in batches {
                let cpu_input =
                    FrameBuffer::from_values(2, vec![2], DType::F32, values.clone(), true).unwrap();
                let gpu_input =
                    FrameBuffer::from_values(2, vec![2], DType::F32, values, false).unwrap();
                if !gpu_input.is_device_available() {
                    return;
                }
                cpu.zero_grad();
                gpu.zero_grad();
                let cpu_output = cpu.forward(&cpu_input).unwrap();
                let gpu_output = gpu.forward(&gpu_input).unwrap();
                let cpu_gradient =
                    FrameBuffer::from_values(2, vec![2], DType::F32, gradient_values.clone(), true)
                        .unwrap();
                let gpu_gradient =
                    FrameBuffer::from_values(2, vec![2], DType::F32, gradient_values, false).unwrap();
                cpu.backward(&cpu_gradient).unwrap();
                gpu.backward(&gpu_gradient).unwrap();
                cpu.step_adam(0.001, 0.9, 0.999).unwrap();
                gpu.step_adam(0.001, 0.9, 0.999).unwrap();
                let cpu_next = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
                let gpu_next = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
                let gpu_host_next = gpu.forward(&cpu_input).unwrap().to_vec().unwrap();
                for (actual, expected) in gpu_next.iter().zip(cpu_next.iter()) {
                    assert!((actual - expected).abs() < 5.0e-5, "{actual} != {expected}");
                }
                for (actual, expected) in gpu_host_next.iter().zip(cpu_next.iter()) {
                    assert!((actual - expected).abs() < 5.0e-5, "{actual} != {expected}");
                }
                let _ = (cpu_output, gpu_output);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cnn_sequential_adam_matches_cpu() {
        let mut cpu = Sequential::new();
        let mut gpu = Sequential::new();
        cpu.add_convolution(1, 2, 3, 3, 1, 1, "valid", Some(3)).unwrap();
        cpu.add_relu();
        cpu.add_max_pooling(2, 2).unwrap();
        cpu.add_convolution(2, 2, 3, 3, 1, 1, "valid", Some(4)).unwrap();
        cpu.add_relu();
        cpu.add_max_pooling(2, 2).unwrap();
        cpu.add_reshape(vec![72]).unwrap();
        cpu.add_dense(72, 2, Some(5)).unwrap();
        gpu.add_convolution(1, 2, 3, 3, 1, 1, "valid", Some(3)).unwrap();
        gpu.add_relu();
        gpu.add_max_pooling(2, 2).unwrap();
        gpu.add_convolution(2, 2, 3, 3, 1, 1, "valid", Some(4)).unwrap();
        gpu.add_relu();
        gpu.add_max_pooling(2, 2).unwrap();
        gpu.add_reshape(vec![72]).unwrap();
        gpu.add_dense(72, 2, Some(5)).unwrap();
        let batches: [(Vec<f64>, Vec<f64>); 2] = [
            (
                (0..784).map(|i| (i % 23) as f64 / 23.0).collect(),
                vec![0.4, -0.2],
            ),
            (
                (0..784)
                    .map(|i| ((i * 7) % 29) as f64 / 29.0 - 0.5)
                    .collect(),
                vec![-0.1, 0.5],
            ),
        ];
        for (values, gradient_values) in batches {
            let cpu_input =
                FrameBuffer::from_values(1, vec![1, 28, 28], DType::F32, values.clone(), true)
                    .unwrap();
            let gpu_input =
                FrameBuffer::from_values(1, vec![1, 28, 28], DType::F32, values, false).unwrap();
            if !gpu_input.is_device_available() {
                return;
            }
            cpu.zero_grad();
            gpu.zero_grad();
            cpu.forward(&cpu_input).unwrap();
            gpu.forward(&gpu_input).unwrap();
            let cpu_gradient =
                FrameBuffer::from_values(1, vec![2], DType::F32, gradient_values.clone(), true)
                    .unwrap();
            let gpu_gradient =
                FrameBuffer::from_values(1, vec![2], DType::F32, gradient_values, false).unwrap();
            cpu.backward(&cpu_gradient).unwrap();
            gpu.backward(&gpu_gradient).unwrap();
            cpu.step_adam(0.001, 0.9, 0.999).unwrap();
            gpu.step_adam(0.001, 0.9, 0.999).unwrap();
            let cpu_output = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
            let gpu_output = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
            for (actual, expected) in gpu_output.iter().zip(cpu_output.iter()) {
                assert!((actual - expected).abs() < 5.0e-5, "{actual} != {expected}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cnn_training_with_softmax_loss_matches_cpu() {
        let mut cpu = Sequential::new();
        let mut gpu = Sequential::new();
        for model in [&mut cpu, &mut gpu] {
            model.add_convolution(1, 2, 3, 3, 1, 1, "valid", Some(3)).unwrap();
            model.add_relu();
            model.add_max_pooling(2, 2).unwrap();
            model.add_reshape(vec![2]).unwrap();
            model.add_dense(2, 2, Some(5)).unwrap();
        }
        let values = vec![
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4,
            1.5, 1.6,
        ];
        let cpu_input =
            FrameBuffer::from_values(1, vec![1, 4, 4], DType::F32, values.clone(), true).unwrap();
        let gpu_input =
            FrameBuffer::from_values(1, vec![1, 4, 4], DType::F32, values, false).unwrap();
        if !gpu_input.is_device_available() {
            return;
        }
        let cpu_target =
            FrameBuffer::from_values(1, vec![2], DType::F32, vec![1.0, 0.0], true).unwrap();
        let gpu_target =
            FrameBuffer::from_values(1, vec![2], DType::F32, vec![1.0, 0.0], false).unwrap();
        cpu.zero_grad();
        gpu.zero_grad();
        let mut cpu_loss = crate::losses::LossSoftmaxCrossEntropy::new();
        let mut gpu_loss = crate::losses::LossSoftmaxCrossEntropy::new();
        let cpu_output = cpu.forward(&cpu_input).unwrap();
        let gpu_output = gpu.forward(&gpu_input).unwrap();
        let cpu_gradient = cpu_loss.calculate(&cpu_output, &cpu_target).unwrap();
        let gpu_gradient = gpu_loss.calculate(&gpu_output, &gpu_target).unwrap();
        cpu.backward(&cpu_gradient).unwrap();
        gpu.backward(&gpu_gradient).unwrap();
        cpu.step_adam(0.001, 0.9, 0.999).unwrap();
        gpu.step_adam(0.001, 0.9, 0.999).unwrap();
        let cpu_next = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
        let gpu_next = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
        for (actual, expected) in gpu_next.iter().zip(cpu_next.iter()) {
            assert!((actual - expected).abs() < 5.0e-5, "{actual} != {expected}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_relu_forward_and_backward_matches_cpu() {
        let values = vec![-2.0, -0.5, 0.0, 0.25, 3.0, -1.0];
        let cpu_input =
            FrameBuffer::from_values(2, vec![3], DType::F32, values.clone(), true).unwrap();
        let gpu_input =
            FrameBuffer::from_values(2, vec![3], DType::F32, values, false).unwrap();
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
        let cpu_output = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
        let gpu_output = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
        assert_eq!(cpu_output, gpu_output);
        assert!(gpu.cached_input.as_ref().unwrap().is_device_available());
        let cpu_backward = cpu.backward(&cpu_gradient).unwrap().to_vec().unwrap();
        let gpu_backward = gpu.backward(&gpu_gradient).unwrap().to_vec().unwrap();
        assert_eq!(cpu_backward, gpu_backward);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_relu_max_pool_chain_matches_cpu() {
        let values: Vec<f64> = (0..(2 * 1 * 4 * 4))
            .map(|index| (index as f64 % 9.0) - 4.0)
            .collect();
        let cpu_input =
            FrameBuffer::from_values(2, vec![1, 4, 4], DType::F32, values.clone(), true).unwrap();
        let gpu_input =
            FrameBuffer::from_values(2, vec![1, 4, 4], DType::F32, values, false).unwrap();
        if !gpu_input.is_device_available() {
            return;
        }
        let mut cpu_relu = ReLU::new();
        let mut gpu_relu = ReLU::new();
        let mut cpu_pool = MaxPooling2d::new(2, 2).unwrap();
        let mut gpu_pool = MaxPooling2d::new(2, 2).unwrap();
        let cpu_output = cpu_pool.forward(&cpu_relu.forward(&cpu_input).unwrap()).unwrap();
        let gpu_output = gpu_pool.forward(&gpu_relu.forward(&gpu_input).unwrap()).unwrap();
        assert_eq!(cpu_output.to_vec().unwrap(), gpu_output.to_vec().unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cnn_repeated_fixed_batch_adam_matches_cpu() {
        fn make_model() -> Sequential {
            let mut model = Sequential::new();
            model.add_convolution(1, 16, 3, 3, 1, 1, "valid", Some(1)).unwrap();
            model.add_relu();
            model.add_max_pooling(2, 2).unwrap();
            model.add_convolution(16, 32, 3, 3, 1, 1, "valid", Some(2)).unwrap();
            model.add_relu();
            model.add_max_pooling(2, 2).unwrap();
            model.add_reshape(vec![32 * 6 * 6]).unwrap();
            model.add_dense(32 * 6 * 6, 10, Some(7)).unwrap();
            model
        }

        let values: Vec<f64> = (0..(4 * 28 * 28))
            .map(|i| ((i * 13 % 101) as f64 / 101.0) - 0.5)
            .collect();
        let cpu_input =
            FrameBuffer::from_values(4, vec![1, 28, 28], DType::F32, values.clone(), true)
                .unwrap();
        let gpu_input =
            FrameBuffer::from_values(4, vec![1, 28, 28], DType::F32, values, false).unwrap();
        if !gpu_input.is_device_available() {
            return;
        }
        let mut target_values = vec![0.0; 4 * 10];
        for frame in 0..4 {
            target_values[frame * 10 + (frame + 3) % 10] = 1.0;
        }
        let cpu_target =
            FrameBuffer::from_values(4, vec![10], DType::F32, target_values.clone(), true).unwrap();
        let gpu_target =
            FrameBuffer::from_values(4, vec![10], DType::F32, target_values, false).unwrap();
        let mut cpu = make_model();
        let mut gpu = make_model();
        let mut cpu_loss = crate::losses::LossSoftmaxCrossEntropy::new();
        let mut gpu_loss = crate::losses::LossSoftmaxCrossEntropy::new();
        for step in 0..3 {
            cpu.zero_grad();
            gpu.zero_grad();
            let cpu_output = cpu.forward(&cpu_input).unwrap();
            let gpu_output = gpu.forward(&gpu_input).unwrap();
            let cpu_gradient = cpu_loss.calculate(&cpu_output, &cpu_target).unwrap();
            let gpu_gradient = gpu_loss.calculate(&gpu_output, &gpu_target).unwrap();
            let gradient_diff = cpu_gradient
                .to_vec().unwrap().into_iter()
                .zip(gpu_gradient.to_vec().unwrap())
                .map(|(cpu, gpu)| (cpu - gpu).abs())
                .fold(0.0, f64::max);
            assert!(gradient_diff.is_finite(), "step {step} gradient diff {gradient_diff}");
            cpu.backward(&cpu_gradient).unwrap();
            gpu.backward(&gpu_gradient).unwrap();
            cpu.step_adam(0.001, 0.9, 0.999).unwrap();
            gpu.step_adam(0.001, 0.9, 0.999).unwrap();
            let cpu_output = cpu.forward(&cpu_input).unwrap().to_vec().unwrap();
            let gpu_output = gpu.forward(&gpu_input).unwrap().to_vec().unwrap();
            let max_diff = cpu_output
                .iter()
                .zip(gpu_output.iter())
                .map(|(cpu, gpu)| (cpu - gpu).abs())
                .fold(0.0, f64::max);
            assert!(max_diff.is_finite(), "step {step} output diff {max_diff}");
        }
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

    #[test]
    fn pooling_matches_binarybrain4_layout_and_backward() {
        let input = FrameBuffer::from_values(
            1,
            vec![1, 2, 4],
            DType::F32,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            true,
        )
        .unwrap();
        let mut max_pool = MaxPooling2d::new(2, 2).unwrap();
        let max_output = max_pool.forward(&input).unwrap();
        assert_eq!(max_output.node_shape(), &[1, 1, 2]);
        assert_eq!(max_output.to_vec().unwrap(), vec![6.0, 8.0]);
        let max_gradient =
            FrameBuffer::from_values(1, vec![1, 1, 2], DType::F32, vec![10.0, 20.0], true).unwrap();
        assert_eq!(
            max_pool.backward(&max_gradient).unwrap().to_vec().unwrap(),
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 20.0]
        );

        let mut average_pool = AveragePooling2d::new(2, 2).unwrap();
        let average_output = average_pool.forward(&input).unwrap();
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

    #[cfg(feature = "cuda")]
    #[test]
    fn max_pooling_cuda_smoke_matches_cpu_for_ceil_boundaries() {
        let values = vec![
            -1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 1.0, 8.0, 4.0, 9.0, 7.0, 2.0, 3.0, 10.0, 0.5,
        ];
        let input = FrameBuffer::from_values(1, vec![1, 3, 5], DType::F32, values, false).unwrap();
        if !input.is_device_available() {
            return;
        }
        let mut cpu_pool = MaxPooling2d::new(2, 2).unwrap();
        let cpu_input =
            FrameBuffer::from_values(1, vec![1, 3, 5], DType::F32, input.to_vec().unwrap(), true)
                .unwrap();
        let cpu_output = cpu_pool.forward(&cpu_input).unwrap();
        let gradient = FrameBuffer::from_values(
            1,
            vec![1, 2, 3],
            DType::F32,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            true,
        )
        .unwrap();
        let cpu_input_gradient = cpu_pool.backward(&gradient).unwrap();

        let mut cuda_pool = MaxPooling2d::new(2, 2).unwrap();
        let cuda_output = cuda_pool.forward(&input).unwrap();
        let cuda_gradient = FrameBuffer::from_values(
            1,
            vec![1, 2, 3],
            DType::F32,
            gradient.to_vec().unwrap(),
            false,
        )
        .unwrap();
        let cuda_input_gradient = cuda_pool.backward(&cuda_gradient).unwrap();
        assert_eq!(cuda_output.node_shape(), &[1, 2, 3]);
        for (actual, expected) in cuda_output
            .to_vec()
            .unwrap()
            .into_iter()
            .zip(cpu_output.to_vec().unwrap())
        {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        for (actual, expected) in cuda_input_gradient
            .to_vec()
            .unwrap()
            .into_iter()
            .zip(cpu_input_gradient.to_vec().unwrap())
        {
            assert!((actual - expected).abs() < 1.0e-6);
        }
    }

    #[test]
    fn reshape_and_upsampling_restore_expected_shapes_and_gradients() {
        let input =
            FrameBuffer::from_values(1, vec![1, 2, 2], DType::F32, vec![1.0, 2.0, 3.0, 4.0], true)
                .unwrap();
        let mut reshape = Reshape::new(vec![4]).unwrap();
        let reshaped = reshape.forward(&input).unwrap();
        assert_eq!(reshaped.node_shape(), &[4]);
        assert_eq!(
            reshape.backward(&reshaped).unwrap().node_shape(),
            &[1, 2, 2]
        );

        let mut upsampling = UpSampling2d::new(2, 2).unwrap();
        let upsampled = upsampling.forward(&input).unwrap();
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
            0.25, -1.5, 2.0, 3.75, -4.5, 5.25, 6.0, -7.0,
            1.25, -2.5, 3.0, 4.75, -5.5, 6.25, 7.0, -8.0,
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
        let cpu_output = cpu_reshape.forward(&cpu_input).unwrap();
        let gpu_output = gpu_reshape.forward(&gpu_input).unwrap();
        assert!(gpu_output.is_device_available());
        assert_eq!(gpu_output.node_shape(), cpu_output.node_shape());
        assert_eq!(gpu_output.to_vec().unwrap(), cpu_output.to_vec().unwrap());

        let gradient_values = vec![
            1.0, -2.0, 0.5, 3.0, -4.0, 5.0, 6.0, -7.0, 2.0, -3.0, 1.5, 4.0, -5.0, 6.0,
            7.0, -8.0,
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

    /// Regression test for a stream-ordering race: host-to-device copies and
    /// memsets used to run on the legacy default stream, which does not
    /// synchronize with the non-blocking compute stream, so pooled device
    /// buffers could be overwritten while queued kernels still used them.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_stacked_convolution_adam_training_matches_cpu() {
        fn build() -> Sequential {
            let mut model = Sequential::new();
            model
                .add_convolution(1, 4, 3, 3, 1, 1, "valid", Some(1))
                .unwrap();
            model.add_relu();
            model
                .add_convolution(4, 4, 3, 3, 1, 1, "valid", Some(2))
                .unwrap();
            model.add_max_pooling(2, 2).unwrap();
            model.add_reshape(vec![4 * 3 * 3]).unwrap();
            model.add_dense(4 * 3 * 3, 10, Some(7)).unwrap();
            model
        }
        fn values(count: usize, seed: u32) -> Vec<f64> {
            let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            (0..count)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state as f64 / u32::MAX as f64) * 2.0 - 1.0
                })
                .collect()
        }
        let probe = FrameBuffer::from_values(1, vec![1], DType::F32, vec![0.0], false).unwrap();
        if !probe.is_device_available() {
            return;
        }

        // Results are read back only at the end: reading a buffer synchronizes
        // the compute stream and would hide the race.
        const FRAMES: usize = 16;
        let mut outputs = Vec::new();
        for host_only in [true, false] {
            let mut model = build();
            for step in 0..4u32 {
                let x = FrameBuffer::from_values(
                    FRAMES,
                    vec![1, 10, 10],
                    DType::F32,
                    values(FRAMES * 100, step * 2 + 1),
                    host_only,
                )
                .unwrap();
                model.forward(&x).unwrap();
                let g = FrameBuffer::from_values(
                    FRAMES,
                    vec![10],
                    DType::F32,
                    values(FRAMES * 10, step * 2 + 2),
                    host_only,
                )
                .unwrap();
                model.zero_grad();
                model.backward(&g).unwrap();
                model.step_adam(0.01, 0.9, 0.999).unwrap();
            }
            let x = FrameBuffer::from_values(
                FRAMES,
                vec![1, 10, 10],
                DType::F32,
                values(FRAMES * 100, 99),
                host_only,
            )
            .unwrap();
            outputs.push(model.forward(&x).unwrap().to_vec().unwrap());
        }
        for (cpu, gpu) in outputs[0].iter().zip(&outputs[1]) {
            assert!((cpu - gpu).abs() < 1.0e-4, "cpu={cpu} gpu={gpu}");
        }
    }

    /// GPU training must update the parameters the next forward pass uses
    /// (SGD used to update only stale host copies) and `weights()` / `bias()`
    /// must report the device values after GPU updates.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_parameter_updates_match_cpu_and_are_readable() {
        fn build() -> Sequential {
            let mut model = Sequential::new();
            model
                .add_convolution(1, 2, 3, 3, 1, 1, "valid", Some(3))
                .unwrap();
            model.add_reshape(vec![2 * 4 * 4]).unwrap();
            model.add_dense(2 * 4 * 4, 3, Some(5)).unwrap();
            model
        }
        fn parameters(model: &Sequential) -> Vec<f32> {
            let mut values = Vec::new();
            for layer in &model.layers {
                match layer {
                    Layer::DenseAffine(layer) => {
                        values.extend(layer.weights().unwrap());
                        values.extend(layer.bias().unwrap());
                    }
                    Layer::Convolution2d(layer) => {
                        values.extend(layer.weights().unwrap());
                        values.extend(layer.bias().unwrap());
                    }
                    _ => {}
                }
            }
            values
        }
        let probe = FrameBuffer::from_values(1, vec![1], DType::F32, vec![0.0], false).unwrap();
        if !probe.is_device_available() {
            return;
        }

        const FRAMES: usize = 4;
        let input: Vec<f64> = (0..FRAMES * 36).map(|i| ((i * 7) % 11) as f64 / 11.0).collect();
        let gradient: Vec<f64> = (0..FRAMES * 3).map(|i| ((i * 5) % 7) as f64 / 7.0 - 0.5).collect();
        for use_adam in [false, true] {
            let mut results = Vec::new();
            for host_only in [true, false] {
                let mut model = build();
                for _ in 0..3 {
                    let x = FrameBuffer::from_values(
                        FRAMES,
                        vec![1, 6, 6],
                        DType::F32,
                        input.clone(),
                        host_only,
                    )
                    .unwrap();
                    model.forward(&x).unwrap();
                    let g = FrameBuffer::from_values(
                        FRAMES,
                        vec![3],
                        DType::F32,
                        gradient.clone(),
                        host_only,
                    )
                    .unwrap();
                    model.zero_grad();
                    model.backward(&g).unwrap();
                    if use_adam {
                        model.step_adam(0.01, 0.9, 0.999).unwrap();
                    } else {
                        model.step(0.01).unwrap();
                    }
                }
                let x =
                    FrameBuffer::from_values(FRAMES, vec![1, 6, 6], DType::F32, input.clone(), host_only)
                        .unwrap();
                let output = model.forward(&x).unwrap().to_vec().unwrap();
                results.push((parameters(&model), output));
            }
            let initial = parameters(&build());
            assert!(
                results[0].0.iter().zip(&initial).any(|(a, b)| (a - b).abs() > 1.0e-6),
                "parameters must change (adam={use_adam})"
            );
            for (cpu, gpu) in results[0].0.iter().zip(&results[1].0) {
                assert!((cpu - gpu).abs() < 1.0e-5, "adam={use_adam}: parameter {cpu} != {gpu}");
            }
            for (cpu, gpu) in results[0].1.iter().zip(&results[1].1) {
                assert!((cpu - gpu).abs() < 1.0e-5, "adam={use_adam}: output {cpu} != {gpu}");
            }
        }
    }

    #[test]
    fn sequential_chains_forward_and_reverse_backward() {
        let mut model = Sequential::new();
        model.add_dense(2, 3, Some(7)).unwrap();
        model.add_relu();
        model.add_dense(3, 1, Some(11)).unwrap();
        assert_eq!(model.len(), 3);

        let input =
            FrameBuffer::from_values(2, vec![2], DType::F32, vec![1.0, -1.0, 2.0, 0.5], true)
                .unwrap();
        let output = model.forward(&input).unwrap();
        assert_eq!(output.frame_size(), 2);
        assert_eq!(output.node_shape(), &[1]);

        let gradient =
            FrameBuffer::from_values(2, vec![1], DType::F32, vec![1.0, 1.0], true).unwrap();
        let input_gradient = model.backward(&gradient).unwrap();
        assert_eq!(input_gradient.frame_size(), 2);
        assert_eq!(input_gradient.node_shape(), &[2]);

        model.zero_grad();
        model.step(0.01).unwrap();
        model.step_adam(0.001, 0.9, 0.999).unwrap();
        assert!(model.step_adam(0.001, 1.0, 0.999).is_err());
    }
}
