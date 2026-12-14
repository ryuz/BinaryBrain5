#[cfg(feature = "cuda")]
use crate::tensor::Tensor;
use crate::tensor::{DType, FrameBuffer, TensorError};
use std::fmt;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

#[cfg(feature = "cuda")]
mod cuda_ops {
    #[link(name = "bb5_cuda_kernels", kind = "static")]
    unsafe extern "C" {
        fn bb5_real_to_binary_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            nodes: u64,
            modulation_size: u64,
            threshold: f32,
        ) -> i32;
        fn bb5_real_to_binary_forward_bit(
            input: *const f32,
            input_stride: u64,
            output: *mut u8,
            output_stride: u64,
            frames: u64,
            nodes: u64,
            modulation_size: u64,
            threshold: f32,
        ) -> i32;
        fn bb5_real_to_binary_backward_f32(
            grad_output: *const f32,
            grad_output_stride: u64,
            grad_input: *mut f32,
            grad_input_stride: u64,
            frames: u64,
            nodes: u64,
            modulation_size: u64,
        ) -> i32;
        fn bb5_binary_to_real_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            nodes: u64,
            integration_size: u64,
            negative: f32,
            positive: f32,
        ) -> i32;
        fn bb5_binary_to_real_forward_bit(
            input: *const u8,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            nodes: u64,
            integration_size: u64,
            negative: f32,
            positive: f32,
        ) -> i32;
        fn bb5_binary_to_real_backward_f32(
            grad_output: *const f32,
            grad_output_stride: u64,
            grad_input: *mut f32,
            grad_input_stride: u64,
            frames: u64,
            nodes: u64,
            integration_size: u64,
        ) -> i32;
        fn bb5_average_lut_forward_f32(
            input: *const f32,
            input_stride: u64,
            output: *mut f32,
            output_stride: u64,
            frames: u64,
            input_nodes: u64,
            output_nodes: u64,
        ) -> i32;
        fn bb5_average_lut_forward_bit(
            input: *const u8,
            input_stride: u64,
            output: *mut u8,
            output_stride: u64,
            frames: u64,
            input_nodes: u64,
            output_nodes: u64,
        ) -> i32;
        fn bb5_average_lut_backward_f32(
            grad_output: *const f32,
            grad_output_stride: u64,
            grad_input: *mut f32,
            grad_input_stride: u64,
            frames: u64,
            input_nodes: u64,
            output_nodes: u64,
        ) -> i32;
        fn bb5_lut_forward_f32(
            input: *const f32,
            input_stride: u64,
            connection_indices: *const i32,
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
        fn bb5_lut_forward_bit(
            input: *const u8,
            input_stride: u64,
            connection_indices: *const i32,
            table: *const f32,
            table_size: u64,
            lut_input_size: u64,
            output: *mut u8,
            output_stride: u64,
            frames: u64,
            outputs: u64,
            threshold: f32,
            binarize: i32,
        ) -> i32;
        fn bb5_lut_backward_f32(
            input: *const f32,
            input_stride: u64,
            connection_indices: *const i32,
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
        fn bb5_lut_backward_bit(
            input: *const u8,
            input_stride: u64,
            connection_indices: *const i32,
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
        ) -> i32;
        fn bb5_adam_update_f32(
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
    }

    pub fn real_to_binary_forward(
        input: *const f32,
        input_stride: usize,
        output: *mut f32,
        output_stride: usize,
        frames: usize,
        nodes: usize,
        modulation_size: usize,
        threshold: f32,
    ) -> i32 {
        unsafe {
            bb5_real_to_binary_forward_f32(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                nodes as u64,
                modulation_size as u64,
                threshold,
            )
        }
    }

    pub fn real_to_binary_forward_bit(
        input: *const f32,
        input_stride: usize,
        output: *mut u8,
        output_stride: usize,
        frames: usize,
        nodes: usize,
        modulation_size: usize,
        threshold: f32,
    ) -> i32 {
        unsafe {
            bb5_real_to_binary_forward_bit(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                nodes as u64,
                modulation_size as u64,
                threshold,
            )
        }
    }

    pub fn real_to_binary_backward(
        grad_output: *const f32,
        grad_output_stride: usize,
        grad_input: *mut f32,
        grad_input_stride: usize,
        frames: usize,
        nodes: usize,
        modulation_size: usize,
    ) -> i32 {
        unsafe {
            bb5_real_to_binary_backward_f32(
                grad_output,
                grad_output_stride as u64,
                grad_input,
                grad_input_stride as u64,
                frames as u64,
                nodes as u64,
                modulation_size as u64,
            )
        }
    }

    pub fn binary_to_real_forward(
        input: *const f32,
        input_stride: usize,
        output: *mut f32,
        output_stride: usize,
        frames: usize,
        nodes: usize,
        integration_size: usize,
        negative: f32,
        positive: f32,
    ) -> i32 {
        unsafe {
            bb5_binary_to_real_forward_f32(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                nodes as u64,
                integration_size as u64,
                negative,
                positive,
            )
        }
    }

    pub fn binary_to_real_forward_bit(
        input: *const u8,
        input_stride: usize,
        output: *mut f32,
        output_stride: usize,
        frames: usize,
        nodes: usize,
        integration_size: usize,
        negative: f32,
        positive: f32,
    ) -> i32 {
        unsafe {
            bb5_binary_to_real_forward_bit(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                nodes as u64,
                integration_size as u64,
                negative,
                positive,
            )
        }
    }

    pub fn binary_to_real_backward(
        grad_output: *const f32,
        grad_output_stride: usize,
        grad_input: *mut f32,
        grad_input_stride: usize,
        frames: usize,
        nodes: usize,
        integration_size: usize,
    ) -> i32 {
        unsafe {
            bb5_binary_to_real_backward_f32(
                grad_output,
                grad_output_stride as u64,
                grad_input,
                grad_input_stride as u64,
                frames as u64,
                nodes as u64,
                integration_size as u64,
            )
        }
    }

    pub fn average_lut_forward(
        input: *const f32,
        input_stride: usize,
        output: *mut f32,
        output_stride: usize,
        frames: usize,
        input_nodes: usize,
        output_nodes: usize,
    ) -> i32 {
        unsafe {
            bb5_average_lut_forward_f32(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                input_nodes as u64,
                output_nodes as u64,
            )
        }
    }

    pub fn average_lut_forward_bit(
        input: *const u8,
        input_stride: usize,
        output: *mut u8,
        output_stride: usize,
        frames: usize,
        input_nodes: usize,
        output_nodes: usize,
    ) -> i32 {
        unsafe {
            bb5_average_lut_forward_bit(
                input,
                input_stride as u64,
                output,
                output_stride as u64,
                frames as u64,
                input_nodes as u64,
                output_nodes as u64,
            )
        }
    }

    pub fn average_lut_backward(
        grad_output: *const f32,
        grad_output_stride: usize,
        grad_input: *mut f32,
        grad_input_stride: usize,
        frames: usize,
        input_nodes: usize,
        output_nodes: usize,
    ) -> i32 {
        unsafe {
            bb5_average_lut_backward_f32(
                grad_output,
                grad_output_stride as u64,
                grad_input,
                grad_input_stride as u64,
                frames as u64,
                input_nodes as u64,
                output_nodes as u64,
            )
        }
    }

    pub fn forward(
        input: *const f32,
        input_stride: usize,
        connection_indices: *const i32,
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
                connection_indices,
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

    pub fn forward_bit(
        input: *const u8,
        input_stride: usize,
        connection_indices: *const i32,
        table: *const f32,
        table_size: usize,
        lut_input_size: usize,
        output: *mut u8,
        output_stride: usize,
        frames: usize,
        outputs: usize,
        threshold: f32,
        binarize: bool,
    ) -> i32 {
        unsafe {
            bb5_lut_forward_bit(
                input,
                input_stride as u64,
                connection_indices,
                table,
                table_size as u64,
                lut_input_size as u64,
                output,
                output_stride as u64,
                frames as u64,
                outputs as u64,
                threshold,
                binarize as i32,
            )
        }
    }

    pub fn backward(
        input: *const f32,
        input_stride: usize,
        connection_indices: *const i32,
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
                connection_indices,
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

    pub fn backward_bit(
        input: *const u8,
        input_stride: usize,
        connection_indices: *const i32,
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
    ) -> i32 {
        unsafe {
            bb5_lut_backward_bit(
                input,
                input_stride as u64,
                connection_indices,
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
            )
        }
    }

    pub fn adam_update(
        table: *mut f32,
        gradient: *mut f32,
        first_moment: *mut f32,
        second_moment: *mut f32,
        size: usize,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        correction1: f32,
        correction2: f32,
        epsilon: f32,
    ) -> i32 {
        unsafe {
            bb5_adam_update_f32(
                table,
                gradient,
                first_moment,
                second_moment,
                size as u64,
                learning_rate,
                beta1,
                beta2,
                correction1,
                correction2,
                epsilon,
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
    packed_output: bool,
}
impl RealToBinary {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            frame_modulation_size: 1,
            packed_output: false,
        }
    }
    pub fn with_frame_modulation(threshold: f64, frame_modulation_size: usize) -> Self {
        assert!(frame_modulation_size > 0);
        Self {
            threshold,
            frame_modulation_size,
            packed_output: false,
        }
    }
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    pub fn frame_modulation_size(&self) -> usize {
        self.frame_modulation_size
    }
    pub fn set_packed_output(&mut self, packed_output: bool) {
        self.packed_output = packed_output;
    }
    pub fn packed_output(&self) -> bool {
        self.packed_output
    }
}
impl Default for RealToBinary {
    fn default() -> Self {
        Self::new(0.0)
    }
}
impl FrameBufferOperator for RealToBinary {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        #[cfg(feature = "cuda")]
        if input.dtype() == DType::F32 && input.is_device_available() {
            let output = FrameBuffer::new(
                input.frame_size() * self.frame_modulation_size,
                input.node_shape().to_vec(),
                if self.packed_output {
                    DType::Bit
                } else {
                    DType::F32
                },
                false,
            )?;
            let code = input.with_f32_device_ptr(|input_ptr, input_stride| {
                if self.packed_output {
                    output.with_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::real_to_binary_forward_bit(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            input.frame_size(),
                            input.node_size(),
                            self.frame_modulation_size,
                            self.threshold as f32,
                        ))
                    })
                } else {
                    output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::real_to_binary_forward(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            input.frame_size(),
                            input.node_size(),
                            self.frame_modulation_size,
                            self.threshold as f32,
                        ))
                    })
                }
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output);
        }
        let mut values =
            Vec::with_capacity(input.frame_size() * self.frame_modulation_size * input.node_size());
        let input_values = input.to_vec()?;
        for frame in 0..input.frame_size() {
            for modulation in 0..self.frame_modulation_size {
                let threshold = if self.frame_modulation_size == 1 {
                    self.threshold
                } else {
                    (modulation + 1) as f64 / (self.frame_modulation_size + 1) as f64
                };
                for node in 0..input.node_size() {
                    let value = input_values[frame * input.node_size() + node];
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
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError> {
        #[cfg(not(feature = "cuda"))]
        let _ = input;
        if grad_output.frame_size() % self.frame_modulation_size != 0 {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![grad_output.frame_size() / self.frame_modulation_size],
                actual: vec![grad_output.frame_size()],
            });
        }
        let input_frames = grad_output.frame_size() / self.frame_modulation_size;
        #[cfg(feature = "cuda")]
        if (input.dtype() == DType::F32 || input.dtype() == DType::Bit)
            && input.is_device_available()
            && grad_output.is_device_available()
        {
            let grad_input =
                FrameBuffer::new(input_frames, input.node_shape().to_vec(), DType::F32, false)?;
            let code = grad_output.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                grad_input.with_f32_device_mut_ptr(|input_ptr, input_stride| {
                    Ok(cuda_ops::real_to_binary_backward(
                        gradient_ptr,
                        gradient_stride,
                        input_ptr,
                        input_stride,
                        input_frames,
                        input.node_size(),
                        self.frame_modulation_size,
                    ))
                })
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(grad_input);
        }
        let mut values = vec![0.0; input_frames * grad_output.node_size()];
        let gradient_values = grad_output.to_vec()?;
        for frame in 0..input_frames {
            for modulation in 0..self.frame_modulation_size {
                for node in 0..grad_output.node_size() {
                    values[frame * grad_output.node_size() + node] +=
                        gradient_values[(frame * self.frame_modulation_size + modulation)
                            * grad_output.node_size()
                            + node];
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
        #[cfg(feature = "cuda")]
        if input.dtype() == DType::F32 && input.is_device_available() {
            let output = FrameBuffer::new(
                output_frames,
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = if input.dtype() == DType::Bit {
                input.with_device_ptr(|input_ptr, input_stride| {
                    output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::binary_to_real_forward_bit(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            output_frames,
                            input.node_size(),
                            self.frame_integration_size,
                            self.negative as f32,
                            self.positive as f32,
                        ))
                    })
                })?
            } else {
                input.with_f32_device_ptr(|input_ptr, input_stride| {
                    output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::binary_to_real_forward(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            output_frames,
                            input.node_size(),
                            self.frame_integration_size,
                            self.negative as f32,
                            self.positive as f32,
                        ))
                    })
                })?
            };
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output);
        }
        let mut values = vec![0.0; output_frames * input.node_size()];
        let input_values = input.to_vec()?;
        for frame in 0..output_frames {
            for node in 0..input.node_size() {
                let mut sum = 0.0;
                for modulation in 0..self.frame_integration_size {
                    sum += if input_values[(frame * self.frame_integration_size + modulation)
                        * input.node_size()
                        + node]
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
        #[cfg(feature = "cuda")]
        if input.dtype() == DType::F32
            && input.is_device_available()
            && grad_output.is_device_available()
        {
            let grad_input = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = grad_output.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                grad_input.with_f32_device_mut_ptr(|input_ptr, input_stride| {
                    Ok(cuda_ops::binary_to_real_backward(
                        gradient_ptr,
                        gradient_stride,
                        input_ptr,
                        input_stride,
                        grad_output.frame_size(),
                        input.node_size(),
                        self.frame_integration_size,
                    ))
                })
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(grad_input);
        }
        let gain = 1.0 / self.frame_integration_size as f64;
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        let gradient_values = grad_output.to_vec()?;
        for frame in 0..grad_output.frame_size() {
            for modulation in 0..self.frame_integration_size {
                for node in 0..input.node_size() {
                    values[(frame * self.frame_integration_size + modulation)
                        * input.node_size()
                        + node] = gradient_values[frame * grad_output.node_size() + node] * gain;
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

/// A non-trainable reduction that averages consecutive input nodes.
pub struct AverageLut {
    output_node_size: usize,
}

impl AverageLut {
    pub fn new(output_node_size: usize) -> Result<Self, OperatorError> {
        if output_node_size == 0 {
            return Err(OperatorError::InvalidParameter(
                "output_node_size must be nonzero".into(),
            ));
        }
        Ok(Self { output_node_size })
    }

    pub fn output_node_size(&self) -> usize {
        self.output_node_size
    }
}

impl FrameBufferOperator for AverageLut {
    fn forward(&self, input: &FrameBuffer) -> Result<FrameBuffer, OperatorError> {
        if input.node_size() == 0 || input.node_size() % self.output_node_size != 0 {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![self.output_node_size],
                actual: vec![input.node_size()],
            });
        }
        let group_size = input.node_size() / self.output_node_size;
        #[cfg(feature = "cuda")]
        if (input.dtype() == DType::F32 || input.dtype() == DType::Bit)
            && input.is_device_available()
        {
            let output = FrameBuffer::new(
                input.frame_size(),
                vec![self.output_node_size],
                if input.dtype() == DType::Bit {
                    DType::Bit
                } else {
                    DType::F32
                },
                false,
            )?;
            let code = if input.dtype() == DType::Bit {
                input.with_device_ptr(|input_ptr, input_stride| {
                    output.with_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::average_lut_forward_bit(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            input.frame_size(),
                            input.node_size(),
                            self.output_node_size,
                        ))
                    })
                })?
            } else {
                input.with_f32_device_ptr(|input_ptr, input_stride| {
                    output.with_f32_device_mut_ptr(|output_ptr, output_stride| {
                        Ok(cuda_ops::average_lut_forward(
                            input_ptr,
                            input_stride,
                            output_ptr,
                            output_stride,
                            input.frame_size(),
                            input.node_size(),
                            self.output_node_size,
                        ))
                    })
                })?
            };
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(output);
        }
        let mut values = Vec::with_capacity(input.frame_size() * self.output_node_size);
        let input_values = input.to_vec()?;
        for frame in 0..input.frame_size() {
            for output in 0..self.output_node_size {
                let mut sum = 0.0;
                for offset in 0..group_size {
                    sum += input_values[frame * input.node_size() + output * group_size + offset];
                }
                values.push(sum / group_size as f64);
            }
        }
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            vec![self.output_node_size],
            DType::F32,
            values,
            !input.is_device_available(),
        )?)
    }

    fn backward(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
    ) -> Result<FrameBuffer, OperatorError> {
        if input.node_size() == 0
            || input.node_size() % self.output_node_size != 0
            || grad_output.frame_size() != input.frame_size()
            || grad_output.node_size() != self.output_node_size
        {
            return Err(OperatorError::ShapeMismatch {
                expected: vec![input.frame_size(), self.output_node_size],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        let group_size = input.node_size() / self.output_node_size;
        #[cfg(feature = "cuda")]
        if input.is_device_available() && grad_output.is_device_available() {
            let grad_input = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let code = grad_output.with_f32_device_ptr(|gradient_ptr, gradient_stride| {
                grad_input.with_f32_device_mut_ptr(|input_ptr, input_stride| {
                    Ok(cuda_ops::average_lut_backward(
                        gradient_ptr,
                        gradient_stride,
                        input_ptr,
                        input_stride,
                        input.frame_size(),
                        input.node_size(),
                        self.output_node_size,
                    ))
                })
            })?;
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            return Ok(grad_input);
        }
        let mut values = vec![0.0; input.frame_size() * input.node_size()];
        let gradient_values = grad_output.to_vec()?;
        for frame in 0..input.frame_size() {
            for output in 0..self.output_node_size {
                let gradient =
                    gradient_values[frame * grad_output.node_size() + output] / group_size as f64;
                for offset in 0..group_size {
                    values[frame * input.node_size() + output * group_size + offset] = gradient;
                }
            }
        }
        Ok(FrameBuffer::from_values(
            input.frame_size(),
            input.node_shape().to_vec(),
            DType::F32,
            values,
            !input.is_device_available(),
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
    #[cfg(feature = "cuda")]
    table_device: Tensor,
    #[cfg(feature = "cuda")]
    grad_table_device: Tensor,
    #[cfg(feature = "cuda")]
    device_state_active: bool,
    #[cfg(feature = "cuda")]
    connection_index_device: Mutex<Option<(usize, bool, u64, Tensor)>>,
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
        #[cfg(feature = "cuda")]
        let table_device = Tensor::from_values(
            vec![table.len()],
            DType::F32,
            table.iter().map(|value| *value as f64).collect(),
            false,
        )?;
        #[cfg(feature = "cuda")]
        let grad_table_device = Tensor::from_values(
            vec![output_node_size * table_size],
            DType::F32,
            vec![0.0; output_node_size * table_size],
            false,
        )?;
        Ok(Self {
            output_node_size,
            lut_input_size,
            input_threshold,
            connection_seed: 1,
            random_connection: false,
            binarize_output: true,
            table,
            grad_table: vec![0.0; output_node_size * table_size],
            #[cfg(feature = "cuda")]
            table_device,
            #[cfg(feature = "cuda")]
            grad_table_device,
            #[cfg(feature = "cuda")]
            device_state_active: false,
            #[cfg(feature = "cuda")]
            connection_index_device: Mutex::new(None),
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
        #[cfg(feature = "cuda")]
        if let Ok(mut cache) = self.connection_index_device.lock() {
            *cache = None;
        }
    }
    pub fn set_binarize_output(&mut self, value: bool) {
        self.binarize_output = value;
    }
    pub fn table(&self) -> &[f32] {
        &self.table
    }
    pub(crate) fn table_size(&self) -> usize {
        self.table.len()
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn device_state_active(&self) -> bool {
        self.device_state_active
    }
    pub(crate) fn set_table(&mut self, values: &[f32]) -> Result<(), OperatorError> {
        self.table.copy_from_slice(values);
        #[cfg(feature = "cuda")]
        self.table_device.write_f32_values(values)?;
        Ok(())
    }
    pub fn gradients(&self) -> &[f32] {
        &self.grad_table
    }
    pub fn zero_grad(&mut self) {
        self.grad_table.fill(0.0);
        #[cfg(feature = "cuda")]
        let _ = self.grad_table_device.fill(0.0);
    }

    pub(crate) fn sync_host_state(&mut self) -> Result<(), OperatorError> {
        #[cfg(feature = "cuda")]
        {
            for (destination, value) in self.table.iter_mut().zip(self.table_device.to_vec()?) {
                *destination = value as f32;
            }
        }
        #[cfg(feature = "cuda")]
        {
            if !self.device_state_active {
                return Ok(());
            }
            for (destination, value) in self
                .grad_table
                .iter_mut()
                .zip(self.grad_table_device.to_vec()?)
            {
                *destination = value as f32;
            }
        }
        Ok(())
    }

    pub fn step(&mut self, learning_rate: f32) -> Result<(), OperatorError> {
        for (value, gradient) in self.table.iter_mut().zip(&self.grad_table) {
            *value -= learning_rate * gradient;
        }
        #[cfg(feature = "cuda")]
        self.table_device.write_f32_values(&self.table)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn adam_update_cuda(
        &mut self,
        first_moment: &Tensor,
        second_moment: &Tensor,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        correction1: f32,
        correction2: f32,
        epsilon: f32,
    ) -> Result<(), OperatorError> {
        let code = self.table_device.with_existing_device_mut_ptr(|table| {
            self.grad_table_device
                .with_existing_device_mut_ptr(|gradient| {
                    first_moment.with_existing_device_mut_ptr(|first| {
                        second_moment.with_existing_device_mut_ptr(|second| {
                            Ok(cuda_ops::adam_update(
                                table.cast(),
                                gradient.cast(),
                                first.cast(),
                                second.cast(),
                                self.table.len(),
                                learning_rate,
                                beta1,
                                beta2,
                                correction1,
                                correction2,
                                epsilon,
                            ))
                        })
                    })
                })
        })?;
        if code != 0 {
            return Err(OperatorError::Tensor(TensorError::Cuda { code }));
        }
        self.device_state_active = true;
        Ok(())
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
        #[cfg(feature = "cuda")]
        self.table_device
            .write_f32_values(&self.table)
            .map_err(OperatorError::Tensor)?;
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

    #[cfg(feature = "cuda")]
    fn connection_index_device(&self, input_nodes: usize) -> Result<Tensor, OperatorError> {
        let mut cache = self
            .connection_index_device
            .lock()
            .map_err(|_| OperatorError::InvalidParameter("connection cache is poisoned".into()))?;
        if let Some((cached_nodes, random, seed, tensor)) = cache.as_ref() {
            if *cached_nodes == input_nodes
                && *random == self.random_connection
                && *seed == self.connection_seed
            {
                return Ok(tensor.clone());
            }
        }
        let indices = (0..self.output_node_size)
            .flat_map(|output| {
                (0..self.lut_input_size)
                    .map(move |bit| self.connection_node(output, bit, input_nodes) as f64)
            })
            .collect();
        let tensor = Tensor::from_values(
            vec![self.output_node_size * self.lut_input_size],
            DType::I32,
            indices,
            false,
        )?;
        *cache = Some((
            input_nodes,
            self.random_connection,
            self.connection_seed,
            tensor.clone(),
        ));
        Ok(tensor)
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
        if (input.dtype() == DType::F32 || input.dtype() == DType::Bit)
            && input.is_device_available()
        {
            if input.dtype() == DType::Bit && !self.binarize_output {
                return Err(OperatorError::InvalidParameter(
                    "bit-packed LUT output must be binarized".into(),
                ));
            }
            let output = FrameBuffer::new(
                input.frame_size(),
                vec![self.output_node_size],
                if input.dtype() == DType::Bit {
                    DType::Bit
                } else {
                    DType::F32
                },
                false,
            )?;
            let connection_indices = self.connection_index_device(input.node_size())?;
            let code = if input.dtype() == DType::Bit {
                input.with_device_ptr(|ip, is| {
                    connection_indices.with_device_ptr(|cp| {
                        self.table_device.with_device_ptr(|tp| {
                            output.with_device_mut_ptr(|op, os| {
                                Ok(cuda_ops::forward_bit(
                                    ip,
                                    is,
                                    cp.cast(),
                                    tp.cast(),
                                    table_size,
                                    self.lut_input_size,
                                    op,
                                    os,
                                    input.frame_size(),
                                    self.output_node_size,
                                    self.input_threshold as f32,
                                    true,
                                ))
                            })
                        })
                    })
                })?
            } else {
                input.with_f32_device_ptr(|ip, is| {
                    connection_indices.with_device_ptr(|cp| {
                        self.table_device.with_device_ptr(|tp| {
                            output.with_f32_device_mut_ptr(|op, os| {
                                Ok(cuda_ops::forward(
                                    ip,
                                    is,
                                    cp.cast(),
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
                    })
                })?
            };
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
        if (input.dtype() == DType::F32 || input.dtype() == DType::Bit)
            && input.is_device_available()
            && grad_output.is_device_available()
        {
            let grad_input = FrameBuffer::new(
                input.frame_size(),
                input.node_shape().to_vec(),
                DType::F32,
                false,
            )?;
            let connection_indices = self.connection_index_device(input.node_size())?;
            let code = if input.dtype() == DType::Bit {
                input.with_device_ptr(|ip, is| {
                    grad_output.with_f32_device_ptr(|gp, gs| {
                        connection_indices.with_device_ptr(|cp| {
                            self.grad_table_device.with_existing_device_mut_ptr(|gt| {
                                grad_input.with_f32_device_mut_ptr(|gi, gis| {
                                    Ok(cuda_ops::backward_bit(
                                        ip,
                                        is,
                                        cp.cast(),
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
                                    ))
                                })
                            })
                        })
                    })
                })?
            } else {
                input.with_f32_device_ptr(|ip, is| {
                    grad_output.with_f32_device_ptr(|gp, gs| {
                        connection_indices.with_device_ptr(|cp| {
                            self.grad_table_device.with_existing_device_mut_ptr(|gt| {
                                grad_input.with_f32_device_mut_ptr(|gi, gis| {
                                    Ok(cuda_ops::backward(
                                        ip,
                                        is,
                                        cp.cast(),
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
                    })
                })?
            };
            if code != 0 {
                return Err(OperatorError::Tensor(TensorError::Cuda { code }));
            }
            self.device_state_active = true;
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
        lut.step(0.1).unwrap();
        lut.zero_grad();
        assert!((lut.table()[2] - (before - 0.2)).abs() < 1e-6);
    }

    #[test]
    fn average_lut_reduces_groups_and_distributes_gradients() {
        let input =
            FrameBuffer::from_values(1, vec![4], DType::F32, vec![0.0, 1.0, 1.0, 1.0], true)
                .unwrap();
        let mut average = AverageLut::new(2).unwrap();
        assert_eq!(
            average.forward(&input).unwrap().to_vec().unwrap(),
            vec![0.5, 1.0]
        );
        let gradient =
            FrameBuffer::from_values(1, vec![2], DType::F32, vec![2.0, 4.0], true).unwrap();
        assert_eq!(
            average
                .backward(&input, &gradient)
                .unwrap()
                .to_vec()
                .unwrap(),
            vec![1.0, 1.0, 2.0, 2.0]
        );
    }
}
