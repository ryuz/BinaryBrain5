// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Batch normalization (BinaryBrain4 `BatchNormalization`).
//!
//! Per node over the frames of a mini-batch:
//!
//! - training: `mean = Σx / F`, `var = max(0, Σx² − mean²·F) / F` (the sums
//!   use Kahan summation in F32), `rstd = 1 / sqrt(var + 1e-7)`,
//!   `y = ((x − mean) · rstd) · gamma + beta`;
//!   `running_mean ← running_mean·m + mean·(1 − m)`,
//!   `running_var ← running_var·m + var_unbiased·(1 − m)` with
//!   `var_unbiased = max(0, Σx² − mean²·F) / (F − 1)`.
//! - inference: the same with `running_mean` and `running_var`.
//! - backward: BinaryBrain4's `kernal_fp32_BatchNormalization_Backward`;
//!   `dgamma` and `dbeta` accumulate.
//!
//! On the GPU the parameters and statistics stay on the device; the host
//! copies are refreshed when they are read or the layer runs on the host.

use super::ForwardStack;
use super::object::{ObjectReader, ObjectWriter};
use super::{Layer, LayerError, Parameter, f32_input, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

const EPSILON: f32 = 1.0e-7;

/// `pub fn name(&self) -> Result<Vec<f32>, _>`: the values of the field
/// (read back from the GPU when the layer runs there).
macro_rules! accessor {
    ($field:ident) => {
        pub fn $field(&self) -> Result<Vec<f32>, LayerError> {
            #[cfg(feature = "cuda")]
            if let Some(device) = &self.device {
                return device.$field.to_vec(self.$field.len());
            }
            Ok(self.$field.clone())
        }
    };
}

pub struct BatchNormalization {
    momentum: f32,
    init_gamma: f32,
    init_beta: f32,
    fix_gamma: bool,
    fix_beta: bool,
    /// BinaryBrain4 `parameter_lock`: inference forward, no parameters for
    /// the optimizer, backward `dx = dy * gamma / sqrt(running_var + 1e-7)`.
    parameter_lock: bool,
    input_shape: Vec<usize>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    dgamma: Vec<f32>,
    dbeta: Vec<f32>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    saved: ForwardStack<Saved>,
    #[cfg(feature = "cuda")]
    device: Option<DeviceState>,
}

/// Forward state for the backward pass.
struct Saved {
    input: FrameBuffer,
    stats: Stats,
}

enum Stats {
    Host {
        mean: Vec<f32>,
        rstd: Vec<f32>,
    },
    #[cfg(feature = "cuda")]
    Device {
        mean: super::device::DeviceArray,
        rstd: super::device::DeviceArray,
    },
}

#[cfg(feature = "cuda")]
struct DeviceState {
    gamma: super::device::DeviceArray,
    beta: super::device::DeviceArray,
    dgamma: super::device::DeviceArray,
    dbeta: super::device::DeviceArray,
    running_mean: super::device::DeviceArray,
    running_var: super::device::DeviceArray,
}

impl Default for BatchNormalization {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchNormalization {
    /// BinaryBrain4's defaults: `momentum = 0.9`, `gamma = 1`, `beta = 0`.
    pub fn new() -> Self {
        Self {
            momentum: 0.9,
            init_gamma: 1.0,
            init_beta: 0.0,
            fix_gamma: false,
            fix_beta: false,
            parameter_lock: false,
            input_shape: Vec::new(),
            gamma: Vec::new(),
            beta: Vec::new(),
            dgamma: Vec::new(),
            dbeta: Vec::new(),
            running_mean: Vec::new(),
            running_var: Vec::new(),
            saved: ForwardStack::default(),
            #[cfg(feature = "cuda")]
            device: None,
        }
    }

    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// Initial `gamma` and `beta` (applied when the input shape is set).
    pub fn with_initial(mut self, gamma: f32, beta: f32) -> Self {
        self.init_gamma = gamma;
        self.init_beta = beta;
        self.gamma.fill(gamma);
        self.beta.fill(beta);
        self
    }

    /// Excludes `gamma` / `beta` from the parameters (not trained).
    pub fn with_fixed(mut self, fix_gamma: bool, fix_beta: bool) -> Self {
        self.fix_gamma = fix_gamma;
        self.fix_beta = fix_beta;
        self
    }

    pub fn momentum(&self) -> f32 {
        self.momentum
    }

    /// The mean and `1 / sqrt(var + eps)` of the last training forward
    /// (BinaryBrain4 `mean` / `rstd`); empty after `backward` or before a
    /// training forward.
    pub fn batch_stats(&self) -> Result<(Vec<f32>, Vec<f32>), LayerError> {
        match self.saved.top().map(|saved| &saved.stats) {
            None => Ok((Vec::new(), Vec::new())),
            Some(Stats::Host { mean, rstd }) => Ok((mean.clone(), rstd.clone())),
            #[cfg(feature = "cuda")]
            Some(Stats::Device { mean, rstd }) => {
                let nodes = node_size(&self.input_shape);
                Ok((mean.to_vec(nodes)?, rstd.to_vec(nodes)?))
            }
        }
    }

    accessor!(gamma);
    accessor!(beta);
    accessor!(dgamma);
    accessor!(dbeta);
    accessor!(running_mean);
    accessor!(running_var);

    /// Replaces `gamma` and `beta`.
    pub fn set_gamma_beta(&mut self, gamma: &[f32], beta: &[f32]) -> Result<(), LayerError> {
        self.pull_to_host()?;
        check_len(gamma.len(), self.gamma.len())?;
        check_len(beta.len(), self.beta.len())?;
        self.gamma.copy_from_slice(gamma);
        self.beta.copy_from_slice(beta);
        Ok(())
    }

    pub fn set_running_stats(&mut self, mean: &[f32], var: &[f32]) -> Result<(), LayerError> {
        self.pull_to_host()?;
        check_len(mean.len(), self.running_mean.len())?;
        check_len(var.len(), self.running_var.len())?;
        self.running_mean.copy_from_slice(mean);
        self.running_var.copy_from_slice(var);
        Ok(())
    }

    /// Moves the device resident state back to the host (no-op without it).
    fn pull_to_host(&mut self) -> Result<(), LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = self.device.take() {
            let n = self.gamma.len();
            self.gamma = device.gamma.to_vec(n)?;
            self.beta = device.beta.to_vec(n)?;
            self.dgamma = device.dgamma.to_vec(n)?;
            self.dbeta = device.dbeta.to_vec(n)?;
            self.running_mean = device.running_mean.to_vec(n)?;
            self.running_var = device.running_var.to_vec(n)?;
            // A pending backward runs on the host.
            for saved in self.saved.iter_mut() {
                if let Stats::Device { mean, rstd } = &saved.stats {
                    let host = Stats::Host {
                        mean: mean.to_vec(n)?,
                        rstd: rstd.to_vec(n)?,
                    };
                    saved.stats = host;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_device(&mut self) -> Result<&DeviceState, LayerError> {
        use super::device::DeviceArray;
        if self.device.is_none() {
            self.device = Some(DeviceState {
                gamma: DeviceArray::from_slice(&self.gamma)?,
                beta: DeviceArray::from_slice(&self.beta)?,
                dgamma: DeviceArray::from_slice(&self.dgamma)?,
                dbeta: DeviceArray::from_slice(&self.dbeta)?,
                running_mean: DeviceArray::from_slice(&self.running_mean)?,
                running_var: DeviceArray::from_slice(&self.running_var)?,
            });
        }
        Ok(self.device.as_ref().expect("device state"))
    }

    fn ensure_input_shape(&mut self, input: &FrameBuffer) -> Result<(), LayerError> {
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        Ok(())
    }

    fn forward_host(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        let frames = input.frame_size();
        let nodes = input.node_size();
        let output = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        if !train {
            let (gamma, beta) = (&self.gamma, &self.beta);
            let (running_mean, running_var) = (&self.running_mean, &self.running_var);
            input.with_f32_host(|x, x_stride| {
                output.with_f32_host_mut(true, |y, y_stride| {
                    for node in 0..nodes {
                        let mean = running_mean[node];
                        let rstd = 1.0 / (running_var[node] + EPSILON).sqrt();
                        for frame in 0..frames {
                            let v = x[node * x_stride + frame];
                            y[node * y_stride + frame] =
                                ((v - mean) * rstd) * gamma[node] + beta[node];
                        }
                    }
                })
            })??;
            return Ok(output);
        }
        let mut means = vec![0.0f32; nodes];
        let mut rstds = vec![0.0f32; nodes];
        let momentum = self.momentum;
        let reciprocal = 1.0f32 / frames as f32;
        let reciprocal1 = if frames > 1 {
            1.0f32 / (frames - 1) as f32
        } else {
            reciprocal
        };
        input.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for node in 0..nodes {
                    let xs = &x[node * x_stride..node * x_stride + frames];
                    let (mut s1, mut c1, mut s2, mut c2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for &v in xs {
                        let y1 = v - c1;
                        let t1 = s1 + y1;
                        c1 = (t1 - s1) - y1;
                        s1 = t1;
                        let y2 = (v * v) - c2;
                        let t2 = s2 + y2;
                        c2 = (t2 - s2) - y2;
                        s2 = t2;
                    }
                    let mean = s1 * reciprocal;
                    let tmpv = (s2 - (mean * mean) * frames as f32).max(0.0);
                    let var = tmpv * reciprocal;
                    let var1 = tmpv * reciprocal1;
                    let rstd = 1.0 / (var + EPSILON).sqrt();
                    self.running_mean[node] =
                        self.running_mean[node] * momentum + mean * (1.0 - momentum);
                    self.running_var[node] =
                        self.running_var[node] * momentum + var1 * (1.0 - momentum);
                    means[node] = mean;
                    rstds[node] = rstd;
                    let (gamma, beta) = (self.gamma[node], self.beta[node]);
                    for (frame, &v) in xs.iter().enumerate() {
                        let mut t = (v - mean) * rstd;
                        t = t * gamma + beta;
                        y[node * y_stride + frame] = t;
                    }
                }
            })
        })??;
        self.saved.push(Saved {
            input: input.clone(),
            stats: Stats::Host {
                mean: means,
                rstd: rstds,
            },
        });
        Ok(output)
    }

    /// BinaryBrain4 `BackwardLock`: `dx = dy * gamma / sqrt(running_var + 1e-7)`.
    fn backward_lock(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        require_f32(grad_output)?;
        let gamma = self.gamma()?;
        let var = self.running_var()?;
        if grad_output.node_size() != gamma.len() {
            return Err(LayerError::ShapeMismatch {
                expected: vec![gamma.len()],
                actual: vec![grad_output.node_size()],
            });
        }
        let coeff: Vec<f32> = gamma
            .iter()
            .zip(&var)
            .map(|(g, v)| g * (1.0 / (v + EPSILON).sqrt()))
            .collect();
        let frames = grad_output.frame_size();
        let grad_input = FrameBuffer::new(
            frames,
            grad_output.node_shape().to_vec(),
            DType::F32,
            !grad_output.is_device_available(),
        )?;
        grad_output.with_f32_host(|dy, dy_stride| {
            grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                for (node, &c) in coeff.iter().enumerate() {
                    let (dy, dx) = (&dy[node * dy_stride..], &mut dx[node * dx_stride..]);
                    for frame in 0..frames {
                        dx[frame] = dy[frame] * c;
                    }
                }
            })
        })??;
        Ok(grad_input)
    }

    fn backward_host(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
        means: &[f32],
        rstds: &[f32],
    ) -> Result<FrameBuffer, LayerError> {
        let frames = input.frame_size();
        let nodes = input.node_size();
        let reciprocal = 1.0f32 / frames as f32;
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        input.with_f32_host(|x, x_stride| {
            grad_output.with_f32_host(|dy, dy_stride| {
                grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                    for node in 0..nodes {
                        let (mean, rstd, gamma) = (means[node], rstds[node], self.gamma[node]);
                        let rstd2 = rstd * rstd;
                        let xs = &x[node * x_stride..node * x_stride + frames];
                        let dys = &dy[node * dy_stride..node * dy_stride + frames];
                        let (mut dgamma, mut dbeta, mut dmeanx, mut dstd) =
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for (&v, &g) in xs.iter().zip(dys) {
                            let xc = v - mean;
                            let xn = xc * rstd;
                            dbeta += g;
                            dgamma += xn * g;
                            let dxn = gamma * g;
                            dstd += -(dxn * xc * rstd2);
                            dmeanx += -(dxn * rstd);
                        }
                        self.dgamma[node] += dgamma;
                        self.dbeta[node] += dbeta;
                        let dvar = dstd * rstd;
                        let dmean = (dmeanx - (mean * dvar)) * reciprocal;
                        for frame in 0..frames {
                            let dxn = dys[frame] * gamma;
                            let dxc = dxn * rstd;
                            dx[node * dx_stride + frame] =
                                dxc + dmean + (xs[frame] * dvar * reciprocal);
                        }
                    }
                })
            })
        })???;
        Ok(grad_input)
    }

    #[cfg(feature = "cuda")]
    fn forward_device(
        &mut self,
        input: &FrameBuffer,
        train: bool,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::{DeviceArray, check};
        use crate::cuda::kernels::layers as k;
        let frames = input.frame_size();
        let nodes = input.node_size();
        let momentum = self.momentum;
        let shape = self.input_shape.clone();
        let device = self.ensure_device()?;
        let output = super::device::device_buffer(frames, &shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (y, y_stride) = output.f32_device_mut_ptr(true)?;
        if !train {
            check(unsafe {
                k::bb5_bn_forward_inference(
                    x,
                    x_stride as u64,
                    y,
                    y_stride as u64,
                    device.gamma.ptr()?,
                    device.beta.ptr()?,
                    device.running_mean.ptr()?,
                    device.running_var.ptr()?,
                    nodes as u64,
                    frames as u64,
                )
            })?;
            return Ok(output);
        }
        let mean = DeviceArray::new(nodes * 4)?;
        let rstd = DeviceArray::new(nodes * 4)?;
        check(unsafe {
            k::bb5_bn_forward_training(
                x,
                x_stride as u64,
                y,
                y_stride as u64,
                device.gamma.ptr()?,
                device.beta.ptr()?,
                mean.mut_ptr()?,
                rstd.mut_ptr()?,
                device.running_mean.mut_ptr_keep()?,
                device.running_var.mut_ptr_keep()?,
                momentum,
                nodes as u64,
                frames as u64,
                1,
            )
        })?;
        self.saved.push(Saved {
            input: input.clone(),
            stats: Stats::Device { mean, rstd },
        });
        Ok(output)
    }

    #[cfg(feature = "cuda")]
    fn backward_device(
        &mut self,
        input: &FrameBuffer,
        grad_output: &FrameBuffer,
        mean: &super::device::DeviceArray,
        rstd: &super::device::DeviceArray,
    ) -> Result<FrameBuffer, LayerError> {
        use super::device::check;
        let frames = input.frame_size();
        let nodes = input.node_size();
        let shape = self.input_shape.clone();
        let device = self.ensure_device()?;
        let grad_input = super::device::device_buffer(frames, &shape)?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (dy, dy_stride) = grad_output.f32_device_ptr()?;
        let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
        check(unsafe {
            crate::cuda::kernels::layers::bb5_bn_backward(
                x,
                x_stride as u64,
                dy,
                dy_stride as u64,
                dx,
                dx_stride as u64,
                device.gamma.ptr()?,
                device.dgamma.mut_ptr_keep()?,
                device.dbeta.mut_ptr_keep()?,
                mean.ptr()?,
                rstd.ptr()?,
                nodes as u64,
                frames as u64,
            )
        })?;
        Ok(grad_input)
    }
}

fn check_len(actual: usize, expected: usize) -> Result<(), LayerError> {
    if actual == expected {
        Ok(())
    } else {
        Err(LayerError::ShapeMismatch {
            expected: vec![expected],
            actual: vec![actual],
        })
    }
}

impl Layer for BatchNormalization {
    fn clear(&mut self) {
        self.saved.clear();
    }

    fn name(&self) -> &'static str {
        "BatchNormalization"
    }

    fn input_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.input_shape.clone()
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if self.input_shape.as_slice() == input_shape {
            return Ok(input_shape.to_vec());
        }
        let nodes = node_size(input_shape);
        if nodes == 0 {
            return Err(LayerError::InvalidParameter(
                "input shape must be non-empty".into(),
            ));
        }
        self.input_shape = input_shape.to_vec();
        self.gamma = vec![self.init_gamma; nodes];
        self.beta = vec![self.init_beta; nodes];
        self.dgamma = vec![0.0; nodes];
        self.dbeta = vec![0.0; nodes];
        self.running_mean = vec![0.0; nodes];
        self.running_var = vec![1.0; nodes];
        self.saved.clear();
        #[cfg(feature = "cuda")]
        {
            self.device = None;
        }
        Ok(input_shape.to_vec())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let input = &f32_input(input)?;
        self.ensure_input_shape(input)?;
        let train = train && !self.parameter_lock;
        #[cfg(feature = "cuda")]
        if super::device::use_device(input) {
            return self.forward_device(input, train);
        }
        self.pull_to_host()?;
        self.forward_host(input, train)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        if self.parameter_lock {
            self.saved.pop_last();
            return self.backward_lock(grad_output);
        }
        let saved = self.saved.pop("BatchNormalization")?;
        require_f32(grad_output)?;
        let input = &saved.input;
        if grad_output.frame_size() != input.frame_size()
            || grad_output.node_size() != input.node_size()
        {
            return Err(LayerError::ShapeMismatch {
                expected: vec![input.frame_size(), input.node_size()],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        match &saved.stats {
            Stats::Host { mean, rstd } => self.backward_host(input, grad_output, mean, rstd),
            #[cfg(feature = "cuda")]
            Stats::Device { mean, rstd } => self.backward_device(input, grad_output, mean, rstd),
        }
    }

    fn command(&mut self, args: &[&str]) {
        super::parameter_lock_command(args, &mut self.parameter_lock);
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(Parameter<'_>)) {
        if self.parameter_lock {
            return;
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            let len = self.gamma.len();
            if !self.fix_gamma
                && let (Ok(value), Ok(grad)) =
                    (device.gamma.mut_ptr_keep(), device.dgamma.mut_ptr_keep())
            {
                visitor(Parameter::Device { value, grad, len });
            }
            if !self.fix_beta
                && let (Ok(value), Ok(grad)) =
                    (device.beta.mut_ptr_keep(), device.dbeta.mut_ptr_keep())
            {
                visitor(Parameter::Device { value, grad, len });
            }
            return;
        }
        if !self.fix_gamma {
            visitor(Parameter::Host {
                value: &mut self.gamma,
                grad: &mut self.dgamma,
            });
        }
        if !self.fix_beta {
            visitor(Parameter::Host {
                value: &mut self.beta,
                grad: &mut self.dbeta,
            });
        }
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("BatchNormalization_fp32");
        w.i64(1);
        w.activation_base(&self.input_shape);
        w.bool(false); // bypass
        w.bool(false); // host_only
        w.bool(false); // host_simd
        w.bool(self.fix_gamma);
        w.bool(self.fix_beta);
        w.f32(self.momentum);
        w.f32(self.init_gamma);
        w.f32(self.init_beta);
        // BinaryBrain4 keeps the parameters as 1-D tensors of the node count.
        // (`[0]` before the input shape is set).
        let nodes = [if self.input_shape.is_empty() {
            0
        } else {
            node_size(&self.input_shape)
        }];
        w.tensor_any_f32(&nodes, &self.gamma()?);
        w.tensor_any_f32(&nodes, &self.beta()?);
        w.tensor_f32(&nodes, &self.running_mean()?);
        w.tensor_f32(&nodes, &self.running_var()?);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["BatchNormalization_fp32"])?;
        r.version(&[1])?;
        let shape = r.activation_base()?;
        r.bool()?; // bypass
        r.bool()?; // host_only
        r.bool()?; // host_simd
        let fix_gamma = r.bool()?;
        let fix_beta = r.bool()?;
        let momentum = r.f32()?;
        let init_gamma = r.f32()?;
        let init_beta = r.f32()?;
        let (_, gamma) = r.tensor_any_f32()?;
        let (_, beta) = r.tensor_any_f32()?;
        let (_, mean) = r.tensor_f32()?;
        let (_, var) = r.tensor_f32()?;
        self.momentum = momentum;
        self.init_gamma = init_gamma;
        self.init_beta = init_beta;
        self.fix_gamma = fix_gamma;
        self.fix_beta = fix_beta;
        self.input_shape.clear();
        if shape.is_empty() {
            // Saved before the input shape was set.
            *self = Self::new()
                .with_momentum(momentum)
                .with_initial(init_gamma, init_beta)
                .with_fixed(fix_gamma, fix_beta);
            return Ok(());
        }
        self.set_input_shape(&shape)?;
        self.set_gamma_beta(&gamma, &beta)?;
        self.set_running_stats(&mean, &var)
    }
}
