// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Depthwise dense affine layer with quantization (BinaryBrain4
//! `DepthwiseDenseAffineQuantize`).
//!
//! The input nodes are split into `depth` groups of `input_point` nodes and
//! the output nodes into `depth` groups of `output_point` nodes; group `d`
//! of the output is an affine map of group `d` of the input:
//!
//! `y[d·op + o] = bQ[d][o] + Σ_i xQ[d·ip + i] · WQ[d][o][i]`
//!
//! - `WQ`, `bQ`: the weights quantized to `weight_bits` signed bits with
//!   step `weight_scale` (when `quantize` and `weight_bits > 0`),
//! - `xQ`: the input quantized to `input_bits` (when `quantize` and
//!   `input_bits > 0`),
//! - signed quantization (BinaryBrain4's host `Tensor::Quantize`):
//!   clamp to `[-2^(bits-1), 2^(bits-1) - 1]·scale`, then
//!   `floor(v / scale + 0.5)·scale`.
//!
//! The backward pass is the straight-through estimator: `dx` uses `WQ`,
//! `dW` uses `xQ`. `output_bits` and `output_scale` are stored but not used,
//! as in BinaryBrain4.

use super::object::{ObjectReader, ObjectWriter};
use super::{Layer, LayerError, Parameter, eval_bool, f32_input, node_size, require_f32};
use crate::tensor::{DType, FrameBuffer};

/// Signed quantization with BinaryBrain4's host arithmetic
/// (`quantize_signed` in `bb/Utility.h`). `scale` must be positive.
pub fn quantize_signed(value: f32, bits: u32, scale: f32) -> f32 {
    let lo = (-(1i32 << (bits - 1))) as f32 * scale;
    let hi = ((1i32 << (bits - 1)) - 1) as f32 * scale;
    let value = value.max(lo).min(hi);
    let int_value = (value / scale + 0.5).floor() as i32;
    int_value as f32 * scale
}

/// BinaryBrain4's default step of `bits` bits: `1 / 2^(bits - 1)`.
pub(crate) fn default_scale(bits: i32, scale: f32) -> f32 {
    if bits > 0 && scale <= 0.0 {
        1.0 / (1i64 << (bits - 1)) as f32
    } else {
        scale
    }
}

/// Builder options of [`DepthwiseDenseAffineQuantize`] (BinaryBrain4
/// `create_t`).
#[derive(Clone, Debug)]
pub struct DepthwiseDenseAffineQuantizeConfig {
    pub output_shape: Vec<usize>,
    /// Input nodes per group; `0` derives it from `depth_size` or the output.
    pub input_point_size: usize,
    /// Number of groups; `0` derives it from `input_point_size` or uses
    /// `output_shape[0]`.
    pub depth_size: usize,
    pub quantize: bool,
    pub weight_bits: i32,
    pub output_bits: i32,
    pub input_bits: i32,
    pub weight_scale: f32,
    pub output_scale: f32,
    pub input_scale: f32,
    pub initialize_std: f32,
    /// `""` (uniform `±sqrt(1 / inputs)`), `"he"`, `"xavier"`, `"normal"`,
    /// `"uniform"`.
    pub initializer: String,
    pub seed: u64,
}

impl Default for DepthwiseDenseAffineQuantizeConfig {
    fn default() -> Self {
        Self {
            output_shape: Vec::new(),
            input_point_size: 0,
            depth_size: 0,
            quantize: true,
            weight_bits: 8,
            output_bits: 16,
            input_bits: 0,
            weight_scale: 1.0 / 256.0,
            output_scale: 1.0 / 256.0,
            input_scale: 1.0 / 256.0,
            initialize_std: 0.01,
            initializer: String::new(),
            seed: 1,
        }
    }
}

pub struct DepthwiseDenseAffineQuantize {
    config: DepthwiseDenseAffineQuantizeConfig,
    /// BinaryBrain4 `DepthwiseDenseAffine` (no quantization, its own object
    /// format); see [`DepthwiseDenseAffineQuantize::new_plain`].
    plain: bool,
    /// BinaryBrain4 `binary` command (stored, no effect).
    binary_mode: bool,
    parameter_lock: bool,
    input_shape: Vec<usize>,
    depth: usize,
    input_point: usize,
    output_point: usize,
    /// `[depth][output_point][input_point]`.
    w: Vec<f32>,
    /// `[depth][output_point]`.
    b: Vec<f32>,
    dw: Vec<f32>,
    db: Vec<f32>,
    saved_input: Option<FrameBuffer>,
    #[cfg(feature = "cuda")]
    device: Option<DeviceState>,
}

#[cfg(feature = "cuda")]
struct DeviceState {
    w: super::device::DeviceArray,
    b: super::device::DeviceArray,
    dw: super::device::DeviceArray,
    db: super::device::DeviceArray,
}

impl DepthwiseDenseAffineQuantize {
    pub fn new(mut config: DepthwiseDenseAffineQuantizeConfig) -> Result<Self, LayerError> {
        if config.output_shape.is_empty() || node_size(&config.output_shape) == 0 {
            return Err(LayerError::InvalidParameter(
                "DepthwiseDenseAffineQuantize: output shape must be non-empty".into(),
            ));
        }
        for bits in [config.weight_bits, config.output_bits, config.input_bits] {
            if !(0..=31).contains(&bits) {
                return Err(LayerError::InvalidParameter(format!(
                    "DepthwiseDenseAffineQuantize: bit width {bits} is out of range"
                )));
            }
        }
        config.weight_scale = default_scale(config.weight_bits, config.weight_scale);
        config.output_scale = default_scale(config.output_bits, config.output_scale);
        config.input_scale = default_scale(config.input_bits, config.input_scale);
        Ok(Self {
            config,
            plain: false,
            binary_mode: false,
            parameter_lock: false,
            input_shape: Vec::new(),
            depth: 0,
            input_point: 0,
            output_point: 0,
            w: Vec::new(),
            b: Vec::new(),
            dw: Vec::new(),
            db: Vec::new(),
            saved_input: None,
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// BinaryBrain4 `DepthwiseDenseAffine`: the same layer without
    /// quantization (the quantization options are ignored), saved as
    /// `DepthwiseDenseAffine_fp32`.
    pub fn new_plain(mut config: DepthwiseDenseAffineQuantizeConfig) -> Result<Self, LayerError> {
        config.quantize = false;
        let mut layer = Self::new(config)?;
        layer.plain = true;
        Ok(layer)
    }

    /// `true` for a BinaryBrain4 `DepthwiseDenseAffine` (see [`Self::new_plain`]).
    pub fn is_plain(&self) -> bool {
        self.plain
    }

    pub fn output_shape(&self) -> &[usize] {
        &self.config.output_shape
    }

    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    /// `(depth, output_point, input_point)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.depth, self.output_point, self.input_point)
    }

    pub fn quantize(&self) -> bool {
        self.config.quantize
    }

    fn weight_bits(&self) -> u32 {
        if self.config.quantize && self.config.weight_bits > 0 {
            self.config.weight_bits as u32
        } else {
            0
        }
    }

    fn input_bits(&self) -> u32 {
        if self.config.quantize && self.config.input_bits > 0 {
            self.config.input_bits as u32
        } else {
            0
        }
    }

    fn quantize_values(values: &[f32], bits: u32, scale: f32) -> Vec<f32> {
        if bits == 0 {
            return values.to_vec();
        }
        values
            .iter()
            .map(|&v| quantize_signed(v, bits, scale))
            .collect()
    }

    pub fn weights(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.w.to_vec(self.w.len());
        }
        Ok(self.w.clone())
    }

    pub fn bias(&self) -> Result<Vec<f32>, LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.b.to_vec(self.b.len());
        }
        Ok(self.b.clone())
    }

    /// `(dW, db)`.
    pub fn gradients(&self) -> Result<(Vec<f32>, Vec<f32>), LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return Ok((
                device.dw.to_vec(self.dw.len())?,
                device.db.to_vec(self.db.len())?,
            ));
        }
        Ok((self.dw.clone(), self.db.clone()))
    }

    /// Quantized weights (BinaryBrain4 `WQ()`; the plain weights when
    /// quantization is off).
    pub fn quantized_weights(&self) -> Result<Vec<f32>, LayerError> {
        Ok(Self::quantize_values(
            &self.weights()?,
            self.weight_bits(),
            self.config.weight_scale,
        ))
    }

    /// Quantized bias (BinaryBrain4 `bQ()`, with the weight bits).
    pub fn quantized_bias(&self) -> Result<Vec<f32>, LayerError> {
        Ok(Self::quantize_values(
            &self.bias()?,
            self.weight_bits(),
            self.config.weight_scale,
        ))
    }

    pub fn set_parameters(&mut self, w: &[f32], b: &[f32]) -> Result<(), LayerError> {
        if w.len() != self.w.len() || b.len() != self.b.len() {
            return Err(LayerError::ShapeMismatch {
                expected: vec![self.w.len(), self.b.len()],
                actual: vec![w.len(), b.len()],
            });
        }
        self.pull_to_host()?;
        self.w.copy_from_slice(w);
        self.b.copy_from_slice(b);
        Ok(())
    }

    fn pull_to_host(&mut self) -> Result<(), LayerError> {
        #[cfg(feature = "cuda")]
        if let Some(device) = self.device.take() {
            self.w = device.w.to_vec(self.w.len())?;
            self.b = device.b.to_vec(self.b.len())?;
            self.dw = device.dw.to_vec(self.dw.len())?;
            self.db = device.db.to_vec(self.db.len())?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_device(&mut self) -> Result<&DeviceState, LayerError> {
        use super::device::DeviceArray;
        if self.device.is_none() {
            self.device = Some(DeviceState {
                w: DeviceArray::from_slice(&self.w)?,
                b: DeviceArray::from_slice(&self.b)?,
                dw: DeviceArray::from_slice(&self.dw)?,
                db: DeviceArray::from_slice(&self.db)?,
            });
        }
        Ok(self.device.as_ref().expect("device state"))
    }

    /// Group sizes for `input_nodes` inputs (BinaryBrain4 `SetInputShape`).
    fn resolve_dims(&self, input_nodes: usize) -> Result<(usize, usize, usize), LayerError> {
        let output_nodes = node_size(&self.config.output_shape);
        let depth = if self.config.depth_size > 0 {
            self.config.depth_size
        } else {
            input_nodes
                .checked_div(self.config.input_point_size)
                .unwrap_or(self.config.output_shape[0])
        };
        if depth == 0
            || input_nodes == 0
            || !output_nodes.is_multiple_of(depth)
            || !input_nodes.is_multiple_of(depth)
        {
            return Err(LayerError::InvalidParameter(format!(
                "DepthwiseDenseAffineQuantize: {input_nodes} inputs and {output_nodes} outputs \
                 cannot be split into {depth} groups"
            )));
        }
        Ok((depth, input_nodes / depth, output_nodes / depth))
    }

    fn initialize(&mut self) {
        let inputs = node_size(&self.input_shape) as f64;
        let std = self.config.initialize_std as f64;
        let mut rng = super::Rng::new(self.config.seed);
        let kind = self.config.initializer.to_ascii_lowercase();
        let sample = |rng: &mut super::Rng| -> f32 {
            match kind.as_str() {
                "he" => rng.normal(0.0, (2.0 / inputs).sqrt()) as f32,
                "xavier" => rng.normal(0.0, (1.0 / inputs).sqrt()) as f32,
                "normal" => rng.normal(0.0, std) as f32,
                "uniform" => {
                    let k = std * 3.0f64.sqrt();
                    (rng.next_f64() * 2.0 * k - k) as f32
                }
                _ => {
                    let k = (1.0 / inputs).sqrt();
                    (rng.next_f64() * 2.0 * k - k) as f32
                }
            }
        };
        let weights = self.depth * self.output_point * self.input_point;
        let outputs = self.depth * self.output_point;
        self.w = (0..weights).map(|_| sample(&mut rng)).collect();
        self.b = (0..outputs).map(|_| sample(&mut rng)).collect();
        self.dw = vec![0.0; weights];
        self.db = vec![0.0; outputs];
    }

    /// The input as F32 with the input quantization applied.
    fn quantized_input(&self, input: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        quantize_buffer(
            &f32_input(input)?,
            self.input_bits(),
            self.config.input_scale,
        )
    }

    fn forward_host(&self, x: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = x.frame_size();
        let (depth, op, ip) = self.dims();
        let wq = self.quantized_weights()?;
        let bq = self.quantized_bias()?;
        let output = FrameBuffer::new(frames, self.config.output_shape.clone(), DType::F32, true)?;
        x.with_f32_host(|x, x_stride| {
            output.with_f32_host_mut(true, |y, y_stride| {
                for d in 0..depth {
                    for o in 0..op {
                        let out_node = d * op + o;
                        let w = &wq[out_node * ip..(out_node + 1) * ip];
                        for frame in 0..frames {
                            let mut acc = bq[out_node];
                            for (i, &w) in w.iter().enumerate() {
                                acc += x[(d * ip + i) * x_stride + frame] * w;
                            }
                            y[out_node * y_stride + frame] = acc;
                        }
                    }
                }
            })
        })??;
        Ok(output)
    }

    fn backward_host(
        &mut self,
        x: &FrameBuffer,
        dy: &FrameBuffer,
    ) -> Result<FrameBuffer, LayerError> {
        let frames = x.frame_size();
        let (depth, op, ip) = self.dims();
        let wq = self.quantized_weights()?;
        let grad_input = FrameBuffer::new(frames, self.input_shape.clone(), DType::F32, true)?;
        let (dw, db) = (&mut self.dw, &mut self.db);
        x.with_f32_host(|x, x_stride| {
            dy.with_f32_host(|dy, dy_stride| {
                grad_input.with_f32_host_mut(true, |dx, dx_stride| {
                    for d in 0..depth {
                        for i in 0..ip {
                            let in_node = d * ip + i;
                            for frame in 0..frames {
                                let mut acc = 0.0f32;
                                for o in 0..op {
                                    let out_node = d * op + o;
                                    acc += dy[out_node * dy_stride + frame] * wq[out_node * ip + i];
                                }
                                dx[in_node * dx_stride + frame] = acc;
                            }
                        }
                        for o in 0..op {
                            let out_node = d * op + o;
                            let g = &dy[out_node * dy_stride..out_node * dy_stride + frames];
                            db[out_node] += g.iter().sum::<f32>();
                            for i in 0..ip {
                                let xs =
                                    &x[(d * ip + i) * x_stride..(d * ip + i) * x_stride + frames];
                                dw[out_node * ip + i] +=
                                    g.iter().zip(xs).map(|(&g, &x)| g * x).sum::<f32>();
                            }
                        }
                    }
                })
            })
        })???;
        Ok(grad_input)
    }

    #[cfg(feature = "cuda")]
    fn forward_device(&mut self, x: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let frames = x.frame_size();
        let (depth, op, ip) = self.dims();
        let bits = self.weight_bits();
        let scale = self.config.weight_scale;
        let shape = self.config.output_shape.clone();
        let device = self.ensure_device()?;
        let output = super::device::device_buffer(frames, &shape)?;
        let (xp, x_stride) = x.f32_device_ptr()?;
        let (y, y_stride) = output.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::layers::bb5_depthwise_dense_forward(
                xp,
                x_stride as u64,
                y,
                y_stride as u64,
                device.w.ptr()?,
                device.b.ptr()?,
                depth as u64,
                op as u64,
                ip as u64,
                bits as i32,
                scale,
                frames as u64,
            )
        })?;
        Ok(output)
    }

    #[cfg(feature = "cuda")]
    fn backward_device(
        &mut self,
        x: &FrameBuffer,
        dy: &FrameBuffer,
    ) -> Result<FrameBuffer, LayerError> {
        let frames = x.frame_size();
        let (depth, op, ip) = self.dims();
        let bits = self.weight_bits();
        let scale = self.config.weight_scale;
        let input_shape = self.input_shape.clone();
        let device = self.ensure_device()?;
        let grad_input = super::device::device_buffer(frames, &input_shape)?;
        let (xp, x_stride) = x.f32_device_ptr()?;
        let (dyp, dy_stride) = dy.f32_device_ptr()?;
        let (dx, dx_stride) = grad_input.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::layers::bb5_depthwise_dense_backward(
                xp,
                x_stride as u64,
                dyp,
                dy_stride as u64,
                dx,
                dx_stride as u64,
                device.w.ptr()?,
                device.dw.mut_ptr_keep()?,
                device.db.mut_ptr_keep()?,
                depth as u64,
                op as u64,
                ip as u64,
                bits as i32,
                scale,
                frames as u64,
            )
        })?;
        Ok(grad_input)
    }
}

impl Layer for DepthwiseDenseAffineQuantize {
    fn clear(&mut self) {
        self.saved_input = None;
    }

    fn input_shape(&self) -> Vec<usize> {
        DepthwiseDenseAffineQuantize::input_shape(self).to_vec()
    }

    fn output_shape(&self) -> Vec<usize> {
        DepthwiseDenseAffineQuantize::output_shape(self).to_vec()
    }

    fn name(&self) -> &'static str {
        if self.plain {
            "DepthwiseDenseAffine"
        } else {
            "DepthwiseDenseAffineQuantize"
        }
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        if self.input_shape.as_slice() == input_shape {
            return Ok(self.config.output_shape.clone());
        }
        let (depth, ip, op) = self.resolve_dims(node_size(input_shape))?;
        self.input_shape = input_shape.to_vec();
        self.depth = depth;
        self.input_point = ip;
        self.output_point = op;
        self.initialize();
        self.saved_input = None;
        #[cfg(feature = "cuda")]
        {
            self.device = None;
        }
        Ok(self.config.output_shape.clone())
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        if self.input_shape.as_slice() != input.node_shape() {
            self.set_input_shape(input.node_shape())?;
        }
        let x = self.quantized_input(input)?;
        #[cfg(feature = "cuda")]
        let output = if super::device::use_device(&x) {
            self.forward_device(&x)?
        } else {
            self.pull_to_host()?;
            self.forward_host(&x)?
        };
        #[cfg(not(feature = "cuda"))]
        let output = self.forward_host(&x)?;
        self.saved_input = train.then_some(x);
        Ok(output)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let x = self
            .saved_input
            .take()
            .ok_or(LayerError::NoForwardState("DepthwiseDenseAffineQuantize"))?;
        require_f32(grad_output)?;
        let outputs = node_size(&self.config.output_shape);
        if grad_output.frame_size() != x.frame_size() || grad_output.node_size() != outputs {
            return Err(LayerError::ShapeMismatch {
                expected: vec![x.frame_size(), outputs],
                actual: vec![grad_output.frame_size(), grad_output.node_size()],
            });
        }
        #[cfg(feature = "cuda")]
        if super::device::use_device(&x) && grad_output.is_device_available() {
            return self.backward_device(&x, grad_output);
        }
        self.pull_to_host()?;
        self.backward_host(&x, grad_output)
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(Parameter<'_>)) {
        if self.parameter_lock {
            return;
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            for (value, grad, len) in [
                (&device.w, &device.dw, self.w.len()),
                (&device.b, &device.db, self.b.len()),
            ] {
                if let (Ok(value), Ok(grad)) = (value.mut_ptr_keep(), grad.mut_ptr_keep()) {
                    visitor(Parameter::Device { value, grad, len });
                }
            }
            return;
        }
        visitor(Parameter::Host {
            value: &mut self.w,
            grad: &mut self.dw,
        });
        visitor(Parameter::Host {
            value: &mut self.b,
            grad: &mut self.db,
        });
    }

    fn command(&mut self, args: &[&str]) {
        super::parameter_lock_command(args, &mut self.parameter_lock);
        if let [command, value] = args {
            match *command {
                "quantize" if !self.plain => {
                    if let Some(v) = eval_bool(value) {
                        self.config.quantize = v;
                    }
                }
                "binary" => {
                    if let Some(v) = eval_bool(value) {
                        self.binary_mode = v;
                    }
                }
                _ => {}
            }
        }
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        let c = &self.config;
        if self.plain {
            w.header("DepthwiseDenseAffine_fp32");
            w.i64(2);
        } else {
            w.header("DepthwiseDenseAffineQuantize_fp32");
            w.i64(1);
        }
        w.model_base("");
        w.bool(false); // host_only
        w.bool(self.binary_mode);
        w.f32(c.initialize_std);
        w.string(&c.initializer);
        w.indices(&self.input_shape);
        w.indices(&c.output_shape);
        // BinaryBrain4 stores the group sizes resolved by SetInputShape.
        let (depth, input_point) = if self.input_shape.is_empty() {
            (c.depth_size, c.input_point_size)
        } else {
            (self.depth, self.input_point)
        };
        w.index(input_point);
        w.index(depth);
        w.bool(cfg!(feature = "cuda")); // cublasEnable
        if !self.plain {
            w.bool(c.quantize);
            w.i32(c.weight_bits);
            w.i32(c.output_bits);
            w.i32(c.input_bits);
            w.f32(c.weight_scale);
            w.f32(c.output_scale);
            w.f32(c.input_scale);
        }
        let (depth, op, ip) = self.dims();
        w.tensor_any_f32(&param_shape(&[depth, op, ip]), &self.weights()?);
        w.tensor_any_f32(&param_shape(&[depth, op]), &self.bias()?);
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.expect_header(&[
            "DepthwiseDenseAffineQuantize_fp32",
            "DepthwiseDenseAffine_fp32",
        ])?;
        let plain = name == "DepthwiseDenseAffine_fp32";
        let version = r.version(if plain { &[1, 2] } else { &[1] })?;
        r.model_base()?;
        r.bool()?; // host_only
        let binary_mode = r.bool()?;
        let initialize_std = r.f32()?;
        let initializer = r.string()?;
        let input_shape = r.indices()?;
        let output_shape = r.indices()?;
        let input_point = r.index()?;
        let depth = r.index()?;
        if !plain || version >= 2 {
            r.bool()?; // cublasEnable
        }
        let defaults = DepthwiseDenseAffineQuantizeConfig::default();
        let (quantize, weight_bits, output_bits, input_bits) = if plain {
            (
                false,
                defaults.weight_bits,
                defaults.output_bits,
                defaults.input_bits,
            )
        } else {
            (r.bool()?, r.i32()?, r.i32()?, r.i32()?)
        };
        let (weight_scale, output_scale, input_scale) = if plain {
            (
                defaults.weight_scale,
                defaults.output_scale,
                defaults.input_scale,
            )
        } else {
            (r.f32()?, r.f32()?, r.f32()?)
        };
        let (_, w) = r.tensor_any_f32()?;
        let (_, b) = r.tensor_any_f32()?;
        let config = DepthwiseDenseAffineQuantizeConfig {
            output_shape,
            input_point_size: input_point,
            depth_size: depth,
            quantize,
            weight_bits,
            output_bits,
            input_bits,
            weight_scale,
            output_scale,
            input_scale,
            initialize_std,
            initializer,
            seed: self.config.seed,
        };
        let mut layer = if plain {
            Self::new_plain(config)?
        } else {
            Self::new(config)?
        };
        layer.binary_mode = binary_mode;
        layer.parameter_lock = self.parameter_lock;
        if !input_shape.is_empty() {
            layer.set_input_shape(&input_shape)?;
            if w.len() != layer.w.len() || b.len() != layer.b.len() {
                return Err(LayerError::ShapeMismatch {
                    expected: vec![layer.w.len(), layer.b.len()],
                    actual: vec![w.len(), b.len()],
                });
            }
            layer.w = w;
            layer.b = b;
        }
        *self = layer;
        Ok(())
    }
}

/// Tensor shape as BinaryBrain4 writes it (an empty tensor has shape `[]`
/// before `SetInputShape`).
fn param_shape(shape: &[usize]) -> Vec<usize> {
    if shape.contains(&0) {
        Vec::new()
    } else {
        shape.to_vec()
    }
}

/// `input` (F32) quantized to `bits` signed bits with step `scale` into a
/// new buffer (`input` itself when `bits == 0`).
pub(crate) fn quantize_buffer(
    input: &FrameBuffer,
    bits: u32,
    scale: f32,
) -> Result<FrameBuffer, LayerError> {
    if bits == 0 {
        return Ok(input.clone());
    }
    #[cfg(feature = "cuda")]
    if super::device::use_device(input) {
        let output = super::device::device_buffer(input.frame_size(), input.node_shape())?;
        let (x, x_stride) = input.f32_device_ptr()?;
        let (y, y_stride) = output.f32_device_mut_ptr(true)?;
        super::device::check(unsafe {
            crate::cuda::kernels::layers::bb5_quantize_signed(
                x,
                x_stride as u64,
                y,
                y_stride as u64,
                input.node_size() as u64,
                input.frame_size() as u64,
                bits as i32,
                scale,
            )
        })?;
        return Ok(output);
    }
    let output = FrameBuffer::new(
        input.frame_size(),
        input.node_shape().to_vec(),
        DType::F32,
        true,
    )?;
    let frames = input.frame_size();
    input.with_f32_host(|x, x_stride| {
        output.with_f32_host_mut(true, |y, y_stride| {
            for node in 0..input.node_size() {
                for frame in 0..frames {
                    y[node * y_stride + frame] =
                        quantize_signed(x[node * x_stride + frame], bits, scale);
                }
            }
        })
    })??;
    Ok(output)
}
