// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Optimizers with BinaryBrain4's update rules.
//!
//! ```text
//! SGD:     p -= lr * g
//! AdaGrad: h += g * g
//!          p -= lr * g / (sqrt(h) + 1e-7)
//! Adam:    lr_t = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
//!          m += (1 - beta1) * (g - m)
//!          v += (1 - beta2) * (g * g - v)
//!          p -= lr_t * m / (sqrt(v) + 1e-7)
//! ```
//!
//! Like BinaryBrain4's `Optimizer::Update`, [`update`](OptimizerAdam::update)
//! is `step` followed by `zero_grad`. Host parameters are updated on the CPU
//! and device parameters (see [`Parameter::Device`]) with CUDA kernels.

use super::{Layer, LayerError, ObjectReader, ObjectWriter, Parameter};

/// Per-parameter state arrays (AdaGrad `h`, Adam `m` / `v`), kept where the
/// parameter lives.
enum Slots {
    Host(Vec<Vec<f32>>),
    #[cfg(feature = "cuda")]
    Device(Vec<super::device::DeviceArray>, usize),
}

impl Slots {
    fn zeros(count: usize, len: usize) -> Self {
        Self::Host(vec![vec![0.0; len]; count])
    }

    fn len(&self) -> Option<usize> {
        match self {
            Self::Host(slots) => slots.first().map(Vec::len),
            #[cfg(feature = "cuda")]
            Self::Device(_, len) => Some(*len),
        }
    }

    #[cfg(feature = "cuda")]
    fn move_to_host(&mut self) -> Result<(), LayerError> {
        if let Self::Device(slots, len) = self {
            let host = slots
                .iter()
                .map(|slot| slot.to_vec(*len))
                .collect::<Result<_, _>>()?;
            *self = Self::Host(host);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn move_to_device(&mut self, len: usize) -> Result<(), LayerError> {
        if let Self::Host(slots) = self {
            let device = slots
                .iter()
                .map(|slot| super::device::DeviceArray::from_slice(slot))
                .collect::<Result<_, _>>()?;
            *self = Self::Device(device, len);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Sgd { lr: f32 },
    AdaGrad { lr: f32 },
    Adam { lr_t: f32, beta1: f32, beta2: f32 },
}

impl Rule {
    fn slot_count(self) -> usize {
        match self {
            Self::Sgd { .. } => 0,
            Self::AdaGrad { .. } => 1,
            Self::Adam { .. } => 2,
        }
    }
}

/// Visits every parameter of `model` with its state slots.
fn apply(
    slots: &mut Vec<Slots>,
    model: &mut dyn Layer,
    rule: Rule,
    clear: bool,
) -> Result<(), LayerError> {
    let mut index = 0;
    let mut result = Ok(());
    model.visit_parameters(&mut |parameter| {
        if result.is_ok() {
            result = apply_one(slots, index, parameter, rule, clear);
        }
        index += 1;
    });
    result?;
    model.after_update();
    Ok(())
}

#[allow(irrefutable_let_patterns)] // only the host variant exists without CUDA
fn apply_one(
    slots: &mut Vec<Slots>,
    index: usize,
    parameter: Parameter<'_>,
    rule: Rule,
    clear: bool,
) -> Result<(), LayerError> {
    let len = parameter.len();
    let count = rule.slot_count();
    if slots.len() <= index {
        slots.push(Slots::zeros(count, len));
    }
    if count > 0 && slots[index].len() != Some(len) {
        slots[index] = Slots::zeros(count, len);
    }
    match parameter {
        Parameter::Host { value, grad } => {
            #[cfg(feature = "cuda")]
            slots[index].move_to_host()?;
            let Slots::Host(state) = &mut slots[index] else {
                unreachable!("host slots were just installed");
            };
            match rule {
                Rule::Sgd { lr } => {
                    for (p, &g) in value.iter_mut().zip(grad.iter()) {
                        *p -= lr * g;
                    }
                }
                Rule::AdaGrad { lr } => {
                    let h = &mut state[0];
                    for i in 0..value.len() {
                        let g = grad[i];
                        h[i] += g * g;
                        value[i] -= lr * g / (h[i].sqrt() + 1.0e-7);
                    }
                }
                Rule::Adam { lr_t, beta1, beta2 } => {
                    let (m, v) = state.split_at_mut(1);
                    let (m, v) = (&mut m[0], &mut v[0]);
                    for i in 0..value.len() {
                        let g = grad[i];
                        m[i] += (1.0 - beta1) * (g - m[i]);
                        v[i] += (1.0 - beta2) * (g * g - v[i]);
                        value[i] -= lr_t * m[i] / (v[i].sqrt() + 1.0e-7);
                    }
                }
            }
            if clear {
                grad.fill(0.0);
            }
        }
        #[cfg(feature = "cuda")]
        Parameter::Device { value, grad, len } => {
            slots[index].move_to_device(len)?;
            let Slots::Device(state, _) = &slots[index] else {
                unreachable!("device slots were just installed");
            };
            let (kind, lr, beta1, beta2) = match rule {
                Rule::Sgd { lr } => (0, lr, 0.0, 0.0),
                Rule::AdaGrad { lr } => (1, lr, 0.0, 0.0),
                Rule::Adam { lr_t, beta1, beta2 } => (2, lr_t, beta1, beta2),
            };
            let s0 = match state.first() {
                Some(slot) => slot.mut_ptr_keep()?,
                None => std::ptr::null_mut(),
            };
            let s1 = match state.get(1) {
                Some(slot) => slot.mut_ptr_keep()?,
                None => std::ptr::null_mut(),
            };
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_layers_optimizer_update(
                    kind,
                    value,
                    grad,
                    s0,
                    s1,
                    len as u64,
                    lr,
                    beta1,
                    beta2,
                    i32::from(clear),
                )
            })?;
        }
    }
    Ok(())
}

/// Clears every gradient of `model` (BinaryBrain4 `Optimizer::ZeroGrad`).
pub fn zero_grad(model: &mut dyn Layer) -> Result<(), LayerError> {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut result = Ok(());
    model.visit_parameters(&mut |parameter| {
        if result.is_err() {
            return;
        }
        match parameter {
            Parameter::Host { grad, .. } => grad.fill(0.0),
            #[cfg(feature = "cuda")]
            Parameter::Device { grad, len, .. } => {
                result = super::device::check(unsafe {
                    crate::cuda::runtime::bb5_cuda_memset(grad.cast(), 0, (len * 4) as u64)
                });
            }
        }
    });
    result
}

/// SGD optimizer (BinaryBrain4 `OptimizerSgd`): `p -= lr * g`.
pub struct OptimizerSgd {
    learning_rate: f32,
    slots: Vec<Slots>,
}

impl Default for OptimizerSgd {
    fn default() -> Self {
        Self::new(0.001)
    }
}

impl OptimizerSgd {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            slots: Vec::new(),
        }
    }

    /// BinaryBrain4 `OptimizerSgd_fp32` object (the learning rate).
    pub fn dump_object(&self, writer: &mut ObjectWriter) {
        writer.header("OptimizerSgd_fp32");
        writer.i64(1);
        writer.i64(0);
        writer.f32(self.learning_rate);
    }

    pub fn load_object(&mut self, reader: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        reader.expect_header(&["OptimizerSgd_fp32"])?;
        reader.version(&[1])?;
        reader.version(&[0])?;
        self.learning_rate = reader.f32()?;
        Ok(())
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) {
        self.learning_rate = learning_rate;
    }

    /// Applies the gradients to the parameters (`step`) without clearing them.
    pub fn step(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        let rule = Rule::Sgd {
            lr: self.learning_rate,
        };
        apply(&mut self.slots, model, rule, false)
    }

    /// `step` followed by `zero_grad`.
    pub fn update(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        let rule = Rule::Sgd {
            lr: self.learning_rate,
        };
        apply(&mut self.slots, model, rule, true)
    }
}

/// AdaGrad optimizer (BinaryBrain4 `OptimizerAdaGrad`).
pub struct OptimizerAdaGrad {
    learning_rate: f32,
    slots: Vec<Slots>,
}

impl Default for OptimizerAdaGrad {
    fn default() -> Self {
        Self::new(0.01)
    }
}

impl OptimizerAdaGrad {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            slots: Vec::new(),
        }
    }

    /// BinaryBrain4 `OptimizerAdaGrad_fp32` object (the learning rate).
    pub fn dump_object(&self, writer: &mut ObjectWriter) {
        writer.header("OptimizerAdaGrad_fp32");
        writer.i64(1);
        writer.i64(0);
        writer.f32(self.learning_rate);
    }

    pub fn load_object(&mut self, reader: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        reader.expect_header(&["OptimizerAdaGrad_fp32"])?;
        reader.version(&[1])?;
        reader.version(&[0])?;
        self.learning_rate = reader.f32()?;
        Ok(())
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) {
        self.learning_rate = learning_rate;
    }

    /// Applies the gradients to the parameters (`step`) without clearing them.
    pub fn step(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        let rule = Rule::AdaGrad {
            lr: self.learning_rate,
        };
        apply(&mut self.slots, model, rule, false)
    }

    /// `step` followed by `zero_grad`.
    pub fn update(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        let rule = Rule::AdaGrad {
            lr: self.learning_rate,
        };
        apply(&mut self.slots, model, rule, true)
    }
}

/// Adam optimizer (BinaryBrain4 `OptimizerAdam`).
pub struct OptimizerAdam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    b1: f32,
    b2: f32,
    slots: Vec<Slots>,
}

impl Default for OptimizerAdam {
    fn default() -> Self {
        Self::new(0.001, 0.9, 0.999)
    }
}

impl OptimizerAdam {
    pub fn new(learning_rate: f32, beta1: f32, beta2: f32) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            b1: beta1,
            b2: beta2,
            slots: Vec::new(),
        }
    }

    /// BinaryBrain4 `OptimizerAdam_fp32` object: the hyperparameters and the
    /// bias correction state (`beta^t`), not the moment estimates.
    pub fn dump_object(&self, writer: &mut ObjectWriter) {
        writer.header("OptimizerAdam_fp32");
        writer.i64(1);
        writer.i64(0);
        writer.f32(self.learning_rate);
        writer.f32(self.beta1);
        writer.f32(self.beta2);
        writer.i32(0); // BinaryBrain4 m_iter (never counted)
        writer.f32(self.b1);
        writer.f32(self.b2);
    }

    pub fn load_object(&mut self, reader: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        reader.expect_header(&["OptimizerAdam_fp32"])?;
        reader.version(&[1])?;
        reader.version(&[0])?;
        self.learning_rate = reader.f32()?;
        self.beta1 = reader.f32()?;
        self.beta2 = reader.f32()?;
        reader.i32()?;
        self.b1 = reader.f32()?;
        self.b2 = reader.f32()?;
        Ok(())
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) {
        self.learning_rate = learning_rate;
    }

    fn run(&mut self, model: &mut dyn Layer, clear: bool) -> Result<(), LayerError> {
        let rule = Rule::Adam {
            lr_t: self.learning_rate * (1.0 - self.b2).sqrt() / (1.0 - self.b1),
            beta1: self.beta1,
            beta2: self.beta2,
        };
        apply(&mut self.slots, model, rule, clear)?;
        self.b1 *= self.beta1;
        self.b2 *= self.beta2;
        Ok(())
    }

    /// Applies the gradients to the parameters (`step`) without clearing them.
    pub fn step(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        self.run(model, false)
    }

    /// Updates every parameter of `model` and clears the gradients.
    pub fn update(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        self.run(model, true)
    }
}
