// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Adam optimizer with BinaryBrain4's update rule.
//!
//! ```text
//! lr_t = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
//! m += (1 - beta1) * (g - m)
//! v += (1 - beta2) * (g * g - v)
//! p -= lr_t * m / (sqrt(v) + 1e-7)
//! ```
//!
//! Like BinaryBrain4's `Optimizer::Update`, gradients are cleared after each
//! update. Host parameters are updated on the CPU and device parameters
//! (see [`Parameter::Device`]) with a CUDA kernel.

use super::{Layer, LayerError, Parameter};

/// Adam moments of one parameter array, kept where the parameter lives.
enum Moments {
    Host {
        m: Vec<f32>,
        v: Vec<f32>,
    },
    #[cfg(feature = "cuda")]
    Device {
        m: super::device::DeviceArray,
        v: super::device::DeviceArray,
        len: usize,
    },
}

impl Moments {
    fn len(&self) -> usize {
        match self {
            Self::Host { m, .. } => m.len(),
            #[cfg(feature = "cuda")]
            Self::Device { len, .. } => *len,
        }
    }

    fn into_host(self) -> Result<(Vec<f32>, Vec<f32>), LayerError> {
        match self {
            Self::Host { m, v } => Ok((m, v)),
            #[cfg(feature = "cuda")]
            Self::Device { m, v, len } => Ok((m.to_vec(len)?, v.to_vec(len)?)),
        }
    }
}

pub struct OptimizerAdam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    b1: f32,
    b2: f32,
    moments: Vec<Moments>,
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
            moments: Vec::new(),
        }
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) {
        self.learning_rate = learning_rate;
    }

    /// Updates every parameter of `model` and clears the gradients.
    pub fn update(&mut self, model: &mut dyn Layer) -> Result<(), LayerError> {
        let lr_t = self.learning_rate * (1.0 - self.b2).sqrt() / (1.0 - self.b1);
        let (beta1, beta2) = (self.beta1, self.beta2);
        let moments = &mut self.moments;
        let mut index = 0;
        let mut result = Ok(());
        model.visit_parameters(&mut |parameter| {
            if result.is_ok() {
                result = update_one(moments, index, parameter, lr_t, beta1, beta2);
            }
            index += 1;
        });
        result?;
        self.b1 *= self.beta1;
        self.b2 *= self.beta2;
        model.after_update();
        Ok(())
    }
}

#[allow(irrefutable_let_patterns)] // only the host variant exists without CUDA
fn update_one(
    moments: &mut Vec<Moments>,
    index: usize,
    parameter: Parameter<'_>,
    lr_t: f32,
    beta1: f32,
    beta2: f32,
) -> Result<(), LayerError> {
    let len = parameter.len();
    if moments.len() <= index {
        moments.push(Moments::Host {
            m: vec![0.0; len],
            v: vec![0.0; len],
        });
    }
    if moments[index].len() != len {
        moments[index] = Moments::Host {
            m: vec![0.0; len],
            v: vec![0.0; len],
        };
    }
    match parameter {
        Parameter::Host { value, grad } => {
            if !matches!(moments[index], Moments::Host { .. }) {
                let previous = std::mem::replace(
                    &mut moments[index],
                    Moments::Host {
                        m: Vec::new(),
                        v: Vec::new(),
                    },
                );
                let (m, v) = previous.into_host()?;
                moments[index] = Moments::Host { m, v };
            }
            let Moments::Host { m, v } = &mut moments[index] else {
                unreachable!("host moments were just installed");
            };
            for i in 0..value.len() {
                let g = grad[i];
                m[i] += (1.0 - beta1) * (g - m[i]);
                v[i] += (1.0 - beta2) * (g * g - v[i]);
                value[i] -= lr_t * m[i] / (v[i].sqrt() + 1.0e-7);
            }
            grad.fill(0.0);
        }
        #[cfg(feature = "cuda")]
        Parameter::Device { value, grad, len } => {
            use super::device::DeviceArray;
            if let Moments::Host { m, v } = &moments[index] {
                moments[index] = Moments::Device {
                    m: DeviceArray::from_slice(m)?,
                    v: DeviceArray::from_slice(v)?,
                    len,
                };
            }
            let Moments::Device { m, v, .. } = &moments[index] else {
                unreachable!("device moments were just installed");
            };
            super::device::check(unsafe {
                crate::cuda::kernels::lut::bb5_layers_adam_update(
                    value,
                    grad,
                    m.mut_ptr_keep()?,
                    v.mut_ptr_keep()?,
                    len as u64,
                    lr_t,
                    beta1,
                    beta2,
                )
            })?;
        }
    }
    Ok(())
}
