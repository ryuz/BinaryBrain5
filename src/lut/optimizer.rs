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
//! update.

use super::Layer;

pub struct OptimizerAdam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    b1: f32,
    b2: f32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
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
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) {
        self.learning_rate = learning_rate;
    }

    /// Updates every parameter of `model` and clears the gradients.
    pub fn update(&mut self, model: &mut dyn Layer) {
        let lr_t = self.learning_rate * (1.0 - self.b2).sqrt() / (1.0 - self.b1);
        let (beta1, beta2) = (self.beta1, self.beta2);
        let (moments_m, moments_v) = (&mut self.m, &mut self.v);
        let mut index = 0;
        model.visit_parameters(&mut |params, grads| {
            if moments_m.len() <= index {
                moments_m.push(vec![0.0; params.len()]);
                moments_v.push(vec![0.0; params.len()]);
            }
            let (m, v) = (&mut moments_m[index], &mut moments_v[index]);
            if m.len() != params.len() {
                *m = vec![0.0; params.len()];
                *v = vec![0.0; params.len()];
            }
            for i in 0..params.len() {
                let g = grads[i];
                m[i] += (1.0 - beta1) * (g - m[i]);
                v[i] += (1.0 - beta2) * (g * g - v[i]);
                params[i] -= lr_t * m[i] / (v[i].sqrt() + 1.0e-7);
            }
            grads.fill(0.0);
            index += 1;
        });
        self.b1 *= self.beta1;
        self.b2 *= self.beta2;
        model.after_update();
    }
}
