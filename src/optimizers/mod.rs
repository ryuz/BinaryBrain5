use crate::operators::{DifferentiableLut, OperatorError};
#[cfg(feature = "cuda")]
use crate::tensor::{DType, Tensor};

pub struct OptimizerAdam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    step: usize,
    m: Vec<f32>,
    v: Vec<f32>,
    #[cfg(feature = "cuda")]
    m_device: Option<Tensor>,
    #[cfg(feature = "cuda")]
    v_device: Option<Tensor>,
}

impl OptimizerAdam {
    pub fn new(learning_rate: f32, beta1: f32, beta2: f32) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon: 1.0e-7,
            step: 0,
            m: Vec::new(),
            v: Vec::new(),
            #[cfg(feature = "cuda")]
            m_device: None,
            #[cfg(feature = "cuda")]
            v_device: None,
        }
    }
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }
    pub fn set_learning_rate(&mut self, value: f32) {
        self.learning_rate = value;
    }
    pub fn update_lut(&mut self, lut: &mut DifferentiableLut) -> Result<(), OperatorError> {
        let size = lut.table_size();
        if self.m.len() != size {
            self.m = vec![0.0; size];
            self.v = vec![0.0; size];
        }
        self.step += 1;
        let b1t = 1.0 - self.beta1.powi(self.step as i32);
        let b2t = 1.0 - self.beta2.powi(self.step as i32);

        #[cfg(feature = "cuda")]
        if lut.device_state_active() {
            if self.m_device.as_ref().map(Tensor::size) != Some(size) {
                self.m_device = Some(Tensor::from_values(
                    vec![size],
                    DType::F32,
                    vec![0.0; size],
                    false,
                )?);
                self.v_device = Some(Tensor::from_values(
                    vec![size],
                    DType::F32,
                    vec![0.0; size],
                    false,
                )?);
            }
            lut.adam_update_cuda(
                self.m_device.as_ref().expect("Adam moments initialized"),
                self.v_device.as_ref().expect("Adam moments initialized"),
                self.learning_rate,
                self.beta1,
                self.beta2,
                b1t,
                b2t,
                self.epsilon,
            )?;
            return Ok(());
        }

        let gradients = lut.gradients();
        let lr = self.learning_rate;
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let epsilon = self.epsilon;
        let mut table = lut.table().to_vec();
        for i in 0..gradients.len() {
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * gradients[i];
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * gradients[i] * gradients[i];
            table[i] -= lr * (self.m[i] / b1t) / ((self.v[i] / b2t).sqrt() + epsilon);
        }
        lut.set_table(&table)
    }
}
