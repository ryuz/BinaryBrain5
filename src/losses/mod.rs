use crate::tensor::{DType, FrameBuffer, TensorError};

#[derive(Debug)]
pub enum LossError {
    Tensor(TensorError),
    ShapeMismatch,
}

impl std::fmt::Display for LossError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::ShapeMismatch => write!(f, "loss inputs have incompatible shapes"),
        }
    }
}
impl std::error::Error for LossError {}
impl From<TensorError> for LossError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

pub struct LossSoftmaxCrossEntropy {
    loss: f64,
    target_count: f64,
}

impl Default for LossSoftmaxCrossEntropy {
    fn default() -> Self {
        Self {
            loss: 0.0,
            target_count: 0.0,
        }
    }
}

impl LossSoftmaxCrossEntropy {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.loss = 0.0;
        self.target_count = 0.0;
    }
    pub fn get(&self) -> f64 {
        if self.target_count == 0.0 {
            0.0
        } else {
            self.loss / self.target_count
        }
    }

    pub fn calculate(
        &mut self,
        y: &FrameBuffer,
        target: &FrameBuffer,
    ) -> Result<FrameBuffer, LossError> {
        if y.frame_size() != target.frame_size()
            || y.node_shape() != target.node_shape()
            || y.node_size() == 0
        {
            return Err(LossError::ShapeMismatch);
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        let mut gradient = vec![0.0; logits.len()];
        for frame in 0..y.frame_size() {
            let offset = frame * y.node_size();
            let max = logits[offset..offset + y.node_size()]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let exp: Vec<f64> = logits[offset..offset + y.node_size()]
                .iter()
                .map(|v| (*v - max).exp())
                .collect();
            let sum = exp.iter().sum::<f64>().max(f64::EPSILON);
            let target_sum: f64 = labels[offset..offset + y.node_size()].iter().sum();
            if target_sum <= 0.0 {
                continue;
            }

            self.target_count += target_sum;
            for node in 0..y.node_size() {
                let p = exp[node] / sum;
                let t = labels[offset + node];
                if t > 0.0 {
                    self.loss -= t * (p + 1.0e-7).ln();
                }
                gradient[offset + node] = (target_sum * p - t) / target_sum;
            }
        }
        Ok(FrameBuffer::from_values(
            y.frame_size(),
            y.node_shape().to_vec(),
            DType::F32,
            gradient,
            !(y.is_device_available() || target.is_device_available()),
        )?)
    }
}
