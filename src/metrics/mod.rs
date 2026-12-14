use crate::tensor::{FrameBuffer, TensorError};

#[derive(Debug)]
pub enum MetricsError {
    Tensor(TensorError),
    ShapeMismatch,
}
impl std::fmt::Display for MetricsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "{e}"),
            Self::ShapeMismatch => write!(f, "metrics inputs have incompatible shapes"),
        }
    }
}
impl std::error::Error for MetricsError {}
impl From<TensorError> for MetricsError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

#[derive(Default)]
pub struct MetricsCategoricalAccuracy {
    correct: usize,
    count: usize,
}
impl MetricsCategoricalAccuracy {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.correct = 0;
        self.count = 0;
    }
    pub fn get(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.correct as f64 / self.count as f64
        }
    }

    pub fn calculate(&mut self, y: &FrameBuffer, target: &FrameBuffer) -> Result<(), MetricsError> {
        if y.frame_size() != target.frame_size()
            || y.node_shape() != target.node_shape()
            || y.node_size() == 0
        {
            return Err(MetricsError::ShapeMismatch);
        }

        let logits = y.to_vec()?;
        let labels = target.to_vec()?;
        for frame in 0..y.frame_size() {
            let offset = frame * y.node_size();
            let (mut yi, mut ti) = (0, 0);
            let (mut yv, mut tv) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut valid = false;
            for node in 0..y.node_size() {
                if logits[offset + node] > yv {
                    yv = logits[offset + node];
                    yi = node;
                }

                if labels[offset + node] > tv {
                    tv = labels[offset + node];
                    ti = node;
                }
                valid |= labels[offset + node] > 0.0;
            }
            if valid {
                self.count += 1;
                if yi == ti {
                    self.correct += 1;
                }
            }
        }
        Ok(())
    }
}
