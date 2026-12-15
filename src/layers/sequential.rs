//! Layer containers.

use super::{Layer, LayerError};
use crate::tensor::FrameBuffer;
use std::sync::{Arc, Mutex};

/// Runs layers in order; backward runs them in reverse order.
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_layers(layers: Vec<Box<dyn Layer>>) -> Self {
        Self { layers }
    }

    pub fn push(&mut self, layer: Box<dyn Layer>) {
        self.layers.push(layer);
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Layer for Sequential {
    fn name(&self) -> &'static str {
        "Sequential"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let mut shape = input_shape.to_vec();
        for layer in &mut self.layers {
            shape = layer.set_input_shape(&shape)?;
        }
        Ok(shape)
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let mut x = input.clone();
        for layer in &mut self.layers {
            x = layer.forward(&x, train)?;
        }
        Ok(x)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let mut dy = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            dy = layer.backward(&dy)?;
        }
        Ok(dy)
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(crate::layers::Parameter<'_>)) {
        for layer in &mut self.layers {
            layer.visit_parameters(visitor);
        }
    }

    fn after_update(&mut self) {
        for layer in &mut self.layers {
            layer.after_update();
        }
    }
}

/// A layer shared between several owners (used by the Python binding, where
/// a layer object stays accessible after it is put into a container).
pub struct Shared<T: Layer>(pub Arc<Mutex<T>>);

impl<T: Layer> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: Layer> Shared<T> {
    pub fn new(layer: T) -> Self {
        Self(Arc::new(Mutex::new(layer)))
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, T> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl<T: Layer> Layer for Shared<T> {
    fn name(&self) -> &'static str {
        self.lock().name()
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.lock().set_input_shape(input_shape)
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        self.lock().forward(input, train)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        self.lock().backward(grad_output)
    }

    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(crate::layers::Parameter<'_>)) {
        self.lock().visit_parameters(visitor);
    }

    fn after_update(&mut self) {
        self.lock().after_update();
    }
}
