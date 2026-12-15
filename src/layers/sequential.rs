//! Layer containers.

use super::object::{ObjectReader, ObjectWriter};
use super::{Filter2dInfo, Layer, LayerError, LutTable};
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

    fn visit_layers(&self, visitor: &mut dyn FnMut(&dyn Layer)) {
        for layer in &self.layers {
            visitor(layer.as_ref());
        }
    }

    fn visit_layers_mut(&mut self, visitor: &mut dyn FnMut(&mut dyn Layer)) {
        for layer in &mut self.layers {
            visitor(layer.as_mut());
        }
    }

    /// BinaryBrain4's Python `Sequential` format (version 2: name, layer
    /// count, layers).
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("Sequential");
        w.i64(2);
        w.string("");
        w.index(self.layers.len());
        for layer in &self.layers {
            layer.dump_object(w)?;
        }
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["Sequential"])?;
        if r.version(&[1, 2])? == 2 {
            r.string()?;
        }
        let count = r.index()?;
        if count != self.layers.len() {
            return Err(LayerError::InvalidParameter(format!(
                "Sequential object has {count} layers, the network has {}",
                self.layers.len()
            )));
        }
        for layer in &mut self.layers {
            layer.load_object(r)?;
        }
        Ok(())
    }
}

/// A layer shared between several owners (used by the Python binding, where
/// a layer object stays accessible after it is put into a container).
/// It also carries the instance name (BinaryBrain4 `set_name`).
pub struct Shared<T: Layer>(pub Arc<Mutex<T>>, Arc<Mutex<String>>);

impl<T: Layer> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0), Arc::clone(&self.1))
    }
}

impl<T: Layer> Shared<T> {
    pub fn new(layer: T) -> Self {
        Self(Arc::new(Mutex::new(layer)), Arc::default())
    }

    pub fn set_name(&self, name: &str) {
        *self
            .1
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = name.to_string();
    }

    /// The instance name, or `""` when not named.
    pub fn get_name(&self) -> String {
        self.1
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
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

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        self.lock().dump_object(w)
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        self.lock().load_object(r)
    }

    fn lut_table(&self) -> Result<Option<LutTable>, LayerError> {
        self.lock().lut_table()
    }

    fn visit_layers(&self, visitor: &mut dyn FnMut(&dyn Layer)) {
        self.lock().visit_layers(visitor);
    }

    fn filter2d(&self) -> Option<Filter2dInfo> {
        self.lock().filter2d()
    }

    fn command(&mut self, args: &[&str]) {
        self.lock().command(args);
    }

    fn visit_layers_mut(&mut self, visitor: &mut dyn FnMut(&mut dyn Layer)) {
        self.lock().visit_layers_mut(visitor);
    }

    fn instance_name(&self) -> Option<String> {
        let name = self.get_name();
        (!name.is_empty()).then_some(name)
    }
}
