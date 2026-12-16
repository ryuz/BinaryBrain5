// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `Switcher`: named models of which one (the current
//! model) runs. Used for distillation, to swap a dense layer for a LUT layer.

use super::object::{ObjectReader, ObjectWriter};
use super::{Layer, LayerError};
use crate::tensor::FrameBuffer;

#[derive(Default)]
pub struct Switcher {
    models: Vec<(String, Box<dyn Layer>)>,
    current: Option<usize>,
}

impl Switcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a model, or replaces the model of the same name.
    pub fn insert(&mut self, name: &str, model: Box<dyn Layer>) {
        match self.models.iter_mut().find(|(n, _)| n == name) {
            Some(entry) => entry.1 = model,
            None => self.models.push((name.to_string(), model)),
        }
    }

    /// Selects the current model; unknown names are ignored (as in
    /// BinaryBrain4).
    pub fn switch_model(&mut self, name: &str) {
        if let Some(index) = self.models.iter().position(|(n, _)| n == name) {
            self.current = Some(index);
        }
    }

    pub fn current_model_name(&self) -> Option<&str> {
        self.current.map(|index| self.models[index].0.as_str())
    }

    pub fn model_names(&self) -> Vec<String> {
        self.models.iter().map(|(name, _)| name.clone()).collect()
    }

    fn current_mut(&mut self) -> Result<&mut Box<dyn Layer>, LayerError> {
        match self.current {
            Some(index) => Ok(&mut self.models[index].1),
            None => Err(LayerError::InvalidParameter(
                "Switcher: no model is selected (use switch_model)".into(),
            )),
        }
    }
}

impl Layer for Switcher {
    fn name(&self) -> &'static str {
        "Switcher"
    }

    /// Sets the input shape of every model; all must give the same output
    /// shape.
    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let mut output: Option<Vec<usize>> = None;
        for (name, model) in &mut self.models {
            let shape = model.set_input_shape(input_shape)?;
            if let Some(previous) = &output
                && *previous != shape
            {
                return Err(LayerError::InvalidParameter(format!(
                    "Switcher: model {name:?} gives output shape {shape:?}, \
                     the others {previous:?}"
                )));
            }
            output = Some(shape);
        }
        output.ok_or_else(|| LayerError::InvalidParameter("Switcher: no models".into()))
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        self.current_mut()?.forward(input, train)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        self.current_mut()?.backward(grad_output)
    }

    /// The parameters of the current model.
    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(super::Parameter<'_>)) {
        if let Ok(model) = self.current_mut() {
            model.visit_parameters(visitor);
        }
    }

    fn after_update(&mut self) {
        if let Ok(model) = self.current_mut() {
            model.after_update();
        }
    }

    /// BinaryBrain4's Python `Switcher` format: header, version 1, current
    /// model name, model count, then name and object of every model.
    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header("Switcher");
        w.i64(1);
        w.string(self.current_model_name().unwrap_or(""));
        w.index(self.models.len());
        for (name, model) in &self.models {
            w.string(name);
            model.dump_object(w)?;
        }
        Ok(())
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        r.expect_header(&["Switcher"])?;
        r.version(&[1])?;
        let current = r.string()?;
        let count = r.index()?;
        if count != self.models.len() {
            return Err(LayerError::InvalidParameter(format!(
                "Switcher object has {count} models, the network has {}",
                self.models.len()
            )));
        }
        for _ in 0..count {
            let name = r.string()?;
            let model = self
                .models
                .iter_mut()
                .find(|(n, _)| *n == name)
                .ok_or_else(|| {
                    LayerError::InvalidParameter(format!(
                        "Switcher object has model {name:?}, the network does not"
                    ))
                })?;
            model.1.load_object(r)?;
        }
        self.switch_model(&current);
        Ok(())
    }

    /// The current model (for the Verilog export and LUT tables).
    fn visit_layers(&self, visitor: &mut dyn FnMut(&dyn Layer)) {
        if let Some(index) = self.current {
            visitor(self.models[index].1.as_ref());
        }
    }

    fn input_shape(&self) -> Vec<usize> {
        self.current
            .map(|i| self.models[i].1.input_shape())
            .unwrap_or_default()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.current
            .map(|i| self.models[i].1.output_shape())
            .unwrap_or_default()
    }

    /// `switch_model <name>`.
    fn command(&mut self, args: &[&str]) {
        if let ["switch_model", name] = args {
            self.switch_model(name);
        }
    }

    /// Commands reach the current model only (BinaryBrain4).
    fn visit_layers_mut(&mut self, visitor: &mut dyn FnMut(&mut dyn Layer)) {
        if let Ok(model) = self.current_mut() {
            visitor(model.as_mut());
        }
    }
}
