// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BinaryBrain4 compatible `BinaryDenseAffine`: `DenseAffine`, then
//! `BatchNormalization` (`batch_norm`) and `Binarize` (`activation`).

use super::object::{self, ObjectReader, ObjectWriter};
use super::{BatchNormalization, Binarize, Layer, LayerError, Parameter};
use crate::models::DenseAffine;
use crate::tensor::FrameBuffer;

pub struct BinaryDenseAffine {
    affine: DenseAffine,
    batch_norm: BatchNormalization,
    activation: Binarize,
    bn_enable: bool,
    act_enable: bool,
    /// BinaryBrain4 `memory_saving` (stored and saved; BinaryBrain5 keeps
    /// the intermediate buffers either way).
    memory_saving: bool,
    bit_dtype: bool,
}

impl BinaryDenseAffine {
    /// The three layers as BinaryBrain4 builds them. `activation` gives the
    /// binarization levels and `bit_dtype` its output type (`Binarize` with
    /// `with_bit_output` for `bin_dtype=BIT`).
    pub fn new(
        affine: DenseAffine,
        batch_norm: BatchNormalization,
        activation: Binarize,
        bit_dtype: bool,
    ) -> Self {
        Self {
            affine,
            batch_norm,
            activation,
            bn_enable: true,
            act_enable: true,
            memory_saving: true,
            bit_dtype,
        }
    }

    pub fn with_batch_norm(mut self, enable: bool) -> Self {
        self.bn_enable = enable;
        self
    }

    pub fn with_activation(mut self, enable: bool) -> Self {
        self.act_enable = enable;
        self
    }

    pub fn with_memory_saving(mut self, enable: bool) -> Self {
        self.memory_saving = enable;
        self
    }

    pub fn affine(&self) -> &DenseAffine {
        &self.affine
    }

    pub fn affine_mut(&mut self) -> &mut DenseAffine {
        &mut self.affine
    }

    pub fn batch_norm(&self) -> &BatchNormalization {
        &self.batch_norm
    }

    pub fn batch_norm_mut(&mut self) -> &mut BatchNormalization {
        &mut self.batch_norm
    }

    pub fn activation(&self) -> &Binarize {
        &self.activation
    }
}

impl Layer for BinaryDenseAffine {
    fn name(&self) -> &'static str {
        "BinaryDenseAffine"
    }

    fn set_input_shape(&mut self, input_shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        let shape = self.affine.set_input_shape(input_shape)?;
        let shape = self.batch_norm.set_input_shape(&shape)?;
        self.activation.set_input_shape(&shape)
    }

    fn forward(&mut self, input: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        // All three layers take the shape, also the disabled ones (BinaryBrain4).
        if self.batch_norm.input_shape().is_empty()
            || self.affine.input_shape().as_slice() != input.node_shape()
        {
            self.set_input_shape(input.node_shape())?;
        }
        let mut x = self.affine.forward(input, train)?;
        if self.bn_enable {
            x = self.batch_norm.forward(&x, train)?;
        }
        if self.act_enable {
            x = self.activation.forward(&x, train)?;
        }
        Ok(x)
    }

    fn backward(&mut self, grad_output: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let mut dy = grad_output.clone();
        if self.act_enable {
            dy = self.activation.backward(&dy)?;
        }
        if self.bn_enable {
            dy = self.batch_norm.backward(&dy)?;
        }
        self.affine.backward(&dy)
    }

    /// The affine and batch normalization parameters (the latter also when
    /// `batch_norm` is off, as BinaryBrain4).
    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(Parameter<'_>)) {
        self.affine.visit_parameters(visitor);
        self.batch_norm.visit_parameters(visitor);
    }

    fn after_update(&mut self) {
        self.affine.after_update();
        self.batch_norm.after_update();
    }

    fn command(&mut self, args: &[&str]) {
        if let [command, value] = args
            && let Some(value) = super::eval_bool(value)
        {
            match *command {
                "memory_saving" => self.memory_saving = value,
                "batch_norm" => self.bn_enable = value,
                "activation" => self.act_enable = value,
                _ => {}
            }
        }
    }

    fn visit_layers(&self, visitor: &mut dyn FnMut(&dyn Layer)) {
        visitor(&self.affine);
        if self.bn_enable {
            visitor(&self.batch_norm);
        }
        if self.act_enable {
            visitor(&self.activation);
        }
    }

    fn visit_layers_mut(&mut self, visitor: &mut dyn FnMut(&mut dyn Layer)) {
        visitor(&mut self.affine);
        visitor(&mut self.batch_norm);
        visitor(&mut self.activation);
    }

    fn input_shape(&self) -> Vec<usize> {
        self.affine.input_shape()
    }

    fn output_shape(&self) -> Vec<usize> {
        self.activation.output_shape()
    }

    fn dump_object(&self, w: &mut ObjectWriter) -> Result<(), LayerError> {
        w.header(&format!(
            "BinaryDenseAffine_{}_fp32",
            object::binary_type_name(self.bit_dtype)
        ));
        w.i64(1);
        w.model_base("");
        w.bool(self.memory_saving);
        w.bool(self.bn_enable);
        w.bool(self.act_enable);
        self.affine.dump_object(w)?;
        self.batch_norm.dump_object(w)?;
        self.activation.dump_object(w)
    }

    fn load_object(&mut self, r: &mut ObjectReader<'_>) -> Result<(), LayerError> {
        let name = r.header()?;
        self.bit_dtype = object::parse_binary_name(&name, "BinaryDenseAffine_")?;
        r.version(&[1])?;
        r.model_base()?;
        self.memory_saving = r.bool()?;
        self.bn_enable = r.bool()?;
        self.act_enable = r.bool()?;
        self.affine.load_object(r)?;
        self.batch_norm.load_object(r)?;
        self.activation.load_object(r)
    }
}
