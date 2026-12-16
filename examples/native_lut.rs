// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Minimal native Rust LUT network: frame modulation -> DifferentiableLut
//! -> frame integration, one training step with Adam.
//!
//! The layer API follows BinaryBrain4 (`Sequential`, `forward(x, train)`,
//! `backward(dy)`, `OptimizerAdam::update`).

use binarybrain5::{
    BinaryToReal, DType, DifferentiableLut, FrameBuffer, Layer, OptimizerAdam, RealToBinary,
    Sequential,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = FrameBuffer::from_values(
        2,
        vec![4],
        DType::F32,
        vec![0.0, 0.25, 0.75, 1.0, 1.0, 0.5, 0.0, 0.9],
        true,
    )?;
    let mut net = Sequential::from_layers(vec![
        Box::new(RealToBinary::new(7)?),
        Box::new(DifferentiableLut::new(vec![2])?),
        Box::new(BinaryToReal::new(7)?),
    ]);
    net.set_input_shape(&[4])?;

    let output = net.forward(&input, true)?;
    println!("LUT output: {:?}", output.to_vec()?);

    let grad = FrameBuffer::from_values(2, vec![2], DType::F32, vec![1.0, -1.0, -1.0, 1.0], true)?;
    net.backward(&grad)?;
    let mut optimizer = OptimizerAdam::default();
    optimizer.update(&mut net)?;
    println!(
        "updated output: {:?}",
        net.forward(&input, false)?.to_vec()?
    );
    Ok(())
}
