// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Minimal native Rust usage of BinaryBrain5.

use binarybrain5::{DType, FrameBuffer, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lhs = Tensor::from_values(
        vec![2, 3],
        DType::F32,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        true,
    )?;
    let rhs = Tensor::from_values(vec![2, 3], DType::F32, vec![10.0; 6], true)?;
    let sum = lhs.add(&rhs)?;
    println!(
        "Tensor shape: {:?}, values: {:?}",
        sum.shape(),
        sum.to_vec()?
    );

    let frames = FrameBuffer::from_values(
        3,
        vec![2],
        DType::F32,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        true,
    )?;
    println!(
        "FrameBuffer shape: frames={}, nodes={:?}, values: {:?}",
        frames.frame_size(),
        frames.node_shape(),
        frames.to_vec()?
    );

    Ok(())
}
