//! Minimal native Rust LUT operator pipeline.

use binarybrain5::{
    BinaryToReal, DType, DifferentiableLut, FrameBuffer, FrameBufferOperator, RealToBinary,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = FrameBuffer::from_values(
        2,
        vec![4],
        DType::F32,
        vec![0.0, 0.25, 0.75, 1.0, 1.0, 0.5, 0.0, 0.9],
        true,
    )?;
    let binarize = RealToBinary::with_frame_modulation(0.5, 1);
    let mut lut = DifferentiableLut::new(2, 2)?;
    lut.set_connection(false, 1);
    let restore = BinaryToReal::with_frame_integration(-1.0, 1.0, 1);

    let binary = binarize.forward(&input)?;
    let transformed = lut.forward(&binary)?;
    let output = restore.forward(&transformed)?;
    println!("LUT output: {:?}", output.to_vec()?);

    Ok(())
}
