// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Micro benchmark of the LUT layers (CPU).
//! `cargo run --release --example lut_bench`
use binarybrain5::{AverageLut, DifferentiableLut, Layer};
use binarybrain5::{DType, FrameBuffer};
use std::time::Instant;

fn bits(frames: usize, nodes: usize, seed: u64) -> FrameBuffer {
    let buffer = FrameBuffer::new(frames, vec![nodes], DType::F32, true).unwrap();
    let mut state = seed;
    buffer
        .with_f32_host_mut(true, |values, _| {
            for v in values.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = if (state >> 40) & 1 == 1 { 1.0 } else { 0.0 };
            }
        })
        .unwrap();
    buffer
}

fn main() {
    let frames = 64 * 7 * 576;
    let t = Instant::now();
    let x = bits(frames, 324, 1);
    println!("make input  {:.3}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let b = FrameBuffer::new(frames, vec![432], DType::F32, true).unwrap();
    b.with_f32_host_mut(true, |v, _| v.fill(0.0)).unwrap();
    println!("alloc+fill  {:.3}s (446MB)", t.elapsed().as_secs_f64());
    let mut lut = DifferentiableLut::new(vec![432]).unwrap();
    lut.set_input_shape(&[324]).unwrap();
    let mut avg = AverageLut::new(vec![72]).unwrap();
    for _ in 0..3 {
        let t = Instant::now();
        let y = lut.forward(&x, true).unwrap();
        let t1 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let z = avg.forward(&y, true).unwrap();
        let t2 = t.elapsed().as_secs_f64();
        let dz = bits(frames, 72, 3);
        let t = Instant::now();
        let dy = avg.backward(&dz).unwrap();
        let t3 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        lut.backward(&dy).unwrap();
        let t4 = t.elapsed().as_secs_f64();
        drop(z);
        println!("dlut fwd {t1:.3}s  avg fwd {t2:.3}s  avg bwd {t3:.3}s  dlut bwd {t4:.3}s");
    }
}
