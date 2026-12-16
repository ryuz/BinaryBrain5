// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! BIT frame buffers (`bin_dtype=BIT`): the LUT layers must give exactly the
//! results of the F32 (0/1) representation.

use super::*;
use crate::tensor::{DType, FrameBuffer};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn device_available() -> bool {
    cfg!(feature = "cuda")
        && crate::memory::Memory::new(4, false)
            .map(|m| m.is_device_available())
            .unwrap_or(false)
}

/// Host-only, and the device when there is one.
fn sides() -> Vec<bool> {
    if device_available() {
        vec![true, false]
    } else {
        vec![true]
    }
}

fn f32s(buffer: &FrameBuffer) -> Vec<f32> {
    buffer
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

#[test]
fn bit_conversion_round_trips() {
    let (frames, shape) = (77usize, [3usize, 5]);
    let mut rng = Lcg(3);
    let bits: Vec<f64> = (0..frames * 15)
        .map(|_| if rng.next() > 0.5 { 1.0 } else { 0.0 })
        .collect();
    let expected =
        FrameBuffer::from_values(frames, shape.to_vec(), DType::Bit, bits.clone(), true).unwrap();
    for host_only in sides() {
        let x =
            FrameBuffer::from_values(frames, shape.to_vec(), DType::F32, bits.clone(), host_only)
                .unwrap();
        let packed = x.to_bit().unwrap();
        assert!(packed.is_bit());
        assert_eq!(packed.is_device_available(), !host_only);
        assert_eq!(packed.to_vec().unwrap(), bits, "host_only={host_only}");
        // The packed bytes of every valid frame equal BinaryBrain4's layout.
        for node in 0..15 {
            for frame in 0..frames {
                assert_eq!(
                    packed.get(frame, node).unwrap(),
                    expected.get(frame, node).unwrap()
                );
            }
        }
        let unpacked = packed.to_f32().unwrap();
        assert_eq!(unpacked.dtype(), DType::F32);
        assert_eq!(unpacked.to_vec().unwrap(), bits);
    }
}

fn lut_cnn(bit: bool) -> Sequential {
    let conv1 = Convolution2d::new(
        Box::new(Sequential::from_layers(vec![
            Box::new(
                DifferentiableLut::new(vec![48])
                    .unwrap()
                    .with_bit_dtype(bit),
            ),
            Box::new(AverageLut::new(vec![8]).unwrap().with_bit_dtype(bit)),
        ])),
        3,
        3,
    )
    .unwrap()
    .with_bit_dtype(bit);
    let conv2 = Convolution2d::new(
        Box::new(Sequential::from_layers(vec![
            Box::new(
                DifferentiableLut::new(vec![60])
                    .unwrap()
                    .with_seed(2)
                    .with_bit_dtype(bit),
            ),
            Box::new(
                DifferentiableLut::new(vec![10])
                    .unwrap()
                    .with_connection(Connection::Serial)
                    .with_bit_dtype(bit),
            ),
        ])),
        3,
        3,
    )
    .unwrap()
    .with_bit_dtype(bit);
    Sequential::from_layers(vec![
        Box::new(RealToBinary::new(3).unwrap().with_bit_dtype(bit)),
        Box::new(conv1),
        Box::new(MaxPooling::new(2, 2).unwrap().with_binary(true)),
        Box::new(conv2),
        Box::new(BinaryToReal::new(3).unwrap().with_bit_dtype(bit)),
    ])
}

/// Three training steps and an inference of the LUT CNN; frame counts are
/// not multiples of 32 so the packed padding is exercised.
#[test]
fn lut_network_bit_matches_f32() {
    let (frames, shape) = (13usize, [1usize, 12, 12]);
    let mut rng = Lcg(11);
    let x: Vec<f64> = (0..frames * 144).map(|_| rng.next() as f64).collect();
    let dy: Vec<f64> = (0..frames * 90)
        .map(|_| (rng.next() - 0.5) as f64)
        .collect();
    for host_only in sides() {
        let mut nets = [lut_cnn(false), lut_cnn(true)];
        let mut optimizers = [OptimizerAdam::default(), OptimizerAdam::default()];
        for step in 0..4 {
            let train = step < 3;
            let mut results = Vec::new();
            for (net, optimizer) in nets.iter_mut().zip(optimizers.iter_mut()) {
                let input = FrameBuffer::from_values(
                    frames,
                    shape.to_vec(),
                    DType::F32,
                    x.clone(),
                    host_only,
                )
                .unwrap();
                let y = net.forward(&input, train).unwrap();
                assert_eq!(y.dtype(), DType::F32);
                if !train {
                    results.push((f32s(&y), Vec::new(), Vec::new()));
                    continue;
                }
                let grad = FrameBuffer::from_values(
                    frames,
                    vec![10, 3, 3],
                    DType::F32,
                    dy.clone(),
                    host_only,
                )
                .unwrap();
                let dx = net.backward(&grad).unwrap();
                optimizer.update(net).unwrap();
                let mut params = Vec::new();
                net.visit_parameters(&mut |p| params.extend(p.to_host().unwrap().0));
                results.push((f32s(&y), f32s(&dx), params));
            }
            let side = if host_only { "host" } else { "device" };
            assert_eq!(results[0].0, results[1].0, "{side} step {step}: forward");
            if host_only {
                assert_eq!(results[0].1, results[1].1, "{side} step {step}: dx");
                assert_eq!(results[0].2, results[1].2, "{side} step {step}: params");
            } else {
                // The CUDA backward sums with atomicAdd, whose order varies
                // between runs (also between two F32 runs).
                assert_close(&results[1].1, &results[0].1, 1.0e-4, side, step, "dx");
                assert_close(&results[1].2, &results[0].2, 1.0e-4, side, step, "params");
            }
        }
    }
}

fn assert_close(
    actual: &[f32],
    expected: &[f32],
    tolerance: f32,
    side: &str,
    step: usize,
    what: &str,
) {
    assert_eq!(actual.len(), expected.len());
    let max = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max <= tolerance,
        "{side} step {step}: {what} differs by {max}"
    );
}

/// The intermediate frame buffers are BIT, so they take 1/32 of the memory.
#[test]
fn bit_layers_output_bit_frame_buffers() {
    let frames = 40usize;
    let mut rng = Lcg(5);
    let x: Vec<f64> = (0..frames * 16).map(|_| rng.next() as f64).collect();
    for host_only in sides() {
        let input =
            FrameBuffer::from_values(frames, vec![16], DType::F32, x.clone(), host_only).unwrap();
        let mut r2b = RealToBinary::new(2).unwrap().with_bit_dtype(true);
        let b = r2b.forward(&input, false).unwrap();
        assert!(b.is_bit());
        let mut dlut = DifferentiableLut::new(vec![12])
            .unwrap()
            .with_bit_dtype(true);
        let y = dlut.forward(&b, false).unwrap();
        assert!(y.is_bit());
        let mut alut = AverageLut::new(vec![4]).unwrap().with_bit_dtype(true);
        let a = alut.forward(&y, false).unwrap();
        assert!(a.is_bit());
        let mut blut = BinaryLut::from_layer(&dlut).unwrap().with_bit_dtype(true);
        let z = blut.forward(&b, false).unwrap();
        assert!(z.is_bit());
        assert_eq!(
            z.to_vec().unwrap(),
            y.to_vec().unwrap(),
            "host_only={host_only}"
        );
        // F32 BinaryLut on the same (BIT) input gives the same values.
        let mut blut_f32 = BinaryLut::from_layer(&dlut).unwrap();
        let z32 = blut_f32.forward(&b, false).unwrap();
        assert_eq!(z32.dtype(), DType::F32);
        assert_eq!(z32.to_vec().unwrap(), y.to_vec().unwrap());
        let mut bin = Binarize::new().with_threshold(0.5).with_bit_output();
        let c = bin.forward(&input, false).unwrap();
        assert!(c.is_bit());
        let expected: Vec<f64> = x.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
        assert_eq!(c.to_vec().unwrap(), expected);
        // FP32 layers take BIT input.
        let mut dense = crate::models::DenseAffine::with_output_shape(vec![3]).unwrap();
        let d = dense.forward(&y, false).unwrap();
        assert_eq!(d.dtype(), DType::F32);
        let mut b2r = BinaryToReal::new(2).unwrap().with_bit_dtype(true);
        assert_eq!(b2r.forward(&b, false).unwrap().dtype(), DType::F32);
    }
}
