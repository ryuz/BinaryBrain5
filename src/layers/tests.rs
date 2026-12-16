// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Tests of the BinaryBrain4 compatible layers.

use super::*;
use crate::tensor::{DType, FrameBuffer};

/// Frame-major `[frame][node]` values -> host F32 frame buffer.
fn buffer(frames: usize, shape: &[usize], values: &[f32]) -> FrameBuffer {
    FrameBuffer::from_values(
        frames,
        shape.to_vec(),
        DType::F32,
        values.iter().map(|&v| v as f64).collect(),
        true,
    )
    .unwrap()
}

/// Frame buffer -> frame-major `[frame][node]` values.
fn values(buffer: &FrameBuffer) -> Vec<f32> {
    buffer
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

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

#[test]
fn real_to_binary_uses_binarybrain4_thresholds() {
    // Modulated frame f is 1 when (x - f/7) * 7 > 0.5, i.e. x > (f + 0.5) / 7.
    let mut layer = RealToBinary::new(7).unwrap();
    let x = buffer(2, &[1], &[0.637, 0.5]);
    let y = values(&layer.forward(&x, true).unwrap());
    assert_eq!(&y[..7], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    assert_eq!(&y[7..], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

    let dy: Vec<f32> = (0..14).map(|i| i as f32).collect();
    let dx = values(&layer.backward(&buffer(14, &[1], &dy)).unwrap());
    assert_eq!(dx, vec![21.0, 70.0]);
}

#[test]
fn binary_to_real_averages_frames_and_spreads_gradients() {
    let mut layer = BinaryToReal::new(4).unwrap();
    let x = buffer(4, &[2], &[1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    assert_eq!(values(&layer.forward(&x, true).unwrap()), vec![0.75, 0.25]);
    let dx = values(&layer.backward(&buffer(1, &[2], &[4.0, -8.0])).unwrap());
    assert_eq!(dx, vec![1.0, -2.0, 1.0, -2.0, 1.0, -2.0, 1.0, -2.0]);
    // Shape errors are reported instead of panicking.
    layer.forward(&x, true).unwrap();
    assert!(layer.backward(&buffer(1, &[3], &[0.0; 3])).is_err());
}

#[test]
fn average_lut_is_a_strict_majority_vote() {
    let mut layer = AverageLut::new(vec![2]).unwrap();
    // 12 inputs, serial connection: node 0 <- inputs 0..6, node 1 <- 6..12.
    let mut x = vec![0.0f32; 12];
    x[..3].fill(1.0); // 3 of 6 -> tie -> 0
    x[6..10].fill(1.0); // 4 of 6 -> 1
    let y = values(&layer.forward(&buffer(1, &[12], &x), true).unwrap());
    assert_eq!(y, vec![0.0, 1.0]);
    let dx = values(&layer.backward(&buffer(1, &[2], &[6.0, 12.0])).unwrap());
    assert_eq!(&dx[..6], &[1.0; 6]);
    assert_eq!(&dx[6..], &[2.0; 6]);
}

#[test]
fn max_pooling_follows_binarybrain4_bit_semantics() {
    let mut layer = MaxPooling::new(2, 2).unwrap().with_binary(true);
    // 1 channel, 3x3 -> ceil -> 2x2 output.
    #[rustfmt::skip]
    let x = [
        0.0, 1.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 0.0, 0.0,
    ];
    let y = values(&layer.forward(&buffer(1, &[1, 3, 3], &x), true).unwrap());
    assert_eq!(y, vec![1.0, 0.0, 0.0, 0.0]);
    let dx = values(
        &layer
            .backward(&buffer(1, &[1, 2, 2], &[1.0, 2.0, 3.0, 4.0]))
            .unwrap(),
    );
    // Gradient to the first 1 of the window; all-zero windows drop it.
    #[rustfmt::skip]
    let expected = [
        0.0, 1.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    ];
    assert_eq!(dx, expected.to_vec());
}

#[test]
fn max_pooling_follows_binarybrain4_fp32_semantics() {
    let mut layer = MaxPooling::new(2, 2).unwrap();
    // 1 channel, 2x6 -> 1x3 output.
    #[rustfmt::skip]
    let x = [
        1.0, 2.0, 0.0, 0.0, -1.0,  0.0,
        5.0, 6.0, 0.0, 0.0, -2.0, -3.0,
    ];
    let y = values(&layer.forward(&buffer(1, &[1, 2, 6], &x), true).unwrap());
    assert_eq!(y, vec![6.0, 0.0, 0.0]);
    let dx = values(
        &layer
            .backward(&buffer(1, &[1, 1, 3], &[10.0, 20.0, 30.0]))
            .unwrap(),
    );
    // Gradient to the first maximum; an all-zero window drops it.
    #[rustfmt::skip]
    let expected = [
        0.0,  0.0, 0.0, 0.0, 0.0, 30.0,
        0.0, 10.0, 0.0, 0.0, 0.0,  0.0,
    ];
    assert_eq!(dx, expected.to_vec());
}

#[test]
fn convolution_im2col_and_col2im_match_binarybrain4_layout() {
    // Identity sub layer: AverageLut with N = 1 and serial connection copies
    // every im2col node to an output channel.
    let identity = AverageLut::new(vec![2 * 2 * 2])
        .unwrap()
        .with_n(1)
        .unwrap()
        .with_binarize(false);
    let mut conv = Convolution2d::new(Box::new(identity), 2, 2).unwrap();
    assert_eq!(conv.set_input_shape(&[2, 3, 4]).unwrap(), vec![8, 2, 3]);
    let frames = 2;
    let x: Vec<f32> = (0..frames * 24).map(|i| i as f32).collect();
    let y = values(&conv.forward(&buffer(frames, &[2, 3, 4], &x), true).unwrap());
    for f in 0..frames {
        for c in 0..2 {
            for fy in 0..2 {
                for fx in 0..2 {
                    for oy in 0..2 {
                        for ox in 0..3 {
                            let out_c = (c * 2 + fy) * 2 + fx;
                            let out = y[f * 48 + (out_c * 2 + oy) * 3 + ox];
                            let input = x[f * 24 + (c * 3 + oy + fy) * 4 + ox + fx];
                            assert_eq!(out, input);
                        }
                    }
                }
            }
        }
    }
    // Backward of the identity sums the gradient of every window position.
    let dx = values(
        &conv
            .backward(&buffer(frames, &[8, 2, 3], &[1.0; 96]))
            .unwrap(),
    );
    #[rustfmt::skip]
    let counts = [
        1.0, 2.0, 2.0, 1.0,
        2.0, 4.0, 4.0, 2.0,
        1.0, 2.0, 2.0, 1.0,
    ];
    for f in 0..frames {
        for c in 0..2 {
            assert_eq!(&dx[f * 24 + c * 12..f * 24 + c * 12 + 12], &counts);
        }
    }
}

/// Straightforward per-frame implementation of BinaryBrain4's
/// `DifferentiableLutN` (binary mode, generic CPU code path).
struct Reference {
    y: Vec<f32>,
    dx: Vec<f32>,
    dw: Vec<f32>,
}

fn reference_lut(
    layer: &DifferentiableLut,
    batch_norm: bool,
    x: &[f32],
    dy: &[f32],
    frames: usize,
    inputs: usize,
) -> Reference {
    let n = layer.n();
    let size = 1 << n;
    let nodes = layer.output_node_size();
    let (gamma, beta) = (0.3f32, 0.5f32);
    let mut y = vec![0.0f32; frames * nodes];
    let mut dx = vec![0.0f32; frames * inputs];
    let mut dw = vec![0.0f32; nodes * size];
    for node in 0..nodes {
        let w = &layer.w().unwrap()[node * size..(node + 1) * size];
        let xs: Vec<Vec<f32>> = (0..frames)
            .map(|f| {
                (0..n)
                    .map(|i| {
                        let v = x[f * inputs + layer.connection_index(node, i)];
                        if v > 0.5 { 0.75 } else { 0.25 }
                    })
                    .collect()
            })
            .collect();
        let lut: Vec<f32> = xs.iter().map(|xv| super_stochastic(xv, w)).collect();
        let (mut mean, mut rstd) = (0.0f32, 1.0f32);
        if batch_norm {
            let s1: f64 = lut.iter().map(|&v| v as f64).sum();
            let s2: f64 = lut.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let reciprocal = 1.0 / frames as f32;
            mean = s1 as f32 * reciprocal;
            let var = (s2 as f32 * reciprocal - mean * mean).max(1.0e-5);
            rstd = 1.0 / var.sqrt();
        }
        let mut dyl = vec![0.0f32; frames];
        let (mut dstd, mut dmeanx) = (0.0f64, 0.0f64);
        for f in 0..frames {
            let v = if batch_norm {
                (lut[f] - mean) * rstd * gamma + beta
            } else {
                lut[f]
            };
            y[f * nodes + node] = if v > 0.5 { 1.0 } else { 0.0 };
            let g = dy[f * nodes + node];
            if batch_norm {
                let g = if v <= 0.0 || v >= 1.0 { 0.0 } else { g };
                dyl[f] = g;
                dstd -= (gamma * g * (lut[f] - mean) * rstd * rstd) as f64;
                dmeanx -= (gamma * g * rstd) as f64;
            } else {
                dyl[f] = g;
            }
        }
        if batch_norm {
            let reciprocal = 1.0 / frames as f32;
            let dvar = dstd as f32 * rstd;
            let dmean = (dmeanx as f32 - mean * dvar) * reciprocal;
            for f in 0..frames {
                dyl[f] = dyl[f] * gamma * rstd + dmean + lut[f] * dvar * reciprocal;
            }
        }
        for f in 0..frames {
            for k in 0..size {
                let mut p = dyl[f];
                for j in 0..n {
                    p *= if (k >> j) & 1 == 1 {
                        xs[f][j]
                    } else {
                        1.0 - xs[f][j]
                    };
                }
                dw[node * size + k] += p;
            }
            for i in 0..n {
                let mut d = 0.0f32;
                for k in 0..size {
                    let mut v = if (k >> i) & 1 == 1 { w[k] } else { -w[k] };
                    for j in 0..n {
                        if j != i {
                            v *= if (k >> j) & 1 == 1 {
                                xs[f][j]
                            } else {
                                1.0 - xs[f][j]
                            };
                        }
                    }
                    d += v;
                }
                dx[f * inputs + layer.connection_index(node, i)] += d * dyl[f];
            }
        }
    }
    Reference { y, dx, dw }
}

fn super_stochastic(x: &[f32], w: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (k, &weight) in w.iter().enumerate() {
        let mut v = weight;
        for (j, &xj) in x.iter().enumerate() {
            v *= if (k >> j) & 1 == 1 { xj } else { 1.0 - xj };
        }
        acc += v;
    }
    acc
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let scale = expected.iter().fold(1.0e-6f32, |m, v| m.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * scale,
            "{name}[{i}]: {a} vs {e} (scale {scale})"
        );
    }
}

#[test]
fn differentiable_lut_binary_path_matches_per_frame_reference() {
    for batch_norm in [true, false] {
        let (frames, inputs, nodes) = (2500, 40, 12);
        let mut layer = DifferentiableLut::new(vec![nodes])
            .unwrap()
            .with_batch_norm(batch_norm);
        layer.set_input_shape(&[inputs]).unwrap();
        let mut rng = Lcg(5);
        // Spread the tables so that the BN output crosses the thresholds.
        let w: Vec<f32> = (0..nodes * 64).map(|_| rng.next()).collect();
        layer.set_w(&w).unwrap();
        let x: Vec<f32> = (0..frames * inputs)
            .map(|_| if rng.next() > 0.5 { 1.0 } else { 0.0 })
            .collect();
        let dy: Vec<f32> = (0..frames * nodes).map(|_| rng.next() - 0.5).collect();
        let expected = reference_lut(&layer, batch_norm, &x, &dy, frames, inputs);

        let y = layer.forward(&buffer(frames, &[inputs], &x), true).unwrap();
        assert_eq!(values(&y), expected.y, "forward (batch_norm={batch_norm})");
        let dx = layer.backward(&buffer(frames, &[nodes], &dy)).unwrap();
        assert_close("dx", &values(&dx), &expected.dx, 1.0e-4);
        assert_close("dW", &layer.dw().unwrap(), &expected.dw, 1.0e-4);
    }
}

#[test]
fn differentiable_lut_inference_uses_running_statistics() {
    let mut layer = DifferentiableLut::new(vec![1])
        .unwrap()
        .with_n(2)
        .unwrap()
        .with_connection(Connection::Serial)
        .with_momentum(0.5);
    layer.set_input_shape(&[2]).unwrap();
    layer.set_w(&[0.0, 0.2, 0.6, 1.0]).unwrap();
    let x = buffer(4, &[2], &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    layer.forward(&x, true).unwrap();
    let (mean, var) = (
        layer.running_mean().unwrap()[0],
        layer.running_var().unwrap()[0],
    );
    // running = 0.5 * initial + 0.5 * batch statistic (initial mean 0, var 1).
    let lut = |x0: f32, x1: f32| {
        let w = [0.0, 0.2, 0.6, 1.0];
        w[0] * (1.0 - x0) * (1.0 - x1)
            + w[1] * x0 * (1.0 - x1)
            + w[2] * (1.0 - x0) * x1
            + w[3] * x0 * x1
    };
    let outputs = [
        lut(0.25, 0.25),
        lut(0.75, 0.25),
        lut(0.25, 0.75),
        lut(0.75, 0.75),
    ];
    let batch_mean = outputs.iter().sum::<f32>() / 4.0;
    let batch_var = outputs.iter().map(|v| v * v).sum::<f32>() / 4.0 - batch_mean * batch_mean;
    assert!((mean - 0.5 * batch_mean).abs() < 1.0e-6);
    assert!((var - (0.5 + 0.5 * batch_var)).abs() < 1.0e-6);
    let y = values(&layer.forward(&x, false).unwrap());
    let expected: Vec<f32> = outputs
        .iter()
        .map(|v| {
            let t = (v - mean) / var.sqrt() * 0.3 + 0.5;
            if t > 0.5 { 1.0 } else { 0.0 }
        })
        .collect();
    assert_eq!(y, expected);
}

#[test]
fn differentiable_lut_real_mode_gradient_matches_finite_difference() {
    let (frames, inputs, nodes) = (3, 6, 2);
    let mut layer = DifferentiableLut::new(vec![nodes])
        .unwrap()
        .with_batch_norm(false)
        .with_binarize(false);
    layer.set_input_shape(&[inputs]).unwrap();
    let x: Vec<f32> = (0..frames * inputs)
        .map(|i| 0.1 + 0.04 * i as f32)
        .collect();
    let dy = vec![1.0f32; frames * nodes];
    layer.forward(&buffer(frames, &[inputs], &x), true).unwrap();
    let dx = values(&layer.backward(&buffer(frames, &[nodes], &dy)).unwrap());
    let sum = |layer: &mut DifferentiableLut, x: &[f32]| -> f64 {
        values(&layer.forward(&buffer(frames, &[inputs], x), false).unwrap())
            .iter()
            .map(|&v| v as f64)
            .sum()
    };
    for i in 0..x.len() {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += 1.0e-2;
        minus[i] -= 1.0e-2;
        let numeric = (sum(&mut layer, &plus) - sum(&mut layer, &minus)) / 2.0e-2;
        assert!(
            (numeric - dx[i] as f64).abs() < 1.0e-3,
            "dx[{i}] {} vs {numeric}",
            dx[i]
        );
    }
}

#[test]
fn adam_matches_binarybrain4_update_and_clears_gradients() {
    let mut layer = DifferentiableLut::new(vec![1])
        .unwrap()
        .with_n(2)
        .unwrap()
        .with_batch_norm(false)
        .with_binarize(false);
    layer.set_input_shape(&[2]).unwrap();
    layer.set_w(&[0.5; 4]).unwrap();
    let x = buffer(1, &[2], &[1.0, 0.0]);
    layer.forward(&x, true).unwrap();
    layer.backward(&buffer(1, &[1], &[1.0])).unwrap();
    let grads = layer.dw().unwrap();
    let mut adam = OptimizerAdam::default();
    adam.update(&mut layer).unwrap();
    // First step: lr_t = lr * sqrt(1 - b2) / (1 - b1), m = 0.1 g, v = 0.001 g^2.
    let lr_t = 0.001f32 * (1.0f32 - 0.999).sqrt() / (1.0 - 0.9);
    for (w, g) in layer.w().unwrap().iter().zip(&grads) {
        let m = 0.1 * g;
        let v = 0.001 * g * g;
        let expected = 0.5 - lr_t * m / (v.sqrt() + 1.0e-7);
        assert!((w - expected).abs() < 1.0e-7);
    }
    assert!(layer.dw().unwrap().iter().all(|&g| g == 0.0));
}

fn small_real_lut() -> DifferentiableLut {
    let mut layer = DifferentiableLut::new(vec![1])
        .unwrap()
        .with_n(2)
        .unwrap()
        .with_batch_norm(false)
        .with_binarize(false);
    layer.set_input_shape(&[2]).unwrap();
    layer.set_w(&[0.5; 4]).unwrap();
    layer
}

fn lut_gradient(layer: &mut DifferentiableLut, dy: f32) -> Vec<f32> {
    layer.forward(&buffer(1, &[2], &[1.0, 0.0]), true).unwrap();
    layer.backward(&buffer(1, &[1], &[dy])).unwrap();
    layer.dw().unwrap()
}

#[test]
fn sgd_and_adagrad_match_binarybrain4_update() {
    // SGD: p -= lr * g (two steps, gradients cleared by update).
    let mut layer = small_real_lut();
    let mut sgd = OptimizerSgd::new(0.1);
    let mut expected = vec![0.5f32; 4];
    for dy in [1.0f32, -0.5] {
        let grads = lut_gradient(&mut layer, dy);
        sgd.update(&mut layer).unwrap();
        for (e, g) in expected.iter_mut().zip(&grads) {
            *e -= 0.1 * g;
        }
        assert_close("sgd", &layer.w().unwrap(), &expected, 1.0e-7);
        assert!(layer.dw().unwrap().iter().all(|&g| g == 0.0));
    }

    // AdaGrad: h += g^2; p -= lr * g / (sqrt(h) + 1e-7).
    let mut layer = small_real_lut();
    let mut adagrad = OptimizerAdaGrad::new(0.01);
    let mut expected = vec![0.5f32; 4];
    let mut h = vec![0.0f32; 4];
    for dy in [1.0f32, -0.5, 2.0] {
        let grads = lut_gradient(&mut layer, dy);
        adagrad.update(&mut layer).unwrap();
        for i in 0..4 {
            h[i] += grads[i] * grads[i];
            expected[i] -= 0.01 * grads[i] / (h[i].sqrt() + 1.0e-7);
        }
        assert_close("adagrad", &layer.w().unwrap(), &expected, 1.0e-7);
    }

    // step() keeps the gradients; zero_grad() clears them.
    let mut layer = small_real_lut();
    let grads = lut_gradient(&mut layer, 1.0);
    let mut sgd = OptimizerSgd::new(0.1);
    sgd.step(&mut layer).unwrap();
    assert_eq!(layer.dw().unwrap(), grads);
    zero_grad(&mut layer).unwrap();
    assert!(layer.dw().unwrap().iter().all(|&g| g == 0.0));
}

#[test]
fn fp32_convolution_with_dense_affine_matches_reference() {
    // BinaryBrain4's FP32 CNN: Convolution2d(DenseAffine).
    let mut dense = crate::models::DenseAffine::new(4, 1).unwrap();
    dense
        .set_parameters(vec![0.1, 0.2, 0.3, 0.4], vec![0.321])
        .unwrap();
    let dense = Shared::new(dense);
    let mut conv = Convolution2d::new(Box::new(dense.clone()), 2, 2).unwrap();
    let x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let y = conv.forward(&buffer(1, &[1, 3, 3], &x), true).unwrap();
    assert_eq!(y.node_shape(), &[1, 2, 2]);
    let expected = [
        0.321 + 0.1 * 0.1 + 0.2 * 0.2 + 0.3 * 0.4 + 0.4 * 0.5,
        0.321 + 0.1 * 0.2 + 0.2 * 0.3 + 0.3 * 0.5 + 0.4 * 0.6,
        0.321 + 0.1 * 0.4 + 0.2 * 0.5 + 0.3 * 0.7 + 0.4 * 0.8,
        0.321 + 0.1 * 0.5 + 0.2 * 0.6 + 0.3 * 0.8 + 0.4 * 0.9,
    ];
    assert_close("y", &values(&y), &expected, 1.0e-6);
    let dx = conv.backward(&buffer(1, &[1, 2, 2], &[1.0; 4])).unwrap();
    assert_close(
        "dx",
        &values(&dx),
        &[0.1, 0.3, 0.2, 0.4, 1.0, 0.6, 0.3, 0.7, 0.4],
        1.0e-6,
    );
    let (dw, db) = dense.lock().gradients().unwrap();
    assert_close("dW", &dw, &[1.2, 1.6, 2.4, 2.8], 1.0e-5);
    assert_close("db", &db, &[4.0], 1.0e-6);
}

#[test]
fn dense_affine_is_initialized_by_input_shape() {
    let mut dense = crate::models::DenseAffine::with_output_shape(vec![2, 3]).unwrap();
    assert_eq!(dense.set_input_shape(&[4, 5]).unwrap(), vec![2, 3]);
    let k = (1.0f32 / 20.0).sqrt();
    let w = dense.weights().unwrap();
    assert_eq!(w.len(), 6 * 20);
    assert!(w.iter().all(|v| v.abs() <= k) && w.iter().any(|&v| v != 0.0));
    let y = dense
        .forward(&buffer(2, &[4, 5], &[0.5; 40]), true)
        .unwrap();
    assert_eq!(y.node_shape(), &[2, 3]);
    let dx = dense.backward(&buffer(2, &[2, 3], &[1.0; 12])).unwrap();
    assert_eq!(dx.node_shape(), &[4, 5]);
}

/// FP32 CNN in BinaryBrain4 style (Convolution2d over DenseAffine + ReLU).
#[cfg(feature = "cuda")]
fn small_fp32_cnn() -> Sequential {
    use crate::models::{DenseAffine, ReLU, Reshape};
    let conv = |channels: usize, seed: u64| -> Box<dyn Layer> {
        Box::new(
            Convolution2d::new(
                Box::new(Sequential::from_layers(vec![
                    Box::new(
                        DenseAffine::with_output_shape(vec![channels])
                            .unwrap()
                            .with_initializer("he", 0.01, seed),
                    ),
                    Box::new(ReLU::new()),
                ])),
                3,
                3,
            )
            .unwrap(),
        )
    };
    Sequential::from_layers(vec![
        conv(4, 1),
        Box::new(MaxPooling::new(2, 2).unwrap()),
        conv(6, 2),
        Box::new(Reshape::new(vec![6 * 3 * 3]).unwrap()),
        Box::new(DenseAffine::with_output_shape(vec![10]).unwrap()),
    ])
}

/// CPU and GPU training of an FP32 CNN agree step by step (device Adam,
/// device parameters, stacked convolutions). This also guards against
/// stream-ordering races: pooled device buffers must not be reused while
/// queued kernels still read them.
#[cfg(feature = "cuda")]
#[test]
fn cuda_fp32_cnn_training_matches_cpu() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let (frames, shape) = (32usize, [1usize, 12, 12]);
    let mut nets = [small_fp32_cnn(), small_fp32_cnn()];
    let mut optimizers = [OptimizerAdam::default(), OptimizerAdam::default()];
    let mut rng = Lcg(5);
    for step in 0..6 {
        let x: Vec<f64> = (0..frames * 144).map(|_| rng.next() as f64).collect();
        let dy: Vec<f64> = (0..frames * 10)
            .map(|_| (rng.next() - 0.5) as f64)
            .collect();
        let mut results = Vec::new();
        for (device, (net, optimizer)) in nets.iter_mut().zip(optimizers.iter_mut()).enumerate() {
            let host_only = device == 0;
            let input =
                FrameBuffer::from_values(frames, shape.to_vec(), DType::F32, x.clone(), host_only)
                    .unwrap();
            let grad =
                FrameBuffer::from_values(frames, vec![10], DType::F32, dy.clone(), host_only)
                    .unwrap();
            let y = net.forward(&input, true).unwrap();
            let dx = net.backward(&grad).unwrap();
            optimizer.update(net).unwrap();
            let mut params = Vec::new();
            net.visit_parameters(&mut |p| params.extend(p.to_host().unwrap().0));
            results.push((values(&y), values(&dx), params));
        }
        let (cpu, gpu) = (&results[0], &results[1]);
        assert_close(&format!("step {step}: y"), &gpu.0, &cpu.0, 1.0e-4);
        assert_close(&format!("step {step}: dx"), &gpu.1, &cpu.1, 1.0e-4);
        assert_close(&format!("step {step}: params"), &gpu.2, &cpu.2, 1.0e-4);
    }
}

/// SGD / AdaGrad / Adam with `step` + `zero_grad`: GPU updates match the CPU.
#[cfg(feature = "cuda")]
#[test]
fn cuda_optimizers_match_cpu() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let (frames, shape) = (16usize, [1usize, 12, 12]);
    for kind in 0..3 {
        let mut nets = [small_fp32_cnn(), small_fp32_cnn()];
        let mut sgd = [OptimizerSgd::new(0.01), OptimizerSgd::new(0.01)];
        let mut adagrad = [OptimizerAdaGrad::new(0.01), OptimizerAdaGrad::new(0.01)];
        let mut adam = [OptimizerAdam::default(), OptimizerAdam::default()];
        let mut rng = Lcg(11);
        for step in 0..4 {
            let x: Vec<f64> = (0..frames * 144).map(|_| rng.next() as f64).collect();
            let dy: Vec<f64> = (0..frames * 10)
                .map(|_| (rng.next() - 0.5) as f64)
                .collect();
            let mut results = Vec::new();
            for (device, net) in nets.iter_mut().enumerate() {
                let host_only = device == 0;
                let input = FrameBuffer::from_values(
                    frames,
                    shape.to_vec(),
                    DType::F32,
                    x.clone(),
                    host_only,
                )
                .unwrap();
                let grad =
                    FrameBuffer::from_values(frames, vec![10], DType::F32, dy.clone(), host_only)
                        .unwrap();
                net.forward(&input, true).unwrap();
                net.backward(&grad).unwrap();
                match kind {
                    0 => sgd[device].step(net).unwrap(),
                    1 => adagrad[device].step(net).unwrap(),
                    _ => adam[device].step(net).unwrap(),
                }
                zero_grad(net).unwrap();
                let mut params = Vec::new();
                let mut grads = Vec::new();
                net.visit_parameters(&mut |p| {
                    let (v, g) = p.to_host().unwrap();
                    params.extend(v);
                    grads.extend(g);
                });
                assert!(grads.iter().all(|&g| g == 0.0));
                results.push(params);
            }
            assert_close(
                &format!("optimizer {kind} step {step}"),
                &results[1],
                &results[0],
                1.0e-4,
            );
        }
    }
}

#[cfg(feature = "cuda")]
fn small_lut_cnn() -> Sequential {
    let conv1 = Convolution2d::new(
        Box::new(Sequential::from_layers(vec![
            Box::new(DifferentiableLut::new(vec![48]).unwrap()),
            Box::new(AverageLut::new(vec![8]).unwrap()),
        ])),
        3,
        3,
    )
    .unwrap();
    let conv2 = Convolution2d::new(
        Box::new(Sequential::from_layers(vec![
            Box::new(DifferentiableLut::new(vec![60]).unwrap().with_seed(2)),
            Box::new(
                DifferentiableLut::new(vec![10])
                    .unwrap()
                    .with_connection(Connection::Serial),
            ),
        ])),
        3,
        3,
    )
    .unwrap();
    Sequential::from_layers(vec![
        Box::new(RealToBinary::new(3).unwrap()),
        Box::new(conv1),
        Box::new(MaxPooling::new(2, 2).unwrap().with_binary(true)),
        Box::new(conv2),
        Box::new(BinaryToReal::new(3).unwrap()),
    ])
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_lut_network_matches_cpu() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let (frames, shape) = (16usize, [1usize, 12, 12]);
    let mut rng = Lcg(11);
    let x: Vec<f64> = (0..frames * 144).map(|_| rng.next() as f64).collect();
    let dy: Vec<f64> = (0..frames * 10 * 3 * 3)
        .map(|_| (rng.next() - 0.5) as f64)
        .collect();
    let mut nets = [small_lut_cnn(), small_lut_cnn()];
    let mut optimizers = [OptimizerAdam::default(), OptimizerAdam::default()];
    for step in 0..3 {
        let mut results = Vec::new();
        for (device, (net, optimizer)) in nets.iter_mut().zip(optimizers.iter_mut()).enumerate() {
            let host_only = device == 0;
            let input =
                FrameBuffer::from_values(frames, shape.to_vec(), DType::F32, x.clone(), host_only)
                    .unwrap();
            let grad =
                FrameBuffer::from_values(frames, vec![10, 3, 3], DType::F32, dy.clone(), host_only)
                    .unwrap();
            let y = net.forward(&input, true).unwrap();
            assert_eq!(y.is_device_available(), !host_only);
            let dx = net.backward(&grad).unwrap();
            let mut grads = Vec::new();
            net.visit_parameters(&mut |p| grads.extend(p.to_host().unwrap().1));
            optimizer.update(net).unwrap();
            let mut params = Vec::new();
            net.visit_parameters(&mut |p| params.extend(p.to_host().unwrap().0));
            results.push((values(&y), values(&dx), grads, params));
        }
        let (cpu, gpu) = (&results[0], &results[1]);
        assert_eq!(cpu.0, gpu.0, "step {step}: forward");
        assert_close("dx", &gpu.1, &cpu.1, 1.0e-4);
        assert_close("dW", &gpu.2, &cpu.2, 1.0e-4);
        assert_close("W", &gpu.3, &cpu.3, 1.0e-3);
    }
}

/// CUDA limits gridDim.y to 65535: node counts above it (an 84x84
/// convolution output, a wide LUT layer) are split into gridDim.y * z.
#[cfg(feature = "cuda")]
#[test]
fn cuda_kernels_handle_more_than_65535_nodes() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let (frames, shape) = (2usize, [1usize, 100, 100]);
    let mut rng = Lcg(5);
    let x: Vec<f64> = (0..frames * 10000).map(|_| rng.next() as f64).collect();
    // conv: 8 x 98 x 98 = 76832 output nodes; lut: 70000 nodes.
    let make = || {
        let mut net = Sequential::from_layers(vec![
            Box::new(
                Convolution2d::new(
                    Box::new(DifferentiableLut::new(vec![8, 1, 1]).unwrap()),
                    3,
                    3,
                )
                .unwrap(),
            ),
            Box::new(DifferentiableLut::new(vec![70000]).unwrap()),
        ]);
        net.set_input_shape(&shape).unwrap();
        net
    };
    let mut nets = [make(), make()];
    let mut results = Vec::new();
    for (device, net) in nets.iter_mut().enumerate() {
        let host_only = device == 0;
        let input =
            FrameBuffer::from_values(frames, shape.to_vec(), DType::F32, x.clone(), host_only)
                .unwrap();
        let y = net.forward(&input, true).unwrap();
        let dy: Vec<f64> = (0..frames * 70000)
            .map(|i| ((i % 7) as f64 - 3.0) * 0.01)
            .collect();
        let grad =
            FrameBuffer::from_values(frames, vec![70000], DType::F32, dy, host_only).unwrap();
        let dx = net.backward(&grad).unwrap();
        results.push((values(&y), values(&dx)));
    }
    assert_close("y", &results[1].0, &results[0].0, 1.0e-4);
    assert_close("dx", &results[1].1, &results[0].1, 1.0e-3);
}

#[test]
fn binarize_and_hardtanh_follow_binarybrain4() {
    // Binarize: y = x > th ? high : low (Python defaults -1 / +1), hard-tanh
    // backward: the gradient passes only where -1 < x < 1.
    let x = buffer(5, &[1], &[-2.0, -1.0, 0.0, 0.5, 1.0]);
    let dy = buffer(5, &[1], &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut binarize = Binarize::new();
    assert_eq!(
        values(&binarize.forward(&x, true).unwrap()),
        vec![-1.0, -1.0, -1.0, 1.0, 1.0]
    );
    assert_eq!(
        values(&binarize.backward(&dy).unwrap()),
        vec![0.0, 0.0, 3.0, 4.0, 0.0]
    );
    let mut bit = Binarize::new().with_bit_output().with_threshold(0.25);
    assert_eq!(
        values(&bit.forward(&x, false).unwrap()),
        vec![0.0, 0.0, 0.0, 1.0, 1.0]
    );

    let mut hardtanh = HardTanh::new();
    assert_eq!(
        values(&hardtanh.forward(&x, true).unwrap()),
        vec![-1.0, -1.0, 0.0, 0.5, 1.0]
    );
    assert_eq!(
        values(&hardtanh.backward(&dy).unwrap()),
        vec![0.0, 0.0, 3.0, 4.0, 0.0]
    );
}

/// `[frame][node]` values of `frames` x `nodes` from a deterministic LCG.
fn random_values(rng: &mut Lcg, count: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count).map(|_| rng.next() * scale + offset).collect()
}

#[test]
fn batch_normalization_matches_reference_and_finite_difference() {
    let (frames, nodes) = (16usize, 3usize);
    let mut rng = Lcg(11);
    let x = random_values(&mut rng, frames * nodes, 4.0, -1.0);
    let w = random_values(&mut rng, frames * nodes, 2.0, -1.0);
    let gamma = [0.5f32, 1.5, -0.7];
    let beta = [0.1f32, -0.2, 0.3];
    let make = || {
        let mut layer = BatchNormalization::new();
        layer.set_input_shape(&[nodes]).unwrap();
        layer.set_gamma_beta(&gamma, &beta).unwrap();
        layer
    };

    // Forward against an f64 reference.
    let mut layer = make();
    let y = values(&layer.forward(&buffer(frames, &[nodes], &x), true).unwrap());
    for node in 0..nodes {
        let xs: Vec<f64> = (0..frames).map(|f| x[f * nodes + node] as f64).collect();
        let mean = xs.iter().sum::<f64>() / frames as f64;
        let var = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / frames as f64;
        for f in 0..frames {
            let expected =
                (xs[f] - mean) / (var + 1.0e-7).sqrt() * gamma[node] as f64 + beta[node] as f64;
            let actual = y[f * nodes + node] as f64;
            assert!((actual - expected).abs() < 1.0e-4, "y {actual} {expected}");
        }
        // Running statistics: momentum 0.9 from (0, 1), unbiased variance.
        let unbiased = var * frames as f64 / (frames - 1) as f64;
        let running_mean = layer.running_mean().unwrap()[node] as f64;
        let running_var = layer.running_var().unwrap()[node] as f64;
        assert!((running_mean - 0.1 * mean).abs() < 1.0e-5);
        assert!((running_var - (0.9 + 0.1 * unbiased)).abs() < 1.0e-4);
    }

    // Backward: loss = Σ w·y, checked by central differences.
    let dx = values(&layer.backward(&buffer(frames, &[nodes], &w)).unwrap());
    let (dgamma, dbeta) = (layer.dgamma().unwrap(), layer.dbeta().unwrap());
    let loss = |x: &[f32]| -> f64 {
        let mut layer = make();
        let y = values(&layer.forward(&buffer(frames, &[nodes], x), true).unwrap());
        y.iter().zip(&w).map(|(&a, &b)| a as f64 * b as f64).sum()
    };
    let h = 1.0e-2f32;
    for i in [0usize, 5, 17, 30, 47] {
        let (mut plus, mut minus) = (x.clone(), x.clone());
        plus[i] += h;
        minus[i] -= h;
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * h as f64);
        assert!(
            (dx[i] as f64 - numeric).abs() < 2.0e-2,
            "dx[{i}] {} vs {numeric}",
            dx[i]
        );
    }
    for node in 0..nodes {
        let (mut db, mut dg) = (0.0f64, 0.0f64);
        let normalized: Vec<f32> = (0..frames)
            .map(|f| (y[f * nodes + node] - beta[node]) / gamma[node])
            .collect();
        for f in 0..frames {
            db += w[f * nodes + node] as f64;
            dg += (w[f * nodes + node] * normalized[f]) as f64;
        }
        assert!((dbeta[node] as f64 - db).abs() < 1.0e-4);
        assert!((dgamma[node] as f64 - dg).abs() < 1.0e-3);
    }
}

#[test]
fn batch_normalization_inference_uses_running_statistics() {
    let mut layer = BatchNormalization::new().with_initial(2.0, 0.5);
    layer.set_input_shape(&[2]).unwrap();
    layer.set_running_stats(&[1.0, -1.0], &[4.0, 0.25]).unwrap();
    let y = values(
        &layer
            .forward(&buffer(2, &[2], &[3.0, 0.0, 1.0, -1.5]), false)
            .unwrap(),
    );
    let rstd = |var: f32| 1.0 / (var + 1.0e-7).sqrt();
    let expected = [
        ((3.0 - 1.0) * rstd(4.0)) * 2.0 + 0.5,
        ((0.0 + 1.0) * rstd(0.25)) * 2.0 + 0.5,
        ((1.0 - 1.0) * rstd(4.0)) * 2.0 + 0.5,
        ((-1.5 + 1.0) * rstd(0.25)) * 2.0 + 0.5,
    ];
    assert_eq!(y, expected);
    // Fixed gamma / beta are not parameters.
    let mut fixed = BatchNormalization::new().with_fixed(true, false);
    fixed.set_input_shape(&[2]).unwrap();
    let mut count = 0;
    fixed.visit_parameters(&mut |_| count += 1);
    assert_eq!(count, 1);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_batch_normalization_network_matches_cpu() {
    use crate::models::DenseAffine;
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    // BatchNormalization normalizes the (well spread) input. Placed after a
    // DenseAffine its bias gradient would be zero in exact arithmetic (Adam
    // turns the rounding noise into +-learning_rate steps), and after a
    // saturating HardTanh nearly constant nodes make rstd ~ 3000, which
    // amplifies rounding differences; both are properties of the network,
    // not of the implementation.
    let make = || {
        Sequential::from_layers(vec![
            Box::new(BatchNormalization::new().with_momentum(0.5)),
            Box::new(
                DenseAffine::with_output_shape(vec![24])
                    .unwrap()
                    .with_initializer("he", 0.0, 3),
            ),
            Box::new(HardTanh::new()),
            Box::new(
                DenseAffine::with_output_shape(vec![10])
                    .unwrap()
                    .with_initializer("", 0.0, 4),
            ),
        ])
    };
    let (frames, inputs) = (40usize, 12usize);
    let mut nets = [make(), make()];
    let mut optimizers = [OptimizerAdam::default(), OptimizerAdam::default()];
    let mut rng = Lcg(21);
    for step in 0..6 {
        let x: Vec<f64> = (0..frames * inputs)
            .map(|_| rng.next() as f64 * 2.0)
            .collect();
        let dy: Vec<f64> = (0..frames * 10)
            .map(|_| (rng.next() - 0.5) as f64)
            .collect();
        let mut results = Vec::new();
        for (device, (net, optimizer)) in nets.iter_mut().zip(optimizers.iter_mut()).enumerate() {
            let host_only = device == 0;
            let input =
                FrameBuffer::from_values(frames, vec![inputs], DType::F32, x.clone(), host_only)
                    .unwrap();
            let grad =
                FrameBuffer::from_values(frames, vec![10], DType::F32, dy.clone(), host_only)
                    .unwrap();
            let y = net.forward(&input, true).unwrap();
            let dx = net.backward(&grad).unwrap();
            optimizer.update(net).unwrap();
            let inference = net.forward(&input, false).unwrap();
            let mut params = Vec::new();
            net.visit_parameters(&mut |p| params.extend(p.to_host().unwrap().0));
            results.push((values(&y), values(&dx), params, values(&inference)));
        }
        let (cpu, gpu) = (&results[0], &results[1]);
        assert_close(&format!("step {step}: y"), &gpu.0, &cpu.0, 1.0e-4);
        assert_close(&format!("step {step}: dx"), &gpu.1, &cpu.1, 1.0e-4);
        assert_close(&format!("step {step}: params"), &gpu.2, &cpu.2, 1.0e-4);
        assert_close(&format!("step {step}: inference"), &gpu.3, &cpu.3, 1.0e-4);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_binarize_and_hardtanh_match_cpu() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let mut rng = Lcg(8);
    let (frames, nodes) = (300usize, 7usize);
    let x: Vec<f64> = (0..frames * nodes)
        .map(|_| (rng.next() * 4.0 - 2.0) as f64)
        .collect();
    let dy: Vec<f64> = (0..frames * nodes).map(|_| rng.next() as f64).collect();
    let mut outputs = Vec::new();
    for host_only in [true, false] {
        let input = FrameBuffer::from_values(frames, vec![nodes], DType::F32, x.clone(), host_only)
            .unwrap();
        let grad = FrameBuffer::from_values(frames, vec![nodes], DType::F32, dy.clone(), host_only)
            .unwrap();
        let mut binarize = Binarize::new().with_threshold(0.3);
        let mut hardtanh = HardTanh::new().with_range(-0.5, 1.5).unwrap();
        outputs.push([
            values(&binarize.forward(&input, true).unwrap()),
            values(&binarize.backward(&grad).unwrap()),
            values(&hardtanh.forward(&input, true).unwrap()),
            values(&hardtanh.backward(&grad).unwrap()),
        ]);
    }
    assert_eq!(outputs[0], outputs[1]);
}

/// `padding="same"`: every border mode on CPU and CUDA against a direct
/// reference (outside pixels read through the border rule; only direct reads
/// get gradients).
#[test]
fn convolution_same_padding_matches_reference() {
    let (c, h, w, frames) = (2usize, 5usize, 6usize, 7usize);
    let mut rng = Lcg(9);
    let x: Vec<f32> = (0..frames * c * h * w).map(|_| rng.next()).collect();
    let modes = [
        BorderMode::Constant,
        BorderMode::Reflect,
        BorderMode::Reflect101,
        BorderMode::Replicate,
        BorderMode::Wrap,
    ];
    let device = crate::memory::Memory::new(4, false)
        .map(|m| m.is_device_available())
        .unwrap_or(false);
    for ((fh, fw), (sy, sx)) in [
        ((3, 3), (1, 1)),
        ((2, 2), (1, 1)),
        ((3, 3), (2, 2)),
        ((4, 3), (1, 2)),
    ] {
        for mode in modes {
            let (oh, ow) = (h.div_ceil(sy), w.div_ceil(sx));
            let n = c * fh * fw;
            let dy: Vec<f32> = (0..frames * n * oh * ow)
                .map(|_| rng.next() - 0.5)
                .collect();
            // Reference.
            let mut y_ref = vec![0.0f32; frames * n * oh * ow];
            let mut dx_ref = vec![0.0f32; frames * c * h * w];
            let (off_y, off_x) = ((fh as isize - 1) / 2, (fw as isize - 1) / 2);
            for f in 0..frames {
                for ci in 0..c {
                    for fy in 0..fh {
                        for fx in 0..fw {
                            let node = (ci * fh + fy) * fw + fx;
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    let out = f * n * oh * ow + (node * oh + oy) * ow + ox;
                                    let iy = (oy * sy) as isize - off_y + fy as isize;
                                    let ix = (ox * sx) as isize - off_x + fx as isize;
                                    let inside =
                                        iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize;
                                    let src = if inside {
                                        Some((ix, iy))
                                    } else {
                                        mode.map_for_test(ix, iy, w as isize, h as isize)
                                    };
                                    y_ref[out] = match src {
                                        Some((sx_, sy_)) => {
                                            x[f * c * h * w
                                                + (ci * h + sy_ as usize) * w
                                                + sx_ as usize]
                                        }
                                        None => 0.25,
                                    };
                                    if inside {
                                        dx_ref[f * c * h * w
                                            + (ci * h + iy as usize) * w
                                            + ix as usize] += dy[out];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for host_only in [true, false] {
                if !host_only && !device {
                    continue;
                }
                let mut conv =
                    Convolution2d::with_stride(Box::new(Sequential::new()), fh, fw, sy, sx)
                        .unwrap()
                        .with_padding("same", mode, 0.25)
                        .unwrap();
                let input = FrameBuffer::from_values(
                    frames,
                    vec![c, h, w],
                    DType::F32,
                    x.iter().map(|&v| v as f64).collect(),
                    host_only,
                )
                .unwrap();
                let y = conv.forward(&input, true).unwrap();
                assert_eq!(y.node_shape(), &[n, oh, ow]);
                assert_eq!(
                    values(&y),
                    y_ref,
                    "{mode:?} {fh}x{fw} stride {sy},{sx} host_only={host_only}"
                );
                let grad = FrameBuffer::from_values(
                    frames,
                    vec![n, oh, ow],
                    DType::F32,
                    dy.iter().map(|&v| v as f64).collect(),
                    host_only,
                )
                .unwrap();
                let dx = values(&conv.backward(&grad).unwrap());
                assert_close("dx", &dx, &dx_ref, 1e-5);
            }
        }
    }
}

#[test]
fn switcher_runs_the_current_model_and_takes_commands() {
    use crate::layers::{Switcher, send_command};
    let mut switcher = Switcher::new();
    switcher.insert(
        "a",
        Box::new(DifferentiableLut::new(vec![4]).unwrap().with_seed(1)),
    );
    switcher.insert("b", Box::new(Binarize::new().with_threshold(2.0)));
    assert!(switcher.set_input_shape(&[12]).is_err()); // [4] vs [12]
    switcher.insert(
        "b",
        Box::new(
            DifferentiableLut::new(vec![4])
                .unwrap()
                .with_batch_norm(false),
        ),
    );
    assert_eq!(switcher.set_input_shape(&[12]).unwrap(), vec![4]);
    let input = FrameBuffer::from_values(
        2,
        vec![12],
        DType::F32,
        (0..24).map(|i| (i % 3 == 0) as u8 as f64).collect(),
        true,
    )
    .unwrap();
    assert!(switcher.forward(&input, false).is_err());
    let mut outputs = Vec::new();
    for name in ["a", "b"] {
        send_command(&mut switcher, &format!("switch_model {name}"), "all");
        assert_eq!(switcher.current_model_name(), Some(name));
        outputs.push(switcher.forward(&input, false).unwrap().to_vec().unwrap());
    }
    // parameter_lock reaches the current model only.
    send_command(&mut switcher, "parameter_lock true", "all");
    let mut count = 0;
    switcher.visit_parameters(&mut |_| count += 1);
    assert_eq!(count, 0);
    switcher.switch_model("a");
    switcher.visit_parameters(&mut |_| count += 1);
    assert_eq!(count, 1);
}

#[test]
fn stochastic_max_pooling_and_reduce_match_reference() {
    use crate::layers::{Reduce, StochasticMaxPooling};
    let (c, h, w, frames) = (2usize, 5usize, 3usize, 7usize);
    let values: Vec<f64> = (0..frames * c * h * w)
        .map(|i| ((i * 37 + 11) % 101) as f64 / 100.0)
        .collect();
    for host_only in [true, false] {
        let input =
            FrameBuffer::from_values(frames, vec![c, h, w], DType::F32, values.clone(), host_only)
                .unwrap();
        let mut pool = StochasticMaxPooling::new(2, 2).unwrap();
        let y = pool.forward(&input, true).unwrap();
        assert_eq!(y.node_shape(), &[c, 3, 2]);
        let y = y.to_vec().unwrap();
        let dy = FrameBuffer::from_values(
            frames,
            vec![c, 3, 2],
            DType::F32,
            vec![1.0; frames * c * 6],
            host_only,
        )
        .unwrap();
        let dx = pool.backward(&dy).unwrap().to_vec().unwrap();
        let x = |f: usize, ch: usize, iy: usize, ix: usize| {
            values[f * c * h * w + (ch * h + iy) * w + ix]
        };
        for f in 0..frames {
            for ch in 0..c {
                for oy in 0..3 {
                    for ox in 0..2 {
                        let window: Vec<(usize, usize)> = (0..2)
                            .flat_map(|fy| (0..2).map(move |fx| (oy * 2 + fy, ox * 2 + fx)))
                            .filter(|&(iy, ix)| iy < h && ix < w)
                            .collect();
                        let p: f64 = window
                            .iter()
                            .map(|&(iy, ix)| 1.0 - x(f, ch, iy, ix))
                            .product();
                        let got = y[f * c * 6 + (ch * 3 + oy) * 2 + ox];
                        assert!((got - (1.0 - p)).abs() < 1e-6, "y {got} vs {}", 1.0 - p);
                        for &(iy, ix) in &window {
                            let expected = p / (1.0 - x(f, ch, iy, ix)).max(1e-12);
                            let got = dx[f * c * h * w + (ch * h + iy) * w + ix];
                            if x(f, ch, iy, ix) < 0.99 {
                                assert!((got - expected).abs() < 1e-5, "dx {got} vs {expected}");
                            }
                        }
                    }
                }
            }
        }

        let mut reduce = Reduce::new(vec![5], 0);
        let input = FrameBuffer::from_values(
            frames,
            vec![15],
            DType::F32,
            values[..frames * 15].to_vec(),
            host_only,
        )
        .unwrap();
        let y = reduce.forward(&input, true).unwrap().to_vec().unwrap();
        for f in 0..frames {
            for o in 0..5 {
                let expected = (0..3).map(|i| values[f * 15 + o + 5 * i]).sum::<f64>() / 3.0;
                assert!((y[f * 5 + o] - expected).abs() < 1e-6);
            }
        }
        let dy = FrameBuffer::from_values(
            frames,
            vec![5],
            DType::F32,
            vec![3.0; frames * 5],
            host_only,
        )
        .unwrap();
        assert!(
            reduce
                .backward(&dy)
                .unwrap()
                .to_vec()
                .unwrap()
                .iter()
                .all(|&v| v == 1.0)
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn real_mode_differentiable_lut_gpu_matches_cpu() {
    for (batch_norm, lut_binarize) in [(false, false), (false, true), (true, false), (true, true)] {
        let make = || {
            let mut layer = DifferentiableLut::new(vec![24])
                .unwrap()
                .with_binarize(false)
                .with_batch_norm(batch_norm)
                .with_lut_binarize(lut_binarize);
            layer.set_input_shape(&[40]).unwrap();
            layer
        };
        let frames = 70;
        let x: Vec<f64> = (0..frames * 40)
            .map(|i| ((i * 29 + 3) % 97) as f64 / 96.0)
            .collect();
        let dy: Vec<f64> = (0..frames * 24)
            .map(|i| ((i * 13 + 5) % 31) as f64 / 15.0 - 1.0)
            .collect();
        let mut results = Vec::new();
        for host_only in [true, false] {
            let mut layer = make();
            let input =
                FrameBuffer::from_values(frames, vec![40], DType::F32, x.clone(), host_only)
                    .unwrap();
            if !host_only && !input.is_device_available() {
                return;
            }
            let y = layer.forward(&input, true).unwrap().to_vec().unwrap();
            let grad =
                FrameBuffer::from_values(frames, vec![24], DType::F32, dy.clone(), host_only)
                    .unwrap();
            let dx = layer.backward(&grad).unwrap().to_vec().unwrap();
            let mut dw = Vec::new();
            layer.visit_parameters(&mut |p| dw = p.to_host().unwrap().1);
            results.push((y, dx, dw));
        }
        let close = |a: &[f64], b: &[f64], tol: f64, what: &str| {
            let diff = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(
                diff <= tol,
                "bn={batch_norm} lut_binarize={lut_binarize} {what}: {diff}"
            );
        };
        close(&results[0].0, &results[1].0, 1e-6, "y");
        close(&results[0].1, &results[1].1, 1e-4, "dx");
        let dw: Vec<f64> = results[0].2.iter().map(|&v| v as f64).collect();
        let dw_gpu: Vec<f64> = results[1].2.iter().map(|&v| v as f64).collect();
        close(&dw, &dw_gpu, 1e-3, "dW");
    }
}

#[test]
fn quantize_signed_rounds_half_up_and_clamps() {
    use crate::layers::quantize_signed;
    let s = 1.0 / 256.0;
    assert_eq!(quantize_signed(2.4 * s, 8, s), 2.0 * s);
    assert_eq!(quantize_signed(2.5 * s, 8, s), 3.0 * s);
    // Negative values round half up as in BinaryBrain4's host version
    // (not toward zero as its CUDA version does).
    assert_eq!(quantize_signed(-2.3 * s, 8, s), -2.0 * s);
    assert_eq!(quantize_signed(-2.7 * s, 8, s), -3.0 * s);
    assert_eq!(quantize_signed(1.0, 8, s), 127.0 * s);
    assert_eq!(quantize_signed(-1.0, 8, s), -128.0 * s);
}

#[test]
fn depthwise_dense_affine_quantize_matches_reference() {
    use crate::layers::{
        DepthwiseDenseAffineQuantize, DepthwiseDenseAffineQuantizeConfig, quantize_signed,
    };
    let (depth, ip, op, frames) = (3usize, 5usize, 2usize, 37usize);
    let config = DepthwiseDenseAffineQuantizeConfig {
        output_shape: vec![depth * op],
        depth_size: depth,
        input_bits: 6,
        input_scale: 1.0 / 32.0,
        ..Default::default()
    };
    let mut rng = Lcg(5);
    let x: Vec<f32> = (0..frames * depth * ip)
        .map(|_| rng.next() * 2.0 - 1.0)
        .collect();
    let dy: Vec<f32> = (0..frames * depth * op).map(|_| rng.next() - 0.5).collect();
    let mut results = Vec::new();
    for host_only in [true, false] {
        let mut layer = DepthwiseDenseAffineQuantize::new(config.clone()).unwrap();
        layer.set_input_shape(&[depth * ip]).unwrap();
        let w: Vec<f32> = (0..depth * op * ip)
            .map(|_| rng.next() * 0.2 - 0.1)
            .collect();
        let b: Vec<f32> = (0..depth * op).map(|_| rng.next() * 0.2 - 0.1).collect();
        layer.set_parameters(&w, &b).unwrap();
        let input = FrameBuffer::from_values(
            frames,
            vec![depth * ip],
            DType::F32,
            x.iter().map(|&v| v as f64).collect(),
            host_only,
        )
        .unwrap();
        let y = values(&layer.forward(&input, true).unwrap());
        let grad = FrameBuffer::from_values(
            frames,
            vec![depth * op],
            DType::F32,
            dy.iter().map(|&v| v as f64).collect(),
            host_only,
        )
        .unwrap();
        let dx = values(&layer.backward(&grad).unwrap());
        let (dw, db) = layer.gradients().unwrap();

        let qw = |k: usize| quantize_signed(w[k], 8, 1.0 / 256.0);
        let qx = |f: usize, n: usize| quantize_signed(x[f * depth * ip + n], 6, 1.0 / 32.0);
        for f in 0..frames {
            for d in 0..depth {
                for o in 0..op {
                    let out = d * op + o;
                    let mut expected = quantize_signed(b[out], 8, 1.0 / 256.0);
                    for i in 0..ip {
                        expected += qx(f, d * ip + i) * qw(out * ip + i);
                    }
                    let got = y[f * depth * op + out];
                    assert!((got - expected).abs() < 1e-6, "y {got} vs {expected}");
                }
                for i in 0..ip {
                    let expected: f32 = (0..op)
                        .map(|o| dy[f * depth * op + d * op + o] * qw((d * op + o) * ip + i))
                        .sum();
                    let got = dx[f * depth * ip + d * ip + i];
                    assert!((got - expected).abs() < 1e-6, "dx {got} vs {expected}");
                }
            }
        }
        for out in 0..depth * op {
            let d = out / op;
            let expected: f32 = (0..frames).map(|f| dy[f * depth * op + out]).sum();
            assert!(
                (db[out] - expected).abs() < 1e-5,
                "db {} vs {expected}",
                db[out]
            );
            for i in 0..ip {
                let expected: f32 = (0..frames)
                    .map(|f| dy[f * depth * op + out] * qx(f, d * ip + i))
                    .sum();
                let got = dw[out * ip + i];
                assert!((got - expected).abs() < 1e-5, "dW {got} vs {expected}");
            }
        }
        results.push(layer.quantized_weights().unwrap());

        // Round trip through the BinaryBrain4 object format.
        let data = dump_layer(&layer).unwrap();
        let mut other = DepthwiseDenseAffineQuantize::new(DepthwiseDenseAffineQuantizeConfig {
            output_shape: vec![1],
            ..Default::default()
        })
        .unwrap();
        assert!(DepthwiseDenseAffineQuantize::new(Default::default()).is_err());
        load_layer(&mut other, &data).unwrap();
        assert_eq!(dump_layer(&other).unwrap(), data);
        assert_eq!(other.dims(), (depth, op, ip));
    }
    assert_eq!(results[0].len(), depth * op * ip);
}

#[test]
fn hls_lut_layer_text_matches_binarybrain4_format() {
    let lut = LutTable {
        input_shape: vec![4],
        output_shape: vec![1],
        n: 2,
        connections: vec![3, 1],
        table: vec![false, true, true, false],
    };
    let text = hls::make_hls_lut_table("L", &lut);
    let expected = "\ninline ap_uint<1> L_lut_0(\n        ap_uint<1> in_data0,\n        \
ap_uint<1> in_data1)\n{\n    #pragma HLS inline\n\n    ap_uint<2> index;\n    index[0] = \
in_data0;\n    index[1] = in_data1;\n    \n    const ap_uint<1> table[4] = {0,1,1,0,};\n    \
#pragma HLS bind_storage variable=table type=ROM_1P impl=LUTRAM\n    return table[index];\n}\n\n\
\ninline ap_uint<1> L(ap_uint<4> in_data)\n{\n    ap_uint<1>  out_data;\n    out_data[0] = \
L_lut_0(in_data[3],in_data[1]);\n    return out_data;\n}\n\n";
    assert_eq!(text, expected);
}

#[test]
fn real_to_binary_depth_modulation_matches_binarybrain4() {
    // Input [2 channels, 3 points]; depth modulation 4, frame modulation 3.
    let (depth, points, dm, m, frames) = (2usize, 3usize, 4usize, 3usize, 5usize);
    let mut rng = Lcg(11);
    let x: Vec<f32> = (0..frames * depth * points).map(|_| rng.next()).collect();
    let dy: Vec<f32> = (0..frames * m * depth * dm * points)
        .map(|_| rng.next() - 0.5)
        .collect();
    for host_only in [true, false] {
        for bit in [false, true] {
            let mut layer = RealToBinary::new(m)
                .unwrap()
                .with_depth_modulation_size(dm)
                .unwrap()
                .with_bit_dtype(bit);
            assert_eq!(
                layer.set_input_shape(&[depth, points]).unwrap(),
                vec![depth * dm, points]
            );
            let input = FrameBuffer::from_values(
                frames,
                vec![depth, points],
                DType::F32,
                x.iter().map(|&v| v as f64).collect(),
                host_only,
            )
            .unwrap();
            let y = values(&layer.forward(&input, true).unwrap().to_f32().unwrap());
            let out_nodes = depth * dm * points;
            for f in 0..frames {
                for c in 0..depth {
                    for p in 0..points {
                        let v = x[f * depth * points + c * points + p];
                        for d in 0..dm {
                            // BinaryBrain4 order: depth, then frame modulation.
                            let t = (v - d as f32 * (1.0 / dm as f32)) * dm as f32;
                            for i in 0..m {
                                let u =
                                    ((t - i as f32 * (1.0 / m as f32)) * m as f32).clamp(0.0, 1.0);
                                let expected = if u > 0.5 { 1.0 } else { 0.0 };
                                let node = (c * dm + d) * points + p;
                                assert_eq!(y[(f * m + i) * out_nodes + node], expected);
                            }
                        }
                    }
                }
            }
            let grad = FrameBuffer::from_values(
                frames * m,
                vec![depth * dm, points],
                DType::F32,
                dy.iter().map(|&v| v as f64).collect(),
                host_only,
            )
            .unwrap();
            let dx = values(&layer.backward(&grad).unwrap());
            for f in 0..frames {
                for c in 0..depth {
                    for p in 0..points {
                        let expected: f32 = (0..dm)
                            .flat_map(|d| (0..m).map(move |i| (d, i)))
                            .map(|(d, i)| dy[(f * m + i) * out_nodes + (c * dm + d) * points + p])
                            .sum();
                        let got = dx[f * depth * points + c * points + p];
                        assert!((got - expected).abs() < 1e-5, "dx {got} vs {expected}");
                    }
                }
            }
            // The object keeps the depth modulation.
            let mut restored = RealToBinary::new(1).unwrap();
            let bytes = crate::layers::dump_layer(&layer).unwrap();
            crate::layers::load_layer(&mut restored, &bytes).unwrap();
            assert_eq!(restored.depth_modulation_size(), dm);
            assert_eq!(crate::layers::dump_layer(&restored).unwrap(), bytes);
        }
    }
}

#[test]
fn relu_binary_mode_binarizes_and_reads_bit_as_plus_minus_one() {
    use crate::models::{DenseAffine, ReLU};
    let x = [-0.5f32, 0.0, 0.25, 2.0];
    for host_only in [true, false] {
        let input = FrameBuffer::from_values(
            1,
            vec![4],
            DType::F32,
            x.iter().map(|&v| v as f64).collect(),
            host_only,
        )
        .unwrap();
        // FP32 + "binary true": Binarize with -1 / +1, hard-tanh backward.
        let mut relu = ReLU::new();
        relu.command(&["binary", "true"]);
        assert_eq!(
            values(&relu.forward(&input, true).unwrap()),
            vec![-1.0, -1.0, 1.0, 1.0]
        );
        let grad =
            FrameBuffer::from_values(1, vec![4], DType::F32, vec![1.0; 4], host_only).unwrap();
        assert_eq!(
            values(&relu.backward(&grad).unwrap()),
            vec![1.0, 1.0, 1.0, 0.0]
        );
        relu.command(&["binary", "false"]);
        assert_eq!(
            values(&relu.forward(&input, false).unwrap()),
            vec![0.0, 0.0, 0.25, 2.0]
        );

        // BIT output (always binary); a following DenseAffine reads it as -1 / +1.
        let mut relu = ReLU::new().with_bit_dtype(true);
        relu.command(&["binary", "false"]);
        let y = relu.forward(&input, false).unwrap();
        assert_eq!(y.dtype(), DType::Bit);
        let mut dense = DenseAffine::new(4, 1).unwrap();
        dense
            .set_parameters(vec![1.0, 10.0, 100.0, 1000.0], vec![0.0])
            .unwrap();
        assert_eq!(
            values(&dense.forward(&y, false).unwrap()),
            vec![-1.0 - 10.0 + 100.0 + 1000.0]
        );
        let mut restored = ReLU::new();
        let bytes = crate::layers::dump_layer(&relu).unwrap();
        crate::layers::load_layer(&mut restored, &bytes).unwrap();
        assert!(restored.binary_mode());
        assert_eq!(crate::layers::dump_layer(&restored).unwrap(), bytes);
    }
}
