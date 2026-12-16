// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Tests of Dropout, Shuffle, BitEncode, InsertBitError and Concatenate.

use super::*;
use crate::tensor::{DType, FrameBuffer};

/// Frame-major `[frame][node]` values -> F32 frame buffer.
fn buffer(frames: usize, shape: &[usize], values: &[f32], host_only: bool) -> FrameBuffer {
    FrameBuffer::from_values(
        frames,
        shape.to_vec(),
        DType::F32,
        values.iter().map(|&v| v as f64).collect(),
        host_only,
    )
    .unwrap()
}

fn values(buffer: &FrameBuffer) -> Vec<f32> {
    buffer
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

fn device_available() -> bool {
    crate::memory::Memory::new(4, false)
        .map(|m| m.is_device_available())
        .unwrap_or(false)
}

/// Host first, then the device when available.
fn sides() -> Vec<bool> {
    if device_available() {
        vec![true, false]
    } else {
        vec![true]
    }
}

fn pattern(frames: usize, nodes: usize) -> Vec<f32> {
    (0..frames * nodes)
        .map(|i| ((i * 37 % 23) as f32) / 22.0)
        .collect()
}

fn roundtrip(layer: &dyn Layer, fresh: &mut dyn Layer) -> Vec<u8> {
    let data = dump_layer(layer).unwrap();
    let used = load_layer(fresh, &data).unwrap();
    assert_eq!(used, data.len());
    assert_eq!(dump_layer(fresh).unwrap(), data);
    data
}

#[test]
fn shuffle_interleaves_groups_like_binarybrain4() {
    let (frames, nodes) = (37usize, 12usize);
    let x = pattern(frames, nodes);
    for host_only in sides() {
        for bit in [false, true] {
            let mut layer = Shuffle::new(3, vec![]).unwrap();
            let mut input = buffer(frames, &[nodes], &x, host_only);
            if bit {
                input = input.to_bit().unwrap();
            }
            let y = values(&layer.forward(&input, true).unwrap());
            let xin = values(&input);
            let x_unit = nodes / 3;
            for f in 0..frames {
                for i in 0..x_unit {
                    for j in 0..3 {
                        assert_eq!(y[f * nodes + i * 3 + j], xin[f * nodes + j * x_unit + i]);
                    }
                }
            }
            // backward is the inverse permutation
            let dx = layer
                .backward(&buffer(frames, &[nodes], &y, host_only))
                .unwrap();
            assert_eq!(values(&dx), xin);
        }
    }
    let mut layer = Shuffle::new(4, vec![2, 4]).unwrap();
    assert_eq!(layer.set_input_shape(&[8]).unwrap(), vec![2, 4]);
    roundtrip(&layer, &mut Shuffle::new(1, vec![]).unwrap());
}

#[test]
fn bit_encode_matches_binarybrain4() {
    let (frames, nodes, bits) = (70usize, 3usize, 4usize);
    let mut x = pattern(frames, nodes);
    x[0] = 1.5; // clipped to 1
    x[1] = -0.5; // clipped to 0
    let mut results = Vec::new();
    for host_only in sides() {
        for bit in [false, true] {
            let mut layer = BitEncode::new(bits, vec![]).unwrap().with_bit_dtype(bit);
            let y = layer
                .forward(&buffer(frames, &[nodes, 1], &x, host_only), true)
                .unwrap();
            assert_eq!(y.node_shape(), &[nodes * bits, 1]);
            assert_eq!(y.is_bit(), bit);
            let y = values(&y);
            for f in 0..frames {
                for n in 0..nodes {
                    let v = (x[f * nodes + n].clamp(0.0, 1.0) * 15.0) as i32;
                    for b in 0..bits {
                        assert_eq!(y[f * nodes * bits + b * nodes + n], ((v >> b) & 1) as f32);
                    }
                }
            }
            let dx = layer
                .backward(&buffer(frames, &[nodes * bits, 1], &y, host_only))
                .unwrap();
            assert!(values(&dx).iter().all(|&v| v == 0.0));
            results.push(y);
        }
    }
    let mut layer = BitEncode::new(bits, vec![]).unwrap();
    layer.set_input_shape(&[3, 2]).unwrap();
    roundtrip(&layer, &mut BitEncode::new(1, vec![]).unwrap());
}

#[test]
fn insert_bit_error_flips_with_the_binarybrain4_hash() {
    let (frames, nodes) = (100usize, 50usize);
    let x: Vec<f32> = pattern(frames, nodes)
        .iter()
        .map(|&v| (v > 0.5) as u8 as f32)
        .collect();
    let mut outputs = Vec::new();
    for host_only in sides() {
        for (bit, mask_mode) in [(false, false), (true, false), (false, true)] {
            let mut layer = InsertBitError::new(0.25, mask_mode).unwrap();
            let mut input = buffer(frames, &[nodes], &x, host_only);
            if bit {
                input = input.to_bit().unwrap();
            }
            let before = values(&input);
            let y = values(&layer.forward(&input, true).unwrap());
            assert_eq!(values(&input), before, "the input must not change");
            let dy = vec![1.0f32; frames * nodes];
            let dx = values(
                &layer
                    .backward(&buffer(frames, &[nodes], &dy, host_only))
                    .unwrap(),
            );
            let mut flipped = 0;
            for i in 0..frames * nodes {
                if y[i] != x[i] || (mask_mode && dx[i] == 0.0) {
                    flipped += 1;
                    let expected = if mask_mode { 0.0 } else { 1.0 - x[i] };
                    assert_eq!(y[i], expected);
                    assert_eq!(dx[i], if mask_mode { 0.0 } else { -1.0 });
                } else {
                    assert_eq!(dx[i], 1.0);
                }
            }
            let rate = flipped as f64 / (frames * nodes) as f64;
            assert!((rate - 0.25).abs() < 0.03, "error rate {rate}");
            outputs.push((y, dx));
            // inference passes through
            assert_eq!(values(&layer.forward(&input, false).unwrap()), before);
        }
    }
    if outputs.len() == 6 {
        assert_eq!(outputs[..3], outputs[3..], "GPU must match CPU");
    }
    let layer = InsertBitError::new(0.125, false).unwrap();
    roundtrip(&layer, &mut InsertBitError::new(0.0, false).unwrap());
}

#[test]
fn dropout_drops_whole_nodes_and_scales_in_inference() {
    let (frames, nodes) = (33usize, 64usize);
    let x = pattern(frames, nodes);
    let mut results = Vec::new();
    for host_only in sides() {
        let mut layer = Dropout::new(0.5, 3).unwrap();
        let y = values(
            &layer
                .forward(&buffer(frames, &[nodes], &x, host_only), true)
                .unwrap(),
        );
        let mask = layer.mask().to_vec();
        let kept = mask.iter().filter(|&&k| k).count();
        assert!(kept > 16 && kept < 48, "kept {kept}");
        for f in 0..frames {
            for n in 0..nodes {
                let expected = if mask[n] { x[f * nodes + n] } else { 0.0 };
                assert_eq!(y[f * nodes + n], expected);
            }
        }
        let dx = values(
            &layer
                .backward(&buffer(frames, &[nodes], &x, host_only))
                .unwrap(),
        );
        assert_eq!(dx, y);
        let y = values(
            &layer
                .forward(&buffer(frames, &[nodes], &x, host_only), false)
                .unwrap(),
        );
        for i in 0..x.len() {
            assert_eq!(y[i], x[i] * 0.5f32);
        }
        results.push(mask);
        let data = roundtrip(&layer, &mut Dropout::new(0.1, 1).unwrap());
        assert!(!data.is_empty());
    }
    if results.len() == 2 {
        assert_eq!(results[0], results[1], "the mask depends only on the seed");
    }
}

#[test]
fn concatenate_joins_channels_and_splits_gradients() {
    let frames = 45usize;
    let a = pattern(frames, 2 * 3);
    let b: Vec<f32> = pattern(frames, 3 * 3).iter().map(|v| v + 10.0).collect();
    for host_only in sides() {
        let mut layer = Concatenate::new();
        let xa = buffer(frames, &[2, 3], &a, host_only);
        let xb = buffer(frames, &[3, 3], &b, host_only);
        let y = layer.forward_multi(&[xa, xb], true).unwrap();
        assert_eq!(y.node_shape(), &[5, 3]);
        let yv = values(&y);
        for f in 0..frames {
            assert_eq!(&yv[f * 15..f * 15 + 6], &a[f * 6..f * 6 + 6]);
            assert_eq!(&yv[f * 15 + 6..f * 15 + 15], &b[f * 9..f * 9 + 9]);
        }
        let grads = layer.backward_multi(&y).unwrap();
        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].node_shape(), &[2, 3]);
        assert_eq!(values(&grads[0]), a);
        assert_eq!(values(&grads[1]), b);
        let err = layer.forward_multi(
            &[
                buffer(frames, &[2, 3], &a, host_only),
                buffer(frames, &[1, 6], &a[..frames * 6], host_only),
            ],
            true,
        );
        assert!(err.is_err());
        roundtrip(&layer, &mut Concatenate::new());
    }
}

#[test]
fn frame_buffer_node_operations_keep_every_type() {
    let frames = 40usize;
    for host_only in sides() {
        for dtype in [DType::F32, DType::Bit, DType::I16, DType::F64] {
            let x: Vec<f64> = (0..frames * 6).map(|i| (i % 2) as f64).collect();
            let buf =
                FrameBuffer::from_values(frames, vec![6], dtype, x.clone(), host_only).unwrap();
            let range = buf.node_range(2, 3).unwrap();
            let expected: Vec<f64> = (0..frames)
                .flat_map(|f| x[f * 6 + 2..f * 6 + 5].to_vec())
                .collect();
            assert_eq!(range.to_vec().unwrap(), expected);
            let joined = buf.concatenate(&range).unwrap();
            assert_eq!(joined.node_size(), 9);
            let zeros = FrameBuffer::zeros(frames, vec![4], dtype, host_only).unwrap();
            assert!(zeros.to_vec().unwrap().iter().all(|&v| v == 0.0));
        }
    }
}
