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

#[test]
fn max_lut_takes_the_maximum_and_routes_the_gradient() {
    let (frames, inputs) = (50usize, 24usize);
    let x = pattern(frames, inputs);
    let xb: Vec<f32> = x.iter().map(|&v| (v > 0.7) as u8 as f32).collect();
    let mut results = Vec::new();
    for host_only in sides() {
        for (binarize, binarize_input, bit) in [
            (true, false, false),
            (true, false, true),
            (false, false, false),
            (false, true, false),
        ] {
            let data = if binarize { &xb } else { &x };
            let mut layer = MaxLut::new(vec![4])
                .unwrap()
                .with_connection(Connection::Random)
                .with_binarize(binarize)
                .with_binarize_input(binarize_input)
                .with_bit_dtype(bit);
            let mut input = buffer(frames, &[inputs], data, host_only);
            if bit {
                input = input.to_bit().unwrap();
            }
            let y = layer.forward(&input, true).unwrap();
            assert_eq!(y.is_bit(), bit && binarize);
            let y = values(&y);
            let dy: Vec<f32> = (0..frames * 4).map(|i| (i % 7) as f32 - 3.0).collect();
            let dx = values(
                &layer
                    .backward(&buffer(frames, &[4], &dy, host_only))
                    .unwrap(),
            );
            let lut = layer.lut_table().unwrap().unwrap();
            let mut expected_dx = vec![0.0f32; frames * inputs];
            for f in 0..frames {
                for node in 0..4 {
                    let conn = &lut.connections[node * 6..node * 6 + 6];
                    let v: Vec<f32> = conn
                        .iter()
                        .map(|&c| {
                            let v = data[f * inputs + c];
                            if binarize_input {
                                (v > 0.5) as u8 as f32
                            } else {
                                v
                            }
                        })
                        .collect();
                    let m = v.iter().copied().fold(f32::MIN, f32::max);
                    let first = v.iter().position(|&a| a == m).unwrap();
                    let expected = if binarize { (m > 0.5) as u8 as f32 } else { m };
                    assert_eq!(y[f * 4 + node], expected);
                    expected_dx[f * inputs + conn[first]] += dy[f * 4 + node];
                }
            }
            assert_eq!(dx, expected_dx);
            results.push((y, dx));
        }
    }
    if results.len() == 8 {
        assert_eq!(results[..4], results[4..], "GPU must match CPU");
    }
    let mut layer = MaxLut::new(vec![3]).unwrap();
    layer.set_input_shape(&[12]).unwrap();
    let table = layer.lut_table().unwrap().unwrap();
    assert!(!table.table[0] && table.table[1..64].iter().all(|&t| t));
    roundtrip(&layer, &mut MaxLut::new(vec![3]).unwrap());
}

#[test]
fn standalone_im2col_and_col2im_match_convolution2d() {
    let (frames, shape) = (3usize, [2usize, 5, 6]);
    let x = pattern(frames, 60);
    for host_only in sides() {
        let mut im2col = ConvolutionIm2Col::new(3, 2, 1, 2)
            .unwrap()
            .with_padding("same", BorderMode::Reflect, 0.0)
            .unwrap();
        let col = im2col
            .forward(&buffer(frames, &shape, &x, host_only), true)
            .unwrap();
        let (oh, ow) = im2col.output_size();
        assert_eq!((oh, ow), (5, 3));
        assert_eq!(col.node_shape(), &[2, 3, 2]);
        assert_eq!(col.frame_size(), frames * oh * ow);
        // A pass-through filter: Convolution2d(Reshape) == col2im(im2col(x)).
        let reshape = crate::models::Reshape::new(vec![12]).unwrap();
        let mut conv = Convolution2d::with_stride(Box::new(reshape), 3, 2, 1, 2)
            .unwrap()
            .with_padding("same", BorderMode::Reflect, 0.0)
            .unwrap();
        let expected = conv
            .forward(&buffer(frames, &shape, &x, host_only), true)
            .unwrap();
        let mut col2im = ConvolutionCol2Im::new(oh, ow).unwrap();
        let y = col2im
            .forward(&col.reshape(vec![12]).unwrap(), true)
            .unwrap();
        assert_eq!(y.node_shape(), &[12, oh, ow]);
        assert_eq!(values(&y), values(&expected));
        let dy = pattern(frames, 12 * oh * ow);
        let dyb = buffer(frames, &[12, oh, ow], &dy, host_only);
        let dcol = col2im.backward(&dyb).unwrap();
        let dx = im2col
            .backward(&dcol.reshape(vec![2, 3, 2]).unwrap())
            .unwrap();
        let expected_dx = conv.backward(&dyb).unwrap();
        assert_eq!(values(&dx), values(&expected_dx));
        roundtrip(&im2col, &mut ConvolutionIm2Col::new(1, 1, 1, 1).unwrap());
        roundtrip(&col2im, &mut ConvolutionCol2Im::new(1, 1).unwrap());
    }
}

#[test]
fn plain_depthwise_dense_affine_uses_its_own_format() {
    let config = DepthwiseDenseAffineQuantizeConfig {
        output_shape: vec![6],
        depth_size: 3,
        weight_bits: 2,
        ..Default::default()
    };
    let mut plain = DepthwiseDenseAffineQuantize::new_plain(config.clone()).unwrap();
    plain.set_input_shape(&[12]).unwrap();
    assert_eq!(plain.name(), "DepthwiseDenseAffine");
    plain.command(&["quantize", "true"]);
    assert_eq!(plain.quantized_weights().unwrap(), plain.weights().unwrap());
    let data = roundtrip(
        &plain,
        &mut DepthwiseDenseAffineQuantize::new_plain(config.clone()).unwrap(),
    );
    assert!(data.windows(25).any(|w| w == b"DepthwiseDenseAffine_fp32"));
    // A quantize layer loads it as a plain layer.
    let mut other = DepthwiseDenseAffineQuantize::new(config).unwrap();
    load_layer(&mut other, &data).unwrap();
    assert!(other.is_plain());
}

#[test]
fn dense_affine_quantize_matches_the_reference() {
    use crate::models::{DenseAffine, DenseQuantize};
    use depthwise_dense::quantize_signed;
    let (frames, inputs, outputs) = (9usize, 20usize, 7usize);
    let x: Vec<f32> = pattern(frames, inputs)
        .iter()
        .map(|v| v * 4.0 - 2.0)
        .collect();
    let dy = pattern(frames, outputs);
    let config = DenseQuantize {
        weight_bits: 3,
        weight_scale: 0.0,
        input_bits: 4,
        input_scale: 0.25,
        output_bits: 6,
        output_scale: 0.05,
        ..Default::default()
    };
    let make = || {
        DenseAffine::with_output_shape(vec![outputs])
            .unwrap()
            .with_quantize(config.clone())
            .unwrap()
    };
    let mut results = Vec::new();
    for host_only in sides() {
        let mut layer = make();
        let input = buffer(frames, &[inputs], &x, host_only);
        let y = values(&layer.forward(&input, true).unwrap());
        assert_eq!(values(&input), x, "the input must stay unchanged");
        let dx = values(
            &layer
                .backward(&buffer(frames, &[outputs], &dy, host_only))
                .unwrap(),
        );
        let w = layer.weights().unwrap();
        let b = layer.bias().unwrap();
        let wq: Vec<f32> = w.iter().map(|&v| quantize_signed(v, 3, 0.25)).collect();
        assert_eq!(layer.quantized_weights().unwrap(), wq);
        let xq: Vec<f32> = x.iter().map(|&v| quantize_signed(v, 4, 0.25)).collect();
        for f in 0..frames {
            for o in 0..outputs {
                let acc = quantize_signed(b[o], 3, 0.25)
                    + (0..inputs)
                        .map(|i| wq[o * inputs + i] * xq[f * inputs + i])
                        .sum::<f32>();
                let expected = quantize_signed(acc, 6, 0.05);
                assert!((y[f * outputs + o] - expected).abs() < 1e-5);
            }
            for i in 0..inputs {
                let expected: f32 = (0..outputs)
                    .map(|o| wq[o * inputs + i] * dy[f * outputs + o])
                    .sum();
                assert!((dx[f * inputs + i] - expected).abs() < 1e-5);
            }
        }
        let (dw, _) = layer.gradients().unwrap();
        let expected: f32 = (0..frames).map(|f| dy[f * outputs] * xq[f * inputs]).sum();
        assert!((dw[0] - expected).abs() < 1e-5);
        assert_eq!(layer.name(), "DenseAffineQuantize");
        let data = roundtrip(&layer, &mut make());
        assert!(data.windows(24).any(|w| w == b"DenseAffineQuantize_fp32"));
        results.push(y);
    }
    if results.len() == 2 {
        assert_eq!(results[0], results[1], "GPU must match CPU");
    }
}

#[test]
fn binary_dense_affine_chains_affine_batch_norm_and_binarize() {
    use crate::models::DenseAffine;
    let (frames, inputs) = (16usize, 10usize);
    let x: Vec<f32> = pattern(frames, inputs)
        .iter()
        .map(|v| v * 2.0 - 1.0)
        .collect();
    let make = |bn: bool| {
        BinaryDenseAffine::new(
            DenseAffine::with_output_shape(vec![5]).unwrap(),
            BatchNormalization::new(),
            Binarize::new(),
            false,
        )
        .with_batch_norm(bn)
    };
    for host_only in sides() {
        for bn in [true, false] {
            let mut layer = make(bn);
            let input = buffer(frames, &[inputs], &x, host_only);
            let y = values(&layer.forward(&input, true).unwrap());
            assert_eq!(layer.output_shape(), vec![5]);
            // The same chain built by hand.
            let mut affine = DenseAffine::with_output_shape(vec![5]).unwrap();
            let mut norm = BatchNormalization::new();
            let mut act = Binarize::new();
            let mut h = affine.forward(&input, true).unwrap();
            if bn {
                h = norm.forward(&h, true).unwrap();
            }
            let expected = values(&act.forward(&h, true).unwrap());
            assert_eq!(y, expected);
            let dy = pattern(frames, 5);
            let dx = values(
                &layer
                    .backward(&buffer(frames, &[5], &dy, host_only))
                    .unwrap(),
            );
            let mut g = act.backward(&buffer(frames, &[5], &dy, host_only)).unwrap();
            if bn {
                g = norm.backward(&g).unwrap();
            }
            assert_eq!(dx, values(&affine.backward(&g).unwrap()));
            let mut count = 0;
            layer.visit_parameters(&mut |_| count += 1);
            assert_eq!(count, 4, "affine and batch normalization parameters");
            roundtrip(&layer, &mut make(true));
        }
    }
}

#[test]
fn clear_drops_the_forward_data_of_contained_layers() {
    let mut net = Sequential::new();
    net.push(Box::new(Shared::new(BatchNormalization::new())));
    net.push(Box::new(HardTanh::new()));
    let x = buffer(4, &[2], &[0.1, -0.5, 0.3, 0.9, -0.2, 0.4, 0.7, -0.8], true);
    let y = net.forward(&x, true).unwrap();
    net.clear();
    assert!(net.backward(&y).is_err());
    let y = net.forward(&x, true).unwrap();
    assert!(net.backward(&y).is_ok());
}

#[test]
fn optimizer_objects_round_trip() {
    let adam = OptimizerAdam::new(0.01, 0.8, 0.99);
    let mut writer = ObjectWriter::new();
    adam.dump_object(&mut writer);
    let data = writer.into_bytes();
    // header (6 + 8 + 8 + 18) + version + Object + 6 values
    assert_eq!(data.len(), 40 + 16 + 24);
    let mut restored = OptimizerAdam::default();
    restored.load_object(&mut ObjectReader::new(&data)).unwrap();
    assert_eq!(restored.learning_rate(), 0.01);
    let mut writer = ObjectWriter::new();
    restored.dump_object(&mut writer);
    assert_eq!(writer.into_bytes(), data);
    let mut sgd = OptimizerSgd::new(0.25);
    let mut writer = ObjectWriter::new();
    sgd.dump_object(&mut writer);
    let data = writer.into_bytes();
    assert!(sgd.load_object(&mut ObjectReader::new(&data)).is_ok());
    assert!(
        OptimizerAdaGrad::default()
            .load_object(&mut ObjectReader::new(&data))
            .is_err()
    );
}

#[test]
fn binarize_and_insert_bit_error_objects_keep_every_setting() {
    let x = buffer(1, &[3], &[0.5, -0.5, 2.0], true);

    // version 2 keeps the output levels
    let mut levels01 = Binarize::new().with_levels(0.0, 1.0);
    levels01.set_input_shape(&[3]).unwrap();
    let mut writer = ObjectWriter::new();
    levels01.dump_object(&mut writer).unwrap();
    let mut loaded = Binarize::new();
    loaded
        .load_object(&mut ObjectReader::new(&writer.into_bytes()))
        .unwrap();
    assert_eq!(
        values(&loaded.forward(&x, false).unwrap()),
        vec![1.0, 0.0, 1.0]
    );

    // version 1 (BinaryBrain4 before the fix) still loads, with the default levels
    let mut writer = ObjectWriter::new();
    writer.header("Binarize_fp32_fp32");
    writer.i64(1);
    writer.activation_base(&[3]);
    writer.bool(false);
    writer.f32(0.0);
    writer.f32(-1.0);
    writer.f32(1.0);
    let data = writer.into_bytes();
    let mut old = Binarize::new();
    let mut reader = ObjectReader::new(&data);
    old.load_object(&mut reader).unwrap();
    assert_eq!(reader.position(), data.len());
    assert_eq!(
        values(&old.forward(&x, false).unwrap()),
        vec![1.0, -1.0, 1.0]
    );

    // InsertBitError version 2 keeps mask_mode; version 1 keeps the current one
    let masked = InsertBitError::new(0.25, true).unwrap();
    let mut writer = ObjectWriter::new();
    masked.dump_object(&mut writer).unwrap();
    let data = writer.into_bytes();
    let mut loaded = InsertBitError::new(0.5, false).unwrap();
    loaded.load_object(&mut ObjectReader::new(&data)).unwrap();
    let mut writer = ObjectWriter::new();
    loaded.dump_object(&mut writer).unwrap();
    assert_eq!(writer.into_bytes(), data);

    let mut writer = ObjectWriter::new();
    writer.header("InsertBitError_fp32_fp32");
    writer.i64(1);
    writer.model_base("");
    writer.f64(0.125);
    let data = writer.into_bytes();
    let mut old = InsertBitError::new(0.5, true).unwrap();
    let mut reader = ObjectReader::new(&data);
    old.load_object(&mut reader).unwrap();
    assert_eq!(reader.position(), data.len());
    let mut writer = ObjectWriter::new();
    old.dump_object(&mut writer).unwrap();
    let saved = writer.into_bytes();
    assert_eq!(saved[saved.len() - 1], 1); // mask_mode kept
}
