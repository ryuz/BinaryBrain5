// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Tests of the BinaryBrain4 object format, `BinaryLut` and the Verilog
//! export. `tests/data` holds files written by BinaryBrain4 4.3.2
//! (`tests/data/make_v4_fixtures.py`).

use super::*;
use crate::models::{DenseAffine, ReLU, Sigmoid, Softmax};
use crate::tensor::{DType, FrameBuffer};
use std::path::PathBuf;

fn data_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_path(name)).unwrap()
}

/// Frame-major binary rows -> host frame buffer.
fn rows_buffer(rows: &[Vec<f32>], host_only: bool) -> FrameBuffer {
    let nodes = rows[0].len();
    FrameBuffer::from_values(
        rows.len(),
        vec![nodes],
        DType::F32,
        rows.iter().flatten().map(|&v| v as f64).collect(),
        host_only,
    )
    .unwrap()
}

fn bits(text: &str) -> Vec<f32> {
    text.bytes().map(|b| (b - b'0') as f32).collect()
}

/// Inputs and expected outputs recorded by BinaryBrain4.
fn v4_io() -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let text = String::from_utf8(read("v4_lut_net_io.txt")).unwrap();
    text.lines()
        .map(|line| {
            let (x, y) = line.split_once(' ').unwrap();
            (bits(x), bits(y))
        })
        .unzip()
}

/// The network of `make_v4_fixtures.py`; the first layer stays accessible.
fn v4_lut_net() -> (Sequential, Shared<DifferentiableLut>) {
    let first = Shared::new(DifferentiableLut::new(vec![12]).unwrap());
    let net = Sequential::from_layers(vec![
        Box::new(first.clone()),
        Box::new(DifferentiableLut::new(vec![6]).unwrap().with_n(4).unwrap()),
        Box::new(DifferentiableLut::new(vec![2]).unwrap()),
    ]);
    (net, first)
}

fn frame_rows(buffer: &FrameBuffer) -> Vec<Vec<f32>> {
    let nodes = buffer.node_size();
    let values: Vec<f32> = buffer
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v as f32)
        .collect();
    values.chunks(nodes).map(<[f32]>::to_vec).collect()
}

#[test]
fn binarybrain4_lut_network_loads_and_round_trips() {
    let data = read("v4_lut_net.bb_net");
    let (mut net, _) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    assert_eq!(load_layer(&mut net, &data).unwrap(), data.len());
    // Writing the loaded network gives BinaryBrain4's bytes back.
    assert_eq!(dump_layer(&net).unwrap(), data);

    let (inputs, expected) = v4_io();
    let output = net.forward(&rows_buffer(&inputs, true), false).unwrap();
    assert_eq!(frame_rows(&output), expected);
}

#[test]
fn verilog_export_matches_binarybrain4() {
    let (mut net, _) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    load_layer(&mut net, &read("v4_lut_net.bb_net")).unwrap();
    let expected = String::from_utf8(read("v4_lut_net.v")).unwrap();
    assert_eq!(
        verilog::make_verilog_lut_layers("LutNet", &net, "").unwrap(),
        expected
    );
    let expected = String::from_utf8(read("v4_lut_net_rtl.v")).unwrap();
    assert_eq!(
        verilog::make_verilog_lut_layers("LutNet", &net, "RTL").unwrap(),
        expected
    );
}

#[test]
fn binary_lut_import_matches_binarybrain4() {
    let (mut net, first) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    load_layer(&mut net, &read("v4_lut_net.bb_net")).unwrap();
    let lut = BinaryLut::from_layer(&first).unwrap();
    assert_eq!(dump_layer(&lut).unwrap(), read("v4_binary_lut.bb_net"));

    // The imported tables reproduce the trained layer on binary inputs.
    let (inputs, _) = v4_io();
    let x = rows_buffer(&inputs, true);
    let mut lut = lut;
    let expected = first.lock().forward(&x, false).unwrap();
    let actual = lut.forward(&x, false).unwrap();
    assert_eq!(frame_rows(&actual), frame_rows(&expected));

    // Loading BinaryBrain4's BinaryLut gives the same layer.
    let mut loaded = BinaryLut::new(vec![12]).unwrap();
    load_layer(&mut loaded, &read("v4_binary_lut.bb_net")).unwrap();
    assert_eq!(loaded.lut_table().unwrap(), lut.lut_table().unwrap());
}

fn mixed_network(seed: u64) -> Sequential {
    let conv = Convolution2d::new(
        Box::new(Sequential::from_layers(vec![
            Box::new(DenseAffine::with_output_shape(vec![4]).unwrap()),
            Box::new(BatchNormalization::new()),
            Box::new(ReLU::new()),
        ])),
        3,
        3,
    )
    .unwrap();
    Sequential::from_layers(vec![
        Box::new(conv),
        Box::new(MaxPooling::new(2, 2).unwrap()),
        Box::new(HardTanh::new()),
        Box::new(Binarize::new().with_bit_output()),
        Box::new(RealToBinary::new(2).unwrap()),
        Box::new(DifferentiableLut::new(vec![12]).unwrap().with_seed(seed)),
        Box::new(AverageLut::new(vec![6]).unwrap().with_seed(seed)),
        Box::new(BinaryToReal::new(2).unwrap()),
        Box::new(DenseAffine::with_output_shape(vec![3]).unwrap()),
        Box::new(Sigmoid::new()),
        Box::new(Softmax::new()),
    ])
}

#[test]
fn every_layer_round_trips() {
    let shape = [2usize, 8, 8];
    let mut rng = 7u64;
    let x: Vec<f64> = (0..4 * 128)
        .map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 40) as f64 / (1u64 << 24) as f64
        })
        .collect();
    let input = FrameBuffer::from_values(4, shape.to_vec(), DType::F32, x, true).unwrap();

    let mut source = mixed_network(1);
    source.set_input_shape(&shape).unwrap();
    // Train one step so that the statistics differ from their initial values.
    let y = source.forward(&input, true).unwrap();
    source.backward(&y).unwrap();
    let mut optimizer = OptimizerAdam::default();
    optimizer.update(&mut source).unwrap();
    let expected = source.forward(&input, false).unwrap();
    let data = dump_layer(&source).unwrap();

    // A network with other random initial values takes the saved state.
    let mut target = mixed_network(2);
    target.set_input_shape(&shape).unwrap();
    assert_eq!(load_layer(&mut target, &data).unwrap(), data.len());
    assert_eq!(dump_layer(&target).unwrap(), data);
    let actual = target.forward(&input, false).unwrap();
    assert_eq!(actual.to_vec().unwrap(), expected.to_vec().unwrap());
}

#[test]
fn loading_rejects_a_different_structure() {
    let (mut net, _) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    let mut other =
        Sequential::from_layers(vec![Box::new(DifferentiableLut::new(vec![12]).unwrap())]);
    other.set_input_shape(&[16]).unwrap();
    assert!(load_layer(&mut other, &read("v4_lut_net.bb_net")).is_err());
    let data = read("v4_lut_net.bb_net");
    assert!(load_layer(&mut net, &data[..data.len() - 1]).is_err());
}

#[test]
fn save_and_load_networks_keep_backups() {
    let dir = std::env::temp_dir().join(format!("bb5_storage_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut net, _) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    load_layer(&mut net, &read("v4_lut_net.bb_net")).unwrap();
    for name in ["20260101_000000", "20260102_000000", "20260103_000000"] {
        save_networks(&dir, &net, Some(name), 2).unwrap();
    }
    std::fs::create_dir_all(dir.join("latest")).unwrap();
    assert!(!dir.join("20260101_000000").exists());
    assert_eq!(get_latest_path(&dir).unwrap(), dir.join("20260103_000000"));
    assert_eq!(
        std::fs::read(dir.join("20260103_000000/Sequential.bb_net")).unwrap(),
        read("v4_lut_net.bb_net")
    );
    let (mut loaded, _) = v4_lut_net();
    loaded.set_input_shape(&[16]).unwrap();
    assert!(load_networks(&dir, &mut loaded, None).unwrap());
    assert_eq!(dump_layer(&loaded).unwrap(), read("v4_lut_net.bb_net"));
    assert!(!load_networks(&dir, &mut loaded, Some("missing")).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn readmemb_dump_matches_binarybrain4_format() {
    let text = verilog::make_verilog_readmemb_image_classification(
        &[vec![0.0, 0.9, 0.2], vec![1.0, 0.0, 0.6]],
        &[3, 10],
        4,
    );
    assert_eq!(text, "0011_010\n1010_101\n");
}

#[test]
fn cuda_binary_lut_matches_cpu() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    let (mut net, first) = v4_lut_net();
    net.set_input_shape(&[16]).unwrap();
    load_layer(&mut net, &read("v4_lut_net.bb_net")).unwrap();
    let mut lut = BinaryLut::from_layer(&first).unwrap();
    let (inputs, _) = v4_io();
    let cpu = lut.forward(&rows_buffer(&inputs, true), false).unwrap();
    let gpu = lut.forward(&rows_buffer(&inputs, false), false).unwrap();
    assert!(gpu.is_device_available());
    assert_eq!(frame_rows(&gpu), frame_rows(&cpu));
}
