// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! MNIST LUT-Network CNN in native Rust.
//!
//! Same network and settings as BinaryBrain4's
//! `samples/python/mnist/MnistDifferentiableLutCnn.ipynb` (and
//! `examples/mnist_lut_cnn.py`).
//!
//! ```text
//! cargo run --release --features cuda --example mnist_lut_cnn -- --data-path ../data/MNIST/raw
//! cargo run --release --example mnist_lut_cnn -- --device cpu --epochs 1
//! cargo run --release --features cuda --example mnist_lut_cnn -- --profile --max-steps 20
//! cargo run --release --features cuda --example mnist_lut_cnn -- --net simple --profile
//! ```

use binarybrain5::{
    AverageLut, BinaryToReal, Connection, Convolution2d, DifferentiableLut, Layer, LayerError,
    MaxPooling, OptimizerAdam, Parameter, RealToBinary, Sequential, device_synchronize,
};
use binarybrain5::{
    DType, FrameBuffer, LossSoftmaxCrossEntropy, MetricsCategoricalAccuracy, MnistDataset,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Profile = Arc<Mutex<Vec<(String, Duration, Duration)>>>;

/// Measures the forward/backward time of a layer (with device synchronization).
struct Timed {
    inner: Box<dyn Layer>,
    profile: Option<Profile>,
    index: usize,
}

impl Layer for Timed {
    fn name(&self) -> &'static str {
        "Timed"
    }
    fn set_input_shape(&mut self, shape: &[usize]) -> Result<Vec<usize>, LayerError> {
        self.inner.set_input_shape(shape)
    }
    fn forward(&mut self, x: &FrameBuffer, train: bool) -> Result<FrameBuffer, LayerError> {
        let Some(profile) = &self.profile else {
            return self.inner.forward(x, train);
        };
        device_synchronize()?;
        let started = Instant::now();
        let y = self.inner.forward(x, train)?;
        device_synchronize()?;
        profile.lock().unwrap()[self.index].1 += started.elapsed();
        Ok(y)
    }
    fn backward(&mut self, dy: &FrameBuffer) -> Result<FrameBuffer, LayerError> {
        let Some(profile) = &self.profile else {
            return self.inner.backward(dy);
        };
        device_synchronize()?;
        let started = Instant::now();
        let dx = self.inner.backward(dy)?;
        device_synchronize()?;
        profile.lock().unwrap()[self.index].2 += started.elapsed();
        Ok(dx)
    }
    fn visit_parameters(&mut self, visitor: &mut dyn FnMut(Parameter<'_>)) {
        self.inner.visit_parameters(visitor);
    }
    fn after_update(&mut self) {
        self.inner.after_update();
    }
}

fn dlut(size: usize, connection: Connection) -> Box<dyn Layer> {
    Box::new(
        DifferentiableLut::new(vec![size])
            .unwrap()
            .with_connection(connection),
    )
}

fn average(size: usize) -> Box<dyn Layer> {
    Box::new(AverageLut::new(vec![size]).unwrap())
}

fn conv(layers: Vec<Box<dyn Layer>>, filter: usize) -> Box<dyn Layer> {
    Box::new(Convolution2d::new(Box::new(Sequential::from_layers(layers)), filter, filter).unwrap())
}

/// BinaryBrain4 MnistDifferentiableLutSimple network (`--net simple`).
fn simple_layers(modulation: usize) -> Vec<(&'static str, Box<dyn Layer>)> {
    use Connection::Random;
    vec![
        (
            "RealToBinary",
            Box::new(RealToBinary::new(modulation).unwrap()),
        ),
        ("lut0", dlut(6 * 6 * 64, Random)),
        ("lut1", dlut(6 * 64, Random)),
        ("lut2", dlut(64, Random)),
        ("lut3", dlut(6 * 6 * 10, Random)),
        ("lut4", dlut(6 * 10, Random)),
        ("lut5", dlut(10, Random)),
        (
            "BinaryToReal",
            Box::new(BinaryToReal::new(modulation).unwrap()),
        ),
    ]
}

fn make_network(simple: bool, profile: Option<Profile>) -> Sequential {
    use Connection::{Random, Serial};
    let modulation = if simple { 15 } else { 7 };
    let layers: Vec<(&str, Box<dyn Layer>)> = if simple {
        simple_layers(modulation)
    } else {
        vec![
            (
                "RealToBinary",
                Box::new(RealToBinary::new(modulation).unwrap()),
            ),
            ("conv1", conv(vec![dlut(36 * 6, Random), average(36)], 3)),
            (
                "conv2",
                conv(vec![dlut(2 * 36 * 6, Random), average(2 * 36)], 3),
            ),
            (
                "pool1",
                Box::new(MaxPooling::new(2, 2).unwrap().with_binary(true)),
            ),
            (
                "conv3",
                conv(vec![dlut(2 * 36 * 6, Random), average(2 * 36)], 3),
            ),
            (
                "conv4",
                conv(vec![dlut(4 * 36 * 6, Random), average(4 * 36)], 3),
            ),
            (
                "pool2",
                Box::new(MaxPooling::new(2, 2).unwrap().with_binary(true)),
            ),
            (
                "conv5",
                conv(
                    vec![
                        dlut(6 * 128, Random),
                        average(128),
                        dlut(6 * 6 * 10, Random),
                        dlut(6 * 10, Serial),
                        average(10),
                    ],
                    4,
                ),
            ),
            (
                "BinaryToReal",
                Box::new(BinaryToReal::new(modulation).unwrap()),
            ),
        ]
    };
    if let Some(profile) = &profile {
        let mut entries = profile.lock().unwrap();
        for (name, _) in &layers {
            entries.push((name.to_string(), Duration::ZERO, Duration::ZERO));
        }
    }
    let mut net = Sequential::new();
    for (index, (name, layer)) in layers.into_iter().enumerate() {
        let _ = name;
        net.push(Box::new(Timed {
            inner: layer,
            profile: profile.clone(),
            index,
        }));
    }
    net.set_input_shape(&[1, 28, 28]).unwrap();
    net
}

struct Args {
    data_path: String,
    epochs: usize,
    batch_size: usize,
    host_only: bool,
    max_steps: Option<usize>,
    profile: bool,
    simple: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        data_path: "../data/MNIST/raw".into(),
        epochs: 8,
        batch_size: 64,
        host_only: false,
        max_steps: None,
        profile: false,
        simple: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--data-path" => args.data_path = it.next().expect("--data-path value"),
            "--epochs" => args.epochs = it.next().expect("--epochs value").parse().unwrap(),
            "--batch-size" => args.batch_size = it.next().expect("value").parse().unwrap(),
            "--device" => args.host_only = it.next().expect("--device value") == "cpu",
            "--max-steps" => args.max_steps = Some(it.next().expect("value").parse().unwrap()),
            "--profile" => args.profile = true,
            "--net" => args.simple = it.next().expect("--net value") == "simple",
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

/// Shuffles `0..len` with a small xorshift generator.
fn shuffled(len: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..len).collect();
    let mut state = seed.max(1);
    for i in (1..len).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        indices.swap(i, (state % (i as u64 + 1)) as usize);
    }
    indices
}

fn to_buffers(
    dataset: &MnistDataset,
    indices: &[usize],
    host_only: bool,
) -> Result<(FrameBuffer, FrameBuffer), Box<dyn std::error::Error>> {
    let (images, labels) = dataset.batch(indices)?;
    let images = FrameBuffer::from_values(
        indices.len(),
        vec![1, 28, 28],
        DType::F32,
        images.to_vec()?,
        host_only,
    )?;
    let mut onehot = vec![0.0; indices.len() * 10];
    for (i, &label) in labels.iter().enumerate() {
        onehot[i * 10 + label as usize] = 1.0;
    }
    let targets = FrameBuffer::from_values(indices.len(), vec![10], DType::F32, onehot, host_only)?;
    Ok((images, targets))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args();
    let dir = std::path::Path::new(&args.data_path);
    let train = MnistDataset::from_idx(
        dir.join("train-images-idx3-ubyte"),
        dir.join("train-labels-idx1-ubyte"),
    )?;
    let test = MnistDataset::from_idx(
        dir.join("t10k-images-idx3-ubyte"),
        dir.join("t10k-labels-idx1-ubyte"),
    )?;
    let profile: Option<Profile> = args.profile.then(|| Arc::new(Mutex::new(Vec::new())));
    let mut net = make_network(args.simple, profile.clone());
    let mut optimizer = OptimizerAdam::default();
    let mut loss = LossSoftmaxCrossEntropy::new();
    let mut metrics = MetricsCategoricalAccuracy::new();
    println!("device={}", if args.host_only { "cpu" } else { "cuda" });

    for epoch in 0..args.epochs {
        let started = Instant::now();
        loss.clear();
        metrics.clear();
        let order = shuffled(train.len(), epoch as u64 + 1);
        let mut update_time = Duration::ZERO;
        let mut steps = 0;
        for batch in order.chunks(args.batch_size) {
            if args.max_steps.is_some_and(|max| steps >= max) {
                break;
            }
            let (x, t) = to_buffers(&train, batch, args.host_only)?;
            let y = net.forward(&x, true)?;
            let dy = loss.calculate_with_mini_batch_size(&y, &t, batch.len())?;
            metrics.calculate(&y, &t)?;
            net.backward(&dy)?;
            let update_started = Instant::now();
            optimizer.update(&mut net)?;
            update_time += update_started.elapsed();
            steps += 1;
        }
        let train_time = started.elapsed();
        let (train_loss, train_acc) = (loss.get(), metrics.get());
        loss.clear();
        metrics.clear();
        for (count, batch) in (0..test.len())
            .collect::<Vec<_>>()
            .chunks(args.batch_size)
            .enumerate()
        {
            if args.max_steps.is_some_and(|max| count >= max) {
                break;
            }
            let (x, t) = to_buffers(&test, batch, args.host_only)?;
            let y = net.forward(&x, false)?;
            loss.calculate(&y, &t)?;
            metrics.calculate(&y, &t)?;
        }
        println!(
            "epoch[{epoch}] : train loss={train_loss:.6} acc={train_acc:.6} test loss={:.6} accuracy={:.6} \
             train_time={:.1}s ({:.2} it/s, optimizer {:.1}s)",
            loss.get(),
            metrics.get(),
            train_time.as_secs_f64(),
            steps as f64 / train_time.as_secs_f64(),
            update_time.as_secs_f64(),
        );
        if let Some(profile) = &profile {
            for (name, forward, backward) in profile.lock().unwrap().iter_mut() {
                println!(
                    "    {name:12} forward {:8.3}s backward {:8.3}s",
                    forward.as_secs_f64(),
                    backward.as_secs_f64()
                );
                *forward = Duration::ZERO;
                *backward = Duration::ZERO;
            }
        }
    }
    Ok(())
}
