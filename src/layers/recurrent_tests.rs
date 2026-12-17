// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! A layer used several times in one training step (an unrolled recurrent
//! network): each `backward` uses the data of its own `forward`, as with
//! BinaryBrain4's forward stack.

use super::*;
use crate::models::{AveragePooling2d, DenseAffine, ReLU, Sigmoid, Softmax};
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

/// Kind of input values of a layer.
#[derive(Clone, Copy)]
enum Input {
    /// Real values in `[-1, 1)`.
    Real,
    /// Real values in `[0, 1)`.
    Unit,
    /// Binary `0` / `1` values.
    Binary,
}

fn buffer(frames: usize, shape: &[usize], values: Vec<f64>, host_only: bool) -> FrameBuffer {
    FrameBuffer::from_values(frames, shape.to_vec(), DType::F32, values, host_only).unwrap()
}

fn input(
    rng: &mut Lcg,
    frames: usize,
    shape: &[usize],
    kind: Input,
    host_only: bool,
) -> FrameBuffer {
    let count = frames * shape.iter().product::<usize>();
    let values = (0..count)
        .map(|_| {
            let v = rng.next();
            f64::from(match kind {
                Input::Real => v * 2.0 - 1.0,
                Input::Unit => v,
                Input::Binary => f32::from(v > 0.5),
            })
        })
        .collect();
    buffer(frames, shape, values, host_only)
}

/// Output gradient of the shape of `y`.
fn gradient(rng: &mut Lcg, y: &FrameBuffer, host_only: bool) -> FrameBuffer {
    let count = y.frame_size() * y.node_size();
    let values = (0..count).map(|_| f64::from(rng.next() - 0.5)).collect();
    buffer(y.frame_size(), y.node_shape(), values, host_only)
}

fn values(buffer: &FrameBuffer) -> Vec<f32> {
    buffer
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

fn gradients(layer: &mut dyn Layer) -> Vec<f32> {
    let mut grads = Vec::new();
    layer.visit_parameters(&mut |p| grads.extend(p.to_host().unwrap().1));
    grads
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1.0e-4 * (1.0 + e.abs()),
            "{name}[{i}]: {a} != {e}"
        );
    }
}

/// Runs `forward(x1)`, `forward(x2)`, `backward(dy2)`, `backward(dy1)` on one
/// layer and compares with layers that see one input each:
/// `dx1` / `dx2` match, and the parameter gradients add up. `x1` and `x2`
/// have the node shapes `shapes[0]` and `shapes[1]`.
fn check_reuse(
    name: &str,
    make: &dyn Fn() -> Box<dyn Layer>,
    shapes: [&[usize]; 2],
    frames: [usize; 2],
    kind: Input,
    host_only: bool,
) {
    let name = format!("{name} ({})", if host_only { "host" } else { "device" });
    let mut rng = Lcg(7);
    let x1 = input(&mut rng, frames[0], shapes[0], kind, host_only);
    let x2 = input(&mut rng, frames[1], shapes[1], kind, host_only);

    // One layer, used twice.
    let mut shared = make();
    let y1 = shared
        .forward(&x1, true)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let y2 = shared
        .forward(&x2, true)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let dy1 = gradient(&mut rng, &y1, host_only);
    let dy2 = gradient(&mut rng, &y2, host_only);
    let dx2 = shared
        .backward(&dy2)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let dx1 = shared
        .backward(&dy1)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert!(
        shared.backward(&dy1).is_err(),
        "{name}: a third backward has no forward"
    );
    let shared_grads = gradients(shared.as_mut());

    // One layer per input. The second one runs `forward(x1)` first (and
    // drops it with `clear`) to be in the same state for `forward(x2)`.
    let mut first = make();
    assert_close(
        &format!("{name}: y1"),
        &values(&first.forward(&x1, true).unwrap()),
        &values(&y1),
    );
    let expected_dx1 = first.backward(&dy1).unwrap();
    let mut second = make();
    second.forward(&x1, true).unwrap();
    second.clear();
    assert!(second.backward(&dy1).is_err(), "{name}: clear");
    assert_close(
        &format!("{name}: y2"),
        &values(&second.forward(&x2, true).unwrap()),
        &values(&y2),
    );
    let expected_dx2 = second.backward(&dy2).unwrap();

    assert_close(
        &format!("{name}: dx1"),
        &values(&dx1),
        &values(&expected_dx1),
    );
    assert_close(
        &format!("{name}: dx2"),
        &values(&dx2),
        &values(&expected_dx2),
    );
    let expected_grads: Vec<f32> = gradients(first.as_mut())
        .iter()
        .zip(gradients(second.as_mut()))
        .map(|(a, b)| a + b)
        .collect();
    assert_close(
        &format!("{name}: parameter gradients"),
        &shared_grads,
        &expected_grads,
    );
}

type Maker = Box<dyn Fn() -> Box<dyn Layer>>;

/// Name, layer factory, input node shape, frame counts and input kind.
type Case = (&'static str, Maker, Vec<usize>, [usize; 2], Input);

fn cases() -> Vec<Case> {
    fn case(
        name: &'static str,
        make: impl Fn() -> Box<dyn Layer> + 'static,
        shape: &[usize],
        frames: [usize; 2],
        kind: Input,
    ) -> Case {
        (name, Box::new(make), shape.to_vec(), frames, kind)
    }
    vec![
        case(
            "Binarize",
            || Box::new(Binarize::new()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "HardTanh",
            || Box::new(HardTanh::new()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "DenseAffine",
            || Box::new(DenseAffine::with_seed(12, 5, 3).unwrap()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case("ReLU", || Box::new(ReLU::new()), &[12], [8, 5], Input::Real),
        case(
            "ReLU (binary)",
            || Box::new(ReLU::new().with_bit_dtype(true)),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "Sigmoid",
            || Box::new(Sigmoid::new()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "Softmax",
            || Box::new(Softmax::new()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "AveragePooling2d",
            || Box::new(AveragePooling2d::new(2, 2).unwrap()),
            &[2, 4, 4],
            [8, 5],
            Input::Real,
        ),
        case(
            "BatchNormalization",
            || Box::new(BatchNormalization::new()),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "DifferentiableLut (binary)",
            || Box::new(DifferentiableLut::new(vec![8]).unwrap()),
            &[24],
            [40, 24],
            Input::Binary,
        ),
        case(
            "DifferentiableLut (real)",
            || {
                Box::new(
                    DifferentiableLut::new(vec![8])
                        .unwrap()
                        .with_binarize(false),
                )
            },
            &[24],
            [40, 24],
            Input::Unit,
        ),
        case(
            "DifferentiableLut (no batch norm)",
            || {
                Box::new(
                    DifferentiableLut::new(vec![8])
                        .unwrap()
                        .with_batch_norm(false),
                )
            },
            &[24],
            [40, 24],
            Input::Binary,
        ),
        case(
            "AverageLut",
            || Box::new(AverageLut::new(vec![4]).unwrap()),
            &[24],
            [8, 5],
            Input::Binary,
        ),
        case(
            "MaxLut",
            || Box::new(MaxLut::new(vec![4]).unwrap()),
            &[24],
            [8, 5],
            Input::Binary,
        ),
        case(
            "MaxPooling",
            || Box::new(MaxPooling::new(2, 2).unwrap()),
            &[2, 4, 4],
            [8, 5],
            Input::Real,
        ),
        case(
            "StochasticMaxPooling",
            || Box::new(StochasticMaxPooling::new(2, 2).unwrap()),
            &[2, 4, 4],
            [8, 5],
            Input::Unit,
        ),
        case(
            "Dropout",
            || Box::new(Dropout::new(0.5, 1).unwrap()),
            &[12],
            [8, 5],
            Input::Binary,
        ),
        case(
            "InsertBitError",
            || Box::new(InsertBitError::new(0.3, false).unwrap()),
            &[12],
            [8, 5],
            Input::Binary,
        ),
        case(
            "RealToBinary",
            || Box::new(RealToBinary::new(3).unwrap()),
            &[6],
            [8, 5],
            Input::Unit,
        ),
        case(
            "BinaryToReal",
            || Box::new(BinaryToReal::new(3).unwrap()),
            &[6],
            [9, 6],
            Input::Binary,
        ),
        case(
            "BitEncode",
            || Box::new(BitEncode::new(4, Vec::new()).unwrap()),
            &[6],
            [8, 5],
            Input::Unit,
        ),
        case(
            "Reduce",
            || Box::new(Reduce::new(vec![4], 3)),
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "UpSampling",
            || Box::new(UpSampling::new(2, 2).unwrap()),
            &[2, 3, 3],
            [8, 5],
            Input::Real,
        ),
        case(
            "Convolution2d",
            || {
                Box::new(
                    Convolution2d::new(Box::new(DifferentiableLut::new(vec![4]).unwrap()), 3, 3)
                        .unwrap(),
                )
            },
            &[2, 5, 5],
            [8, 5],
            Input::Binary,
        ),
        case(
            "ConvolutionIm2Col",
            || Box::new(ConvolutionIm2Col::new(3, 3, 1, 1).unwrap()),
            &[2, 5, 5],
            [8, 5],
            Input::Real,
        ),
        case(
            "ConvolutionCol2Im",
            || Box::new(ConvolutionCol2Im::new(2, 3).unwrap()),
            &[4],
            [12, 6],
            Input::Real,
        ),
        case(
            "DepthwiseDenseAffineQuantize",
            || {
                Box::new(
                    DepthwiseDenseAffineQuantize::new(DepthwiseDenseAffineQuantizeConfig {
                        output_shape: vec![6],
                        depth_size: 3,
                        ..Default::default()
                    })
                    .unwrap(),
                )
            },
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "BinaryDenseAffine",
            || {
                Box::new(BinaryDenseAffine::new(
                    DenseAffine::with_seed(12, 5, 3).unwrap(),
                    BatchNormalization::new(),
                    Binarize::new(),
                    false,
                ))
            },
            &[12],
            [8, 5],
            Input::Real,
        ),
        case(
            "Sequential",
            || {
                Box::new(Sequential::from_layers(vec![
                    Box::new(DenseAffine::with_seed(12, 6, 5).unwrap()),
                    Box::new(BatchNormalization::new()),
                    Box::new(ReLU::new()),
                    Box::new(DenseAffine::with_seed(6, 3, 6).unwrap()),
                ]))
            },
            &[12],
            [8, 5],
            Input::Real,
        ),
    ]
}

/// Name, layer factory, the two input node shapes, frame counts and input kind.
type ResizedCase = (&'static str, Maker, [Vec<usize>; 2], [usize; 2], Input);

/// Layers that take inputs of any image size, used on two sizes (as in a
/// mipmap network): each backward restores the size of its own forward.
fn resized_cases() -> Vec<ResizedCase> {
    fn case(
        name: &'static str,
        make: impl Fn() -> Box<dyn Layer> + 'static,
        shapes: [&[usize]; 2],
        kind: Input,
    ) -> ResizedCase {
        let shapes = [shapes[0].to_vec(), shapes[1].to_vec()];
        (name, Box::new(make), shapes, [6, 3], kind)
    }
    let sizes: [&[usize]; 2] = [&[2, 8, 6], &[2, 4, 4]];
    vec![
        case(
            "Convolution2d (resized)",
            || {
                Box::new(
                    Convolution2d::new(Box::new(DifferentiableLut::new(vec![4]).unwrap()), 3, 3)
                        .unwrap(),
                )
            },
            sizes,
            Input::Binary,
        ),
        case(
            "Convolution2d same (resized)",
            || {
                Box::new(
                    Convolution2d::new(Box::new(DifferentiableLut::new(vec![4]).unwrap()), 3, 3)
                        .unwrap()
                        .with_padding("same", BorderMode::Reflect101, 0.0)
                        .unwrap(),
                )
            },
            sizes,
            Input::Binary,
        ),
        case(
            "ConvolutionIm2Col (resized)",
            || Box::new(ConvolutionIm2Col::new(3, 3, 1, 1).unwrap()),
            sizes,
            Input::Real,
        ),
        case(
            "MaxPooling (resized)",
            || Box::new(MaxPooling::new(2, 2).unwrap()),
            sizes,
            Input::Real,
        ),
        case(
            "StochasticMaxPooling (resized)",
            || Box::new(StochasticMaxPooling::new(2, 2).unwrap()),
            sizes,
            Input::Unit,
        ),
        case(
            "AveragePooling2d (resized)",
            || Box::new(AveragePooling2d::new(2, 2).unwrap()),
            sizes,
            Input::Real,
        ),
        case(
            "UpSampling (resized)",
            || Box::new(UpSampling::new(2, 2).unwrap()),
            sizes,
            Input::Real,
        ),
        case(
            "Binarize (resized)",
            || Box::new(Binarize::new()),
            sizes,
            Input::Real,
        ),
        case(
            "HardTanh (resized)",
            || Box::new(HardTanh::new()),
            sizes,
            Input::Real,
        ),
        case(
            "ReLU (resized)",
            || Box::new(ReLU::new()),
            sizes,
            Input::Real,
        ),
        case(
            "Sigmoid (resized)",
            || Box::new(Sigmoid::new()),
            sizes,
            Input::Real,
        ),
        case(
            "Dropout (resized)",
            || Box::new(Dropout::new(0.5, 1).unwrap()),
            sizes,
            Input::Binary,
        ),
        case(
            "InsertBitError (resized)",
            || Box::new(InsertBitError::new(0.3, false).unwrap()),
            sizes,
            Input::Binary,
        ),
        case(
            "RealToBinary (resized)",
            || Box::new(RealToBinary::new(3).unwrap()),
            sizes,
            Input::Unit,
        ),
        case(
            "BinaryToReal (resized)",
            || Box::new(BinaryToReal::new(3).unwrap()),
            sizes,
            Input::Binary,
        ),
        case(
            "BitEncode (resized)",
            || Box::new(BitEncode::new(4, Vec::new()).unwrap()),
            sizes,
            Input::Unit,
        ),
    ]
}

#[test]
fn reused_layers_backpropagate_each_forward() {
    for (name, make, shape, frames, kind) in cases() {
        check_reuse(name, make.as_ref(), [&shape, &shape], frames, kind, true);
    }
    for (name, make, shapes, frames, kind) in resized_cases() {
        let shapes = [shapes[0].as_slice(), shapes[1].as_slice()];
        check_reuse(name, make.as_ref(), shapes, frames, kind, true);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_reused_layers_backpropagate_each_forward() {
    if !crate::memory::Memory::new(4, false)
        .unwrap()
        .is_device_available()
    {
        eprintln!("CUDA device not available; skipped");
        return;
    }
    for (name, make, shape, frames, kind) in cases() {
        check_reuse(name, make.as_ref(), [&shape, &shape], frames, kind, false);
    }
    for (name, make, shapes, frames, kind) in resized_cases() {
        let shapes = [shapes[0].as_slice(), shapes[1].as_slice()];
        check_reuse(name, make.as_ref(), shapes, frames, kind, false);
    }
}
