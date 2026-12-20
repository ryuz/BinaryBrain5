// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Python bindings of the layers (BinaryBrain4 compatible model classes).
//!
//! Constructors take the same arguments as BinaryBrain4's Python classes.
//! `bin_dtype` / `fw_dtype` are accepted for source compatibility: binary
//! values are always `0.0` / `1.0` in F32 frame buffers (BinaryBrain4's `BIT`
//! semantics). The only layer whose behavior depends on it is `MaxPooling`
//! (`fw_dtype=DType.BIT` selects the binary backward).

use super::{PyFrameBuffer, convert_error};
use crate::FrameBuffer;
use crate::layers::{
    AverageLut, BatchNormalization, Binarize, BinaryDenseAffine, BinaryLut, BinaryToReal,
    BitEncode, BorderMode, Concatenate, Connection, Convolution2d, ConvolutionCol2Im,
    ConvolutionIm2Col, DepthwiseDenseAffineQuantize, DepthwiseDenseAffineQuantizeConfig,
    DifferentiableLut, Dropout, HardTanh, InsertBitError, Layer, MaxLut, MaxPooling,
    OptimizerAdaGrad, OptimizerAdam, OptimizerSgd, RealToBinary, Reduce, Sequential, Shared,
    Shuffle, StochasticMaxPooling, Switcher, UpSampling, dump_layer, load_layer,
};
use crate::models::{
    AveragePooling2d, DenseAffine, DenseQuantize, ReLU, Reshape, Sigmoid, Softmax,
};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple};

/// A layer handle that can be put into containers while staying usable.
trait LayerHandle {
    fn boxed(&self) -> Box<dyn Layer>;
}

fn extract_layer(object: &Bound<'_, PyAny>) -> PyResult<Box<dyn Layer>> {
    macro_rules! try_handle {
        ($($ty:ty),*) => {
            $(if let Ok(layer) = object.cast::<$ty>() {
                return Ok(layer.borrow().boxed());
            })*
        };
    }
    try_handle!(
        PyDifferentiableLut,
        PyAverageLut,
        PyMaxPooling,
        PyRealToBinary,
        PyBinaryToReal,
        PyConvolution2d,
        PySequential,
        PySwitcher,
        PyStochasticMaxPooling,
        PyReduce,
        PyDepthwiseDenseAffineQuantize,
        PyDenseAffine,
        PyReLU,
        PySigmoid,
        PySoftmax,
        PyAveragePooling,
        PyUpSampling,
        PyReshape,
        PyBatchNormalization,
        PyBinarize,
        PyHardTanh,
        PyBinaryLut,
        PyDropout,
        PyShuffle,
        PyBitEncode,
        PyInsertBitError,
        PyConcatenate,
        PyMaxLut,
        PyConvolutionIm2Col,
        PyConvolutionCol2Im,
        PyDepthwiseDenseAffine,
        PyDenseAffineQuantize,
        PyBinaryDenseAffine
    );
    Err(PyValueError::new_err(format!(
        "not a binarybrain5 layer: {}",
        object.get_type().name()?
    )))
}

fn run_forward(
    py: Python<'_>,
    layer: &mut dyn Layer,
    x: &PyFrameBuffer,
    train: bool,
) -> PyResult<PyFrameBuffer> {
    let input = x.inner.clone();
    let output = py
        .detach(|| layer.forward(&input, train))
        .map_err(convert_error)?;
    Ok(PyFrameBuffer { inner: output })
}

fn run_backward(
    py: Python<'_>,
    layer: &mut dyn Layer,
    dy: &PyFrameBuffer,
) -> PyResult<PyFrameBuffer> {
    let grad: FrameBuffer = dy.inner.clone();
    let output = py.detach(|| layer.backward(&grad)).map_err(convert_error)?;
    Ok(PyFrameBuffer { inner: output })
}

fn shape_arg(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(size) = shape.extract::<usize>() {
        return Ok(vec![size]);
    }
    shape.extract::<Vec<usize>>()
}

fn to_numpy_2d<'py>(
    py: Python<'py>,
    values: &[f32],
    columns: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let array = numpy
        .getattr("array")?
        .call1((values.to_vec(), "float32"))?;
    array.call_method1("reshape", ((values.len() / columns.max(1), columns),))
}

fn from_numpy_f32(array: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let numpy = PyModule::import(array.py(), "numpy")?;
    let converted = numpy
        .getattr("ascontiguousarray")?
        .call1((array, "float32"))?;
    converted
        .call_method1("reshape", (-1,))?
        .call_method0("tolist")?
        .extract::<Vec<f32>>()
}

/// The layer as binary LUTs (`Layer::lut_table`).
fn lut_info(layer: &dyn Layer) -> PyResult<crate::layers::LutTable> {
    layer
        .lut_table()
        .map_err(convert_error)?
        .ok_or_else(|| PyValueError::new_err("not a LUT layer"))
}

/// BinaryBrain4 `get_connection_list`: the inputs of every output node.
fn connection_list(layer: &dyn Layer) -> PyResult<Vec<Vec<usize>>> {
    let lut = lut_info(layer)?;
    Ok(lut
        .connections
        .chunks(lut.n.max(1))
        .map(<[usize]>::to_vec)
        .collect())
}

/// BinaryBrain4 `get_lut_table_list`: the binary table of every output node.
fn lut_table_list(layer: &dyn Layer) -> PyResult<Vec<Vec<bool>>> {
    let lut = lut_info(layer)?;
    Ok(lut
        .table
        .chunks(lut.table_size().max(1))
        .map(<[bool]>::to_vec)
        .collect())
}

/// Sets the instance name (BinaryBrain4 `name=`).
/// Sets the input shape through the `Shared` wrapper, which records the
/// shapes for `get_input_shape` / `get_output_shape`.
fn with_input_shape<T: Layer>(
    mut layer: Shared<T>,
    input_shape: Option<Vec<usize>>,
) -> PyResult<Shared<T>> {
    if let Some(shape) = input_shape {
        Layer::set_input_shape(&mut layer, &shape).map_err(convert_error)?;
    }
    Ok(layer)
}

fn named<T: Layer>(layer: Shared<T>, name: Option<&str>) -> Shared<T> {
    if let Some(name) = name {
        layer.set_name(name);
    }
    layer
}

macro_rules! layer_methods {
    ($ty:ty { $($extra:tt)* }) => {
        layer_methods!(@base $ty {
            /// Forward
            ///
            /// 学習と推論の順伝搬を行う。`train=True` では学習用に、`backward` で使うデータを
            /// 保持する（Batch Normalization はミニバッチの統計を使う）。`train=False` では推論として
            /// 計算する。
            ///
            /// Args:
            ///     x (FrameBuffer): 入力データ
            ///     train (bool): True で学習、False で推論
            ///
            /// Returns:
            ///     FrameBuffer: 出力データ
            #[pyo3(signature = (x, train=true))]
            fn forward(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
                let mut layer = self.inner.clone();
                run_forward(py, &mut layer, x, train)
            }

            /// Backward
            ///
            /// 直前の `forward` の結果に対する勾配を計算しながら逆伝搬する。必ず `forward`
            /// （`train=True`）と対で呼び出す。パラメータの勾配は加算で蓄積され、最適化の
            /// `update` で消去される。
            ///
            /// Args:
            ///     dy (FrameBuffer): 出力の勾配
            ///
            /// Returns:
            ///     FrameBuffer: 入力の勾配
            fn backward(&self, py: Python<'_>, dy: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
                let mut layer = self.inner.clone();
                run_backward(py, &mut layer, dy)
            }

            /// `forward` と同じ。
            #[pyo3(signature = (x, train=true))]
            fn __call__(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
                self.forward(py, x, train)
            }

            /// 複数入力の Forward
            ///
            /// 入力が 1 つの層では、要素 1 個のリストを受け取って `forward` する。
            ///
            /// Args:
            ///     xs (List[FrameBuffer]): 入力データのリスト（要素 1 個）
            ///     train (bool): True で学習、False で推論
            ///
            /// Returns:
            ///     List[FrameBuffer]: 出力データのリスト
            #[pyo3(signature = (xs, train=true))]
            fn forward_multi(&self, py: Python<'_>, xs: Vec<PyRef<'_, PyFrameBuffer>>, train: bool) -> PyResult<Vec<PyFrameBuffer>> {
                let x = single_item(xs, "forward_multi")?;
                Ok(vec![self.forward(py, &x, train)?])
            }

            /// 複数入力の Backward
            ///
            /// 入力が 1 つの層では、要素 1 個のリストを受け取って `backward` する。
            ///
            /// Args:
            ///     dys (List[FrameBuffer]): 出力の勾配のリスト（要素 1 個）
            ///
            /// Returns:
            ///     List[FrameBuffer]: 入力の勾配のリスト
            fn backward_multi(&self, py: Python<'_>, dys: Vec<PyRef<'_, PyFrameBuffer>>) -> PyResult<Vec<PyFrameBuffer>> {
                let dy = single_item(dys, "backward_multi")?;
                Ok(vec![self.backward(py, &dy)?])
            }

            /// 複数入力の入力シェイプ設定
            ///
            /// 入力が 1 つの層では、要素 1 個のリストを受け取って `set_input_shape` する。
            ///
            /// Args:
            ///     shapes (List[List[int]]): 入力シェイプのリスト（要素 1 個）
            ///
            /// Returns:
            ///     List[List[int]]: 出力シェイプのリスト
            fn set_input_shape_multi(&self, shapes: Vec<Vec<usize>>) -> PyResult<Vec<Vec<usize>>> {
                let shape = single_item(shapes, "set_input_shape_multi")?;
                Ok(vec![Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?])
            }

            $($extra)*
        });
    };
    // Everything but forward / backward / __call__.
    (@base $ty:ty { $($extra:tt)* }) => {
        impl LayerHandle for $ty {
            fn boxed(&self) -> Box<dyn Layer> {
                Box::new(self.inner.clone())
            }
        }

        #[pymethods]
        impl $ty {
            /// 入力シェイプ設定
            ///
            /// モデルの生成時に入力のシェイプを決める必要はなく、ネットワークを組んだ後に
            /// `set_input_shape` を呼ぶと、各層に形状が順に伝わる。パラメータの大きさや結線は
            /// ここで決まるので、ネットワークを組んだ後に一度だけ呼び出すことを想定している。
            ///
            /// Args:
            ///     shape (List[int]): 入力シェイプ
            ///
            /// Returns:
            ///     List[int]: 出力シェイプ
            fn set_input_shape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
                let shape = shape_arg(shape)?;
                Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)
            }

            /// 入力シェイプ取得
            ///
            /// Returns:
            ///     List[int]: 入力シェイプ
            fn get_input_shape(&self) -> Vec<usize> {
                Layer::input_shape(&self.inner)
            }

            /// 出力シェイプ取得
            ///
            /// Returns:
            ///     List[int]: 出力シェイプ
            fn get_output_shape(&self) -> Vec<usize> {
                Layer::output_shape(&self.inner)
            }

            /// モデル情報取得
            ///
            /// モデルの構成と形状を表示用の文字列で返す。
            ///
            /// Args:
            ///     depth (int): 表示する入れ子の深さ（0 で制限なし）
            ///     columns (int): 表示の幅
            ///     nest (int): 字下げの段数
            ///
            /// Returns:
            ///     str: モデル情報
            #[pyo3(signature = (depth=0, *, columns=70, nest=0))]
            fn get_info(&self, depth: usize, columns: usize, nest: usize) -> String {
                crate::layers::info_string(&self.inner, depth, columns, nest)
            }

            /// パラメータ変数取得
            ///
            /// 学習対象のパラメータを `Variables` として返す。主に最適化
            /// （`Optimizer.set_variables`）に渡すためのもの。
            ///
            /// Returns:
            ///     Variables: パラメータ変数
            fn get_parameters(&self) -> PyVariables {
                PyVariables { model: std::sync::Mutex::new(Some(self.boxed())) }
            }

            /// 勾配変数取得
            ///
            /// `get_parameters` と対になる勾配を `Variables` として返す。主に最適化
            /// （`Optimizer.set_variables`）に渡すためのもの。
            ///
            /// Returns:
            ///     Variables: 勾配変数
            fn get_gradients(&self) -> PyVariables {
                self.get_parameters()
            }

            /// コマンドの送信
            ///
            /// コマンド文字列で層の設定を変える（例: `"binary false"`、`"parameter_lock true"`、
            /// `"switch_model lut"`）。`Sequential` などのコンテナは、持っている層に再帰的に
            /// コマンドを伝えるので、複数の層をまとめて設定できる。コマンドの一覧は
            /// 「層」のページにある。
            ///
            /// Args:
            ///     command (str): コマンド文字列
            ///     send_to (str): 送信先。層の名前（クラス名）かインスタンス名。`"all"` で全層
            #[pyo3(signature = (command, send_to="all"))]
            fn send_command(&self, command: &str, send_to: &str) {
                let mut layer = self.inner.clone();
                crate::layers::send_command(&mut layer, command, send_to);
            }

            /// インスタンス名の設定
            ///
            /// インスタンス名は、表示や保存時のファイル名に使われる。
            ///
            /// Args:
            ///     name (str): インスタンス名
            fn set_name(&self, name: &str) {
                self.inner.set_name(name);
            }

            /// インスタンス名の取得
            ///
            /// 名前が設定されていない場合はモデル名（クラス名）を返す。
            ///
            /// Returns:
            ///     str: インスタンス名
            fn get_name(&self) -> String {
                let name = self.inner.get_name();
                if name.is_empty() { self.get_model_name() } else { name }
            }

            /// モデル名（クラス名）の取得
            ///
            /// Returns:
            ///     str: モデル名
            fn get_model_name(&self) -> String {
                self.inner.lock().name().to_string()
            }

            /// バイトデータにシリアライズ
            ///
            /// モデルのデータを BinaryBrain4 と同じ形式のバイト列にする。
            ///
            /// Returns:
            ///     bytes: シリアライズしたデータ
            fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
                let data = dump_layer(self.boxed().as_ref()).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data))
            }

            /// バイトデータからロード
            ///
            /// `dumps`（または BinaryBrain4）で作ったデータを読み込む。
            ///
            /// Args:
            ///     data (bytes): シリアライズしたデータ
            ///
            /// Returns:
            ///     bytes: 読み込んだオブジェクトの後に続くデータ
            fn loads<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
                let mut layer = self.boxed();
                let used = load_layer(layer.as_mut(), data).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data[used..]))
            }

            /// ファイルに保存
            ///
            /// `dumps` の結果をファイルに書く。
            ///
            /// Args:
            ///     filename (str): ファイル名
            fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
                dump_file(self.boxed().as_ref(), &filename)
            }

            /// ファイルからロード
            ///
            /// `dump` で保存したファイルを読み込む。
            ///
            /// Args:
            ///     filename (str): ファイル名
            fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
                load_file(self.boxed().as_mut(), &filename)
            }

            /// オブジェクト名の取得
            ///
            /// 保存データのヘッダに書かれる名前（例: `DenseAffine_fp32`）を返す。
            ///
            /// Returns:
            ///     str: オブジェクト名
            fn get_object_name(&self) -> PyResult<String> {
                object_name(self.boxed().as_ref())
            }

            /// インスタンス名の設定確認
            ///
            /// Returns:
            ///     bool: インスタンス名が設定されていれば True
            fn is_named(&self) -> bool {
                !self.inner.get_name().is_empty()
            }

            /// `forward` で `backward` のために保持したデータを捨てる。
            fn clear(&self) {
                Layer::clear(&mut self.inner.clone());
            }

            /// モデル情報表示
            ///
            /// `get_info` の結果を表示する。
            ///
            /// Args:
            ///     depth (int): 表示する入れ子の深さ（0 で制限なし）
            #[pyo3(signature = (depth=0))]
            fn print_info(&self, depth: usize) {
                println!("{}", crate::layers::info_string(&self.inner, depth, 70, 0));
            }

            /// 入力ノード数（入力シェイプの要素数）の取得
            ///
            /// Returns:
            ///     int: 入力ノード数
            fn get_input_node_size(&self) -> usize {
                Layer::input_shape(&self.inner).iter().product()
            }

            /// 出力ノード数（出力シェイプの要素数）の取得
            ///
            /// Returns:
            ///     int: 出力ノード数
            fn get_output_node_size(&self) -> usize {
                Layer::output_shape(&self.inner).iter().product()
            }

            fn __str__(&self) -> String {
                crate::layers::info_string(&self.inner, 1, 70, 0)
            }

            fn __repr__(&self) -> String {
                self.__str__()
            }

            $($extra)*
        }
    };
}

/// `layer.dumps()` written to `filename`.
fn dump_file(layer: &dyn Layer, filename: &std::path::Path) -> PyResult<()> {
    let data = dump_layer(layer).map_err(convert_error)?;
    std::fs::write(filename, data)
        .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))
}

/// Loads `filename` into `layer` (BinaryBrain4 warns about trailing data).
fn load_file(layer: &mut dyn Layer, filename: &std::path::Path) -> PyResult<()> {
    let data = std::fs::read(filename)
        .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))?;
    let used = load_layer(layer, &data).map_err(convert_error)?;
    if used != data.len() {
        println!("[Model.loads] warrning: data is too long");
    }
    Ok(())
}

/// The object name in the header of the saved data.
fn object_name(layer: &dyn Layer) -> PyResult<String> {
    let data = dump_layer(layer).map_err(convert_error)?;
    crate::layers::ObjectReader::new(&data)
        .header()
        .map_err(convert_error)
}

/// BinaryBrain4 `forward_multi` / `backward_multi` / `set_input_shape_multi`
/// of a single-input layer: a list of one item.
fn single_item<T>(items: Vec<T>, what: &str) -> PyResult<T> {
    let count = items.len();
    let mut items = items.into_iter();
    match (items.next(), items.next()) {
        (Some(item), None) => Ok(item),
        _ => Err(PyValueError::new_err(format!(
            "{what}: expected a list of one item, got {count}"
        ))),
    }
}

/// 微分可能 LUT モデル
///
/// Stochastic-LUT、Batch Normalization、2 値化（backward は hard-tanh）で構成される。
/// FPGA の LUT に変換できるルックアップテーブル型のモデルを学習できる。
/// 学習後は `BinaryLut.from_sparse_model` で推論用の LUT に変換できる。
///
/// 各ノードの forward（2 値モード）:
///
/// 1. 2 値の入力を確率 `0.5 ± 0.25` に写す。
/// 2. `y = Σ_k W[k] Π_j (k のビット j ? x_j : 1 - x_j)`
/// 3. Batch Normalization（学習時はミニバッチ、推論時は移動平均の統計）
/// 4. `y > 0.5` で 1、それ以外は 0
///
/// `binarize=False` では入力を `[0, 1]` に切り詰めた確率として扱い、出力は hard-tanh
/// （`[0, 1]` に切り詰め）になる。純粋な Stochastic 演算だけを行う場合は、`binarize` と
/// `batch_norm` の両方を False にする。
///
/// コマンド: `binary`、`lut_binarize`（テーブルを `W > 0.5` の 0/1 として使う）、
/// `batch_norm`、`momentum`、`parameter_lock`
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     connection (str): 結線方法。`'random'`、`'serial'`、`'depthwise'`、`'pointwise'`
///     batch_norm (bool): Batch Normalization を有効にするか
///     binarize (bool): 2 値化出力を有効にするか
///     momentum (float): Batch Normalization の移動平均の momentum
///     gamma (float): Batch Normalization の gamma
///     beta (float): Batch Normalization の beta
///     N (int): LUT の入力数（2〜6）
///     seed (int): 結線と重みの初期値の乱数シード
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     bin_dtype (DType): 2 値出力の型。`DType.FP32`（既定）か `DType.BIT`（`binarize=True` のときだけ）
///     real_dtype (DType): 実数の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "DifferentiableLut")]
pub struct PyDifferentiableLut {
    inner: Shared<DifferentiableLut>,
}

layer_methods!(PyDifferentiableLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        connection="random",
        batch_norm=true,
        binarize=true,
        momentum=0.9,
        gamma=0.3,
        beta=0.5,
        N=6,
        seed=1,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        connection: &str,
        batch_norm: bool,
        binarize: bool,
        momentum: f32,
        gamma: f32,
        beta: f32,
        N: usize,
        seed: u64,
        input_shape: Option<Vec<usize>>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = DifferentiableLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_batch_norm(batch_norm)
            .with_binarize(binarize)
            .with_momentum(momentum)
            .with_gamma(gamma)
            .with_beta(beta)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重み（LUT テーブル）の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 2**N)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        to_numpy_2d(py, &layer.w().map_err(convert_error)?, 1 << layer.n())
    }

    /// 重み（LUT テーブル）の設定
    ///
    /// Args:
    ///     values (numpy.ndarray): `(出力ノード数, 2**N)` の重み
    #[allow(non_snake_case)]
    fn set_W(&self, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = from_numpy_f32(values)?;
        self.inner.lock().set_w(&values).map_err(convert_error)
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 2**N)` の勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        to_numpy_2d(py, &layer.dw().map_err(convert_error)?, 1 << layer.n())
    }

    /// 接続先の取得
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///
    /// Returns:
    ///     int: 接続している入力ノード番号（入力シェイプを平坦にした番号）
    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// 接続リスト取得
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで返す。入出力のシェイプにかかわらず、
    /// ノード番号は平坦にした番号である。
    ///
    /// Returns:
    ///     List[List[int]]: `[出力ノード][入力]` の入力ノード番号
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// LUT テーブルのリスト取得
    ///
    /// 各出力ノードの 2 値テーブルを返す。パターン番号のビット `j` が入力 `j` の値に
    /// あたる。
    ///
    /// Returns:
    ///     List[List[bool]]: `[出力ノード][パターン]` の出力
    ///
    /// 推論時の出力を、入力の全パターンについて現在のパラメータから計算したもの。
    /// `BinaryLut` に変換したときのテーブルと同じになる。
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    /// 接続リスト設定
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで設定する。ノード番号は入出力のシェイプを
    /// 平坦にした番号である。
    ///
    /// Args:
    ///     connection_list (List[List[int]]): `[出力ノード][入力]` の入力ノード番号
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let rows = self.get_output_node_size();
        let inputs = self.get_input_node_size();
        if connection_list.len() != rows {
            return Err(PyValueError::new_err("connection list: wrong number of output nodes"));
        }
        for (node, row) in connection_list.iter().enumerate() {
            if row.len() != self.get_node_connection_size(node)? {
                return Err(PyValueError::new_err("connection list: wrong number of inputs"));
            }
            if let Some(&bad) = row.iter().find(|&&index| index >= inputs) {
                return Err(PyValueError::new_err(format!(
                    "connection list: input node {bad} out of range"
                )));
            }
        }
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                self.set_node_connection_index(node, i, index)?;
            }
        }
        Ok(())
    }


    /// ノードの入力数（LUT の入力数 `N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: 入力数
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(self.inner.lock().n())
    }

    /// ノードの LUT テーブルの大きさ（`2**N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: テーブルの大きさ
    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// LUT テーブルの値の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///     bitpos (int): 入力パターン（ビット `j` が入力 `j` の値）
    ///
    /// Returns:
    ///     bool: そのパターンでの出力
    ///
    /// 推論時の出力を、入力の全パターンについて現在のパラメータから計算したもの。
    /// `BinaryLut` に変換したときのテーブルと同じになる。
    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
    }

    /// 接続先の設定
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///     input_node (int): 接続する入力ノード番号（入力シェイプを平坦にした番号）
    fn set_node_connection_index(
        &self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> PyResult<()> {
        self.inner
            .lock()
            .set_connection_index(output_node, input_index, input_node)
            .map_err(convert_error)
    }

    /// Batch Normalization の移動平均の取得
    ///
    /// Returns:
    ///     numpy.ndarray: ノードごとの平均
    fn get_running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.running_mean().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// `get_running_mean` と同じ（BinaryBrain4 の名前）。
    fn get_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_running_mean(py)
    }

    /// `get_running_var` と同じ（BinaryBrain4 の名前）。
    fn get_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.get_running_var(py)
    }

    /// Batch Normalization の gamma の取得
    ///
    /// Returns:
    ///     float: gamma
    fn get_gamma(&self) -> f32 {
        self.inner.lock().gamma()
    }

    /// Batch Normalization の beta の取得
    ///
    /// Returns:
    ///     float: beta
    fn get_beta(&self) -> f32 {
        self.inner.lock().beta()
    }

    /// Batch Normalization の移動分散の取得
    ///
    /// Returns:
    ///     numpy.ndarray: ノードごとの分散
    fn get_running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.running_var().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// Batch Normalization の移動平均と移動分散の設定
    ///
    /// Args:
    ///     mean (numpy.ndarray): ノードごとの平均
    ///     var (numpy.ndarray): ノードごとの分散
    fn set_running_stats(
        &self,
        mean: &Bound<'_, PyAny>,
        var: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mean = from_numpy_f32(mean)?;
        let var = from_numpy_f32(var)?;
        self.inner
            .lock()
            .set_running_stats(&mean, &var)
            .map_err(convert_error)
    }

    /// 出力シェイプ（`get_output_shape` と同じ）
    #[getter(output_shape)]
    fn output_shape_property(&self) -> Vec<usize> {
        self.inner.lock().output_shape().to_vec()
    }

    /// 入力シェイプ（`get_input_shape` と同じ）
    #[getter(input_shape)]
    fn input_shape_property(&self) -> Vec<usize> {
        self.inner.lock().input_shape().to_vec()
    }
});

/// 平均 LUT モデル
///
/// `N` 個の入力の平均をとる。2 値化時は多数決（同数は 0）になる。学習するパラメータは
/// なく、多数決の LUT として `BinaryLut` に変換できる。`DifferentiableLutBlock` の
/// 最後の段などで、ノード数を `1/N` に減らすのに使う。
///
/// backward は `dy / N` を各入力に返す。
///
/// コマンド: `binary`（入出力とも）、`binarize_input`、`binarize_output`
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     connection (str): 結線方法。`'random'`、`'serial'`、`'depthwise'`、`'pointwise'`
///     binarize (bool): 出力を `> 0.5` で 2 値化するか
///     binarize_input (bool): 入力を `> 0.5` で 2 値化してから平均するか
///     N (int): 入力数
///     seed (int): 結線の乱数シード
///     bin_dtype (DType): 2 値出力の型。`DType.FP32`（既定）か `DType.BIT`（`binarize=True` のときだけ）
///     real_dtype (DType): 実数の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "AverageLut")]
pub struct PyAverageLut {
    inner: Shared<AverageLut>,
}

layer_methods!(PyAverageLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        connection="serial",
        binarize=true,
        binarize_input=false,
        N=6,
        seed=1,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        connection: &str,
        binarize: bool,
        binarize_input: bool,
        N: usize,
        seed: u64,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = AverageLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_binarize(binarize)
            .with_binarize_input(binarize_input)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 接続先の設定
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///     input_node (int): 接続する入力ノード番号（入力シェイプを平坦にした番号）
    fn set_node_connection_index(
        &self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> PyResult<()> {
        self.inner
            .lock()
            .set_connection_index(output_node, input_index, input_node)
            .map_err(convert_error)
    }

    /// 接続リスト設定
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで設定する。ノード番号は入出力のシェイプを
    /// 平坦にした番号である。
    ///
    /// Args:
    ///     connection_list (List[List[int]]): `[出力ノード][入力]` の入力ノード番号
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let n = lut_info(self.boxed().as_ref())?.n;
        if connection_list.len() != self.get_output_node_size()
            || connection_list.iter().any(|row| row.len() != n)
        {
            return Err(PyValueError::new_err("connection list: wrong size"));
        }
        let mut layer = self.inner.lock();
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                layer.set_connection_index(node, i, index).map_err(convert_error)?;
            }
        }
        Ok(())
    }

    /// 接続先の取得
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///
    /// Returns:
    ///     int: 接続している入力ノード番号（入力シェイプを平坦にした番号）
    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// 接続リスト取得
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで返す。入出力のシェイプにかかわらず、
    /// ノード番号は平坦にした番号である。
    ///
    /// Returns:
    ///     List[List[int]]: `[出力ノード][入力]` の入力ノード番号
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// LUT テーブルのリスト取得
    ///
    /// 各出力ノードの 2 値テーブルを返す。パターン番号のビット `j` が入力 `j` の値に
    /// あたる。
    ///
    /// Returns:
    ///     List[List[bool]]: `[出力ノード][パターン]` の出力
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }


    /// ノードの入力数（LUT の入力数 `N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: 入力数
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(lut_info(self.boxed().as_ref())?.n)
    }

    /// ノードの LUT テーブルの大きさ（`2**N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: テーブルの大きさ
    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// LUT テーブルの値の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///     bitpos (int): 入力パターン（ビット `j` が入力 `j` の値）
    ///
    /// Returns:
    ///     bool: そのパターンでの出力
    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
    }
});

/// 最大値 LUT モデル
///
/// `N` 個の入力の最大値をとる（2 値入力では OR）。学習するパラメータはなく、OR の
/// LUT として `BinaryLut` に変換できる。backward は最大値を持つ最初の入力に `dy` を
/// 返す。
///
/// BinaryBrain4 と違い、`binarize` と `binarize_input` が働く。
///
/// コマンド: `binary`、`binarize_input`、`binarize_output`
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     N (int): 入力数
///     connection (str): 結線方法。`'random'`、`'serial'`、`'depthwise'`、`'pointwise'`
///     binarize (bool): 出力を `> 0.5` で 2 値化するか
///     binarize_input (bool): 入力を `> 0.5` で 2 値化してから最大値をとるか
///     seed (int): 結線の乱数シード
///     bin_dtype (DType): 2 値出力の型。`DType.FP32`（既定）か `DType.BIT`（`binarize=True` のときだけ）
///     real_dtype (DType): 実数の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "MaxLut")]
pub struct PyMaxLut {
    inner: Shared<MaxLut>,
}

layer_methods!(PyMaxLut {
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        name=None,
        N=6,
        connection="serial",
        binarize=true,
        binarize_input=false,
        seed=1,
        bin_dtype=None,
        real_dtype=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        N: usize,
        connection: &str,
        binarize: bool,
        binarize_input: bool,
        seed: u64,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = MaxLut::new(output_shape)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_binarize(binarize)
            .with_binarize_input(binarize_input)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 接続先の設定
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///     input_node (int): 接続する入力ノード番号（入力シェイプを平坦にした番号）
    fn set_node_connection_index(
        &self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> PyResult<()> {
        self.inner
            .lock()
            .set_connection_index(output_node, input_index, input_node)
            .map_err(convert_error)
    }

    /// 接続リスト設定
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで設定する。ノード番号は入出力のシェイプを
    /// 平坦にした番号である。
    ///
    /// Args:
    ///     connection_list (List[List[int]]): `[出力ノード][入力]` の入力ノード番号
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let n = lut_info(self.boxed().as_ref())?.n;
        if connection_list.len() != self.get_output_node_size()
            || connection_list.iter().any(|row| row.len() != n)
        {
            return Err(PyValueError::new_err("connection list: wrong size"));
        }
        let mut layer = self.inner.lock();
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                layer.set_connection_index(node, i, index).map_err(convert_error)?;
            }
        }
        Ok(())
    }

    /// 接続先の取得
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///
    /// Returns:
    ///     int: 接続している入力ノード番号（入力シェイプを平坦にした番号）
    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// 接続リスト取得
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで返す。入出力のシェイプにかかわらず、
    /// ノード番号は平坦にした番号である。
    ///
    /// Returns:
    ///     List[List[int]]: `[出力ノード][入力]` の入力ノード番号
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// LUT テーブルのリスト取得
    ///
    /// 各出力ノードの 2 値テーブルを返す。パターン番号のビット `j` が入力 `j` の値に
    /// あたる。
    ///
    /// Returns:
    ///     List[List[bool]]: `[出力ノード][パターン]` の出力
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    /// ノードの入力数（LUT の入力数 `N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: 入力数
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(lut_info(self.boxed().as_ref())?.n)
    }

    /// ノードの LUT テーブルの大きさ（`2**N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: テーブルの大きさ
    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// LUT テーブルの値の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///     bitpos (int): 入力パターン（ビット `j` が入力 `j` の値）
    ///
    /// Returns:
    ///     bool: そのパターンでの出力
    fn get_lut_table(&self, node: usize, bitpos: usize) -> PyResult<bool> {
        let lut = lut_info(self.boxed().as_ref())?;
        if node >= lut.output_node_size() || bitpos >= lut.table_size() {
            return Err(PyValueError::new_err("LUT node or pattern out of range"));
        }
        Ok(lut.table[node * lut.table_size() + bitpos])
    }
});

/// 畳み込みの im2col
///
/// `[c, h, w]` のフレームを、出力画素ごとに 1 フレームの `[c, fh, fw]`（フィルタの窓）に
/// 展開する。`Convolution2d` の前半にあたる。BinaryBrain4 と違い、`border_value` が働く。
///
/// Args:
///     filter_size (Tuple[int, int]): フィルタの大きさ `(高さ, 幅)`
///     stride (Tuple[int, int]): ストライド `(縦, 横)`
///     padding (str): `'valid'`（窓が画像に収まる範囲だけ出力）か `'same'`（出力は `ceil(入力 / stride)`）
///     border_mode (str): 画像の外の読み方。`'reflect_101'`、`'reflect'`、`'replicate'`、`'wrap'`、`'constant'`
///     border_value (float): `'constant'` のときの画像の外の値
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "ConvolutionIm2Col")]
pub struct PyConvolutionIm2Col {
    inner: Shared<ConvolutionIm2Col>,
}

layer_methods!(PyConvolutionIm2Col {
    #[new]
    #[pyo3(signature = (
        filter_size=(1, 1),
        stride=(1, 1),
        *,
        padding="valid",
        border_mode="reflect_101",
        border_value=0.0,
        input_shape=None,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        filter_size: (usize, usize),
        stride: (usize, usize),
        padding: &str,
        border_mode: &str,
        border_value: f32,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = ConvolutionIm2Col::new(filter_size.0, filter_size.1, stride.0, stride.1)
            .and_then(|layer| {
                layer.with_padding(padding, BorderMode::from_name(border_mode), border_value)
            })
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// フィルタの大きさの取得
    ///
    /// Returns:
    ///     List[int]: `[高さ, 幅]`
    fn get_filter_size(&self) -> Vec<usize> {
        let (h, w) = self.inner.lock().filter_size();
        vec![h, w]
    }

    /// ストライドの取得
    ///
    /// Returns:
    ///     List[int]: `[縦, 横]`
    fn get_stride(&self) -> Vec<usize> {
        let (y, x) = self.inner.lock().stride();
        vec![y, x]
    }

    /// パディングの取得
    ///
    /// Returns:
    ///     str: `'valid'` か `'same'`
    fn get_padding(&self) -> &'static str {
        self.inner.lock().padding()
    }

    /// 画像の外の読み方の取得
    ///
    /// Returns:
    ///     str: `'reflect_101'`、`'reflect'`、`'replicate'`、`'wrap'`、`'constant'` のいずれか
    fn get_border_mode(&self) -> &'static str {
        self.inner.lock().border_mode().name()
    }

    /// `'constant'` のときの画像の外の値の取得
    ///
    /// Returns:
    ///     float: 値
    fn get_border_value(&self) -> f32 {
        self.inner.lock().border_value()
    }
});

/// 畳み込みの col2im
///
/// 出力画素ごとの 1 フレームを、`output_size` の画像 1 フレーム `[c, h, w]` にまとめる。
/// `ConvolutionIm2Col` の逆で、`Convolution2d` の後半にあたる。
///
/// Args:
///     output_size (Tuple[int, int]): 画像の大きさ `(高さ, 幅)`
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "ConvolutionCol2Im")]
pub struct PyConvolutionCol2Im {
    inner: Shared<ConvolutionCol2Im>,
}

layer_methods!(PyConvolutionCol2Im {
    #[new]
    #[pyo3(signature = (output_size=(1, 1), *, input_shape=None, name=None, fw_dtype=None, bw_dtype=None))]
    fn new(
        output_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = ConvolutionCol2Im::new(output_size.0, output_size.1)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 画像の大きさの設定
    ///
    /// Args:
    ///     output_size (Tuple[int, int]): 画像の大きさ `(高さ, 幅)`
    fn set_output_size(&self, output_size: (usize, usize)) -> PyResult<()> {
        self.inner
            .lock()
            .set_output_size(output_size.0, output_size.1)
            .map_err(convert_error)
    }
});

/// 最大値プーリング
///
/// 重なりのない窓ごとに最大値をとる（0/1 なら OR）。出力の大きさは切り上げる。
///
/// backward は、FP32 型（既定）では窓内で最初の最大値に勾配を渡す。`fw_dtype=DType.BIT` では
/// BinaryBrain4 と同じく窓内で最初の 1 に渡し、全部 0 の窓では勾配を捨てる。
///
/// Args:
///     filter_size (Tuple[int, int]): 窓の大きさ `(高さ, 幅)`
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "MaxPooling")]
pub struct PyMaxPooling {
    inner: Shared<MaxPooling>,
}

layer_methods!(PyMaxPooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, input_shape=None, fw_dtype=None, bw_dtype=None, name=None))]
    fn new(
        filter_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let binary = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = MaxPooling::new(filter_size.0, filter_size.1)
            .map_err(convert_error)?
            .with_binary(binary);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 確率的最大値プーリング
///
/// 重なりのない窓ごとに、確率の OR `y = 1 - Π(1 - x)` をとる。出力の大きさは切り上げる。
/// backward は `dy * Π_{j≠i}(1 - x_j)`。FP32 のみ。
///
/// Args:
///     filter_size (Tuple[int, int]): 窓の大きさ `(高さ, 幅)`
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`（`DType.FP32` のみ）
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "StochasticMaxPooling")]
pub struct PyStochasticMaxPooling {
    inner: Shared<StochasticMaxPooling>,
}

layer_methods!(PyStochasticMaxPooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, input_shape=None, name=None, fw_dtype=None, bw_dtype=None))]
    fn new(
        filter_size: (usize, usize),
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if binary_dtype_arg(fw_dtype)? == Some(true) {
            return Err(PyValueError::new_err("StochasticMaxPooling supports fw_dtype=DType.FP32 only"));
        }
        real_dtype_arg(bw_dtype)?;
        let layer =
            StochasticMaxPooling::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 多重化された出力の折り返し
///
/// 出力より多いノードを、出力ノード数ごとに折り返して平均する
/// （`y[o] = Σ_i x[o + i·出力ノード数] / 倍率`）。ノードを多めに作って平均する
/// ネットワークの出力段に使う。
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ（`integration_size` が 0 のとき使う）
///     integration_size (int): 平均する数。0 より大きいと、出力シェイプは入力の
///         `shape[0]` をこの数で割ったものになる
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     bin_dtype (DType): 入力の型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 出力の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "Reduce")]
pub struct PyReduce {
    inner: Shared<Reduce>,
}

layer_methods!(PyReduce {
    #[new]
    #[pyo3(signature = (output_shape=None, integration_size=0, *, input_shape=None, name=None, bin_dtype=None, real_dtype=None))]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        integration_size: usize,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = Reduce::new(output_shape, integration_size).with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 量子化付きの Depthwise 全結合
///
/// 入力と出力のノードを `depth` 個のグループに分け、グループごとに全結合
/// `y = bQ + WQ·xQ` を計算する。`WQ`・`bQ` は `weight_bits` ビット、`xQ` は `input_bits`
/// ビットに符号付き量子化する（`clamp` のあと `floor(v / scale + 0.5)·scale`）。
/// backward は量子化をそのまま通す。
///
/// `depth` は `depth_size`、`input_point_size`、`output_shape[0]` の順に決まる。
///
/// コマンド: `quantize`
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     input_point_size (int): グループごとの入力点数
///     depth_size (int): グループ数
///     quantize (bool): 量子化を有効にするか
///     weight_bits (int): 重みの量子化ビット数（0 で量子化しない）
///     output_bits (int): 出力の量子化ビット数（BinaryBrain4 と同じく保存するだけで使わない）
///     input_bits (int): 入力の量子化ビット数（0 で量子化しない）
///     weight_scale (float): 重みの量子化の刻み（0 以下ならビット数から決める）
///     output_scale (float): 出力の量子化の刻み
///     input_scale (float): 入力の量子化の刻み（0 以下ならビット数から決める）
///     initialize_std (float): 重みの初期値の標準偏差
///     initializer (str): 初期化方法。`''`（既定。`±sqrt(1/入力数)` の一様分布）、`'normal'`、`'uniform'`、`'he'`、`'xavier'`
///     seed (int): 重みの初期値の乱数シード
///     name (str): インスタンス名
///     dtype (DType): 型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "DepthwiseDenseAffineQuantize")]
pub struct PyDepthwiseDenseAffineQuantize {
    inner: Shared<DepthwiseDenseAffineQuantize>,
}

/// `values` as a numpy array of `shape` (the shape of an uninitialized
/// layer is replaced by a flat one).
fn to_numpy_shaped<'py>(
    py: Python<'py>,
    values: &[f32],
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let array = to_numpy_2d(py, values, values.len().max(1))?;
    if shape.iter().product::<usize>() == values.len() && !values.is_empty() {
        array.call_method1("reshape", (shape,))
    } else {
        array.call_method1("reshape", (-1,))
    }
}

layer_methods!(PyDepthwiseDenseAffineQuantize {
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        input_point_size=0,
        depth_size=0,
        quantize=true,
        weight_bits=8,
        output_bits=16,
        input_bits=0,
        weight_scale=1.0 / 256.0,
        output_scale=1.0 / 256.0,
        input_scale=1.0 / 256.0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        input_point_size: usize,
        depth_size: usize,
        quantize: bool,
        weight_bits: i32,
        output_bits: i32,
        input_bits: i32,
        weight_scale: f32,
        output_scale: f32,
        input_scale: f32,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = DepthwiseDenseAffineQuantize::new(DepthwiseDenseAffineQuantizeConfig {
            output_shape,
            input_point_size,
            depth_size,
            quantize,
            weight_bits,
            output_bits,
            input_bits,
            weight_scale,
            output_scale,
            input_scale,
            initialize_std,
            initializer: initializer.to_string(),
            seed,
        })
        .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重みの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数, 入力点数)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// バイアスの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数)` のバイアスのコピー
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.bias().map_err(convert_error)?, vec![d, o])
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数, 入力点数)` の勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.0, vec![d, o, i])
    }

    /// バイアスの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数)` の勾配のコピー
    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.1, vec![d, o])
    }

    /// 量子化した重みの取得（量子化しないときは重みそのもの）
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数, 入力点数)` の重み
    #[allow(non_snake_case)]
    fn WQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.quantized_weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// 量子化したバイアスの取得（重みと同じビット数）
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数)` のバイアス
    #[allow(non_snake_case)]
    fn bQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.quantized_bias().map_err(convert_error)?, vec![d, o])
    }

    /// 重みとバイアスの設定（BinaryBrain5 の拡張）
    ///
    /// Args:
    ///     W (numpy.ndarray): `(depth, 出力点数, 入力点数)` の重み
    ///     b (numpy.ndarray): `(depth, 出力点数)` のバイアス
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let w = from_numpy_f32(W)?;
        let b = from_numpy_f32(b)?;
        self.inner.lock().set_parameters(&w, &b).map_err(convert_error)
    }
});

/// Depthwise 全結合
///
/// 入力と出力のノードを `depth` 個のグループに分け、グループごとに全結合 `y = b + W·x` を
/// 計算する（量子化しない `DepthwiseDenseAffineQuantize`）。
///
/// `depth` は `depth_size`、`input_point_size`、`output_shape[0]` の順に決まる。
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     input_point_size (int): グループごとの入力点数
///     depth_size (int): グループ数
///     initialize_std (float): 重みの初期値の標準偏差
///     initializer (str): 初期化方法。`''`（既定。`±sqrt(1/入力数)` の一様分布）、`'normal'`、`'uniform'`、`'he'`、`'xavier'`
///     seed (int): 重みの初期値の乱数シード
///     name (str): インスタンス名
///     dtype (DType): 型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "DepthwiseDenseAffine")]
pub struct PyDepthwiseDenseAffine {
    inner: Shared<DepthwiseDenseAffineQuantize>,
}

layer_methods!(PyDepthwiseDenseAffine {
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        input_point_size=0,
        depth_size=0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        input_point_size: usize,
        depth_size: usize,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer =
            DepthwiseDenseAffineQuantize::new_plain(DepthwiseDenseAffineQuantizeConfig {
                output_shape,
                input_point_size,
                depth_size,
                initialize_std,
                initializer: initializer.to_string(),
                seed,
                ..DepthwiseDenseAffineQuantizeConfig::default()
            })
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重みの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数, 入力点数)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.weights().map_err(convert_error)?, vec![d, o, i])
    }

    /// バイアスの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数)` のバイアスのコピー
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.bias().map_err(convert_error)?, vec![d, o])
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数, 入力点数)` の勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, i) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.0, vec![d, o, i])
    }

    /// バイアスの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(depth, 出力点数)` の勾配のコピー
    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (d, o, _) = layer.dims();
        to_numpy_shaped(py, &layer.gradients().map_err(convert_error)?.1, vec![d, o])
    }

    /// 重みとバイアスの設定（BinaryBrain5 の拡張）
    ///
    /// Args:
    ///     W (numpy.ndarray): `(depth, 出力点数, 入力点数)` の重み
    ///     b (numpy.ndarray): `(depth, 出力点数)` のバイアス
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let w = from_numpy_f32(W)?;
        let b = from_numpy_f32(b)?;
        self.inner.lock().set_parameters(&w, &b).map_err(convert_error)
    }
});

/// 実数から 2 値への変換（バイナリ変調）
///
/// 実数値を 2 値に変換する。フレーム方向に変調すると、フレーム数（ミニバッチの大きさ）が
/// `frame_modulation_size` 倍になる。
///
/// 入力を `[input_range_lo, input_range_hi]` から `[0, 1]` に写した値 `x` について、
/// `M = frame_modulation_size` としたフレーム `f` の出力は `x > (f + 0.5) / M` である。
/// `depth_modulation_size = D` では、入力チャネル `c` を `c·D + d` の `D` チャネルに広げ、
/// 先に `(x - d/D)·D` で変調する。
///
/// backward は、変調した全フレーム・チャネルの勾配の和を返す。
///
/// BinaryBrain4 の `value_generator`（乱数の閾値）と `framewise` には対応していない
/// （指定するとエラーになる）。
///
/// Args:
///     frame_modulation_size (int): フレーム方向の変調数（フレーム数が増える）
///     depth_modulation_size (int): チャネル方向の変調数（チャネル数が増える）
///     value_generator: 未対応（None のみ）
///     framewise (bool): 未対応（False のみ）
///     input_range_lo (float): 入力の範囲の下限
///     input_range_hi (float): 入力の範囲の上限
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     bin_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 入力の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "RealToBinary")]
pub struct PyRealToBinary {
    inner: Shared<RealToBinary>,
}

layer_methods!(PyRealToBinary {
    #[new]
    #[pyo3(signature = (
        frame_modulation_size=1,
        *,
        depth_modulation_size=1,
        value_generator=None,
        framewise=false,
        input_range_lo=0.0,
        input_range_hi=1.0,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        frame_modulation_size: usize,
        depth_modulation_size: usize,
        value_generator: Option<&Bound<'_, PyAny>>,
        framewise: bool,
        input_range_lo: f32,
        input_range_hi: f32,
        input_shape: Option<Vec<usize>>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        if value_generator.is_some_and(|v| !v.is_none()) || framewise {
            return Err(PyValueError::new_err(
                "RealToBinary: value_generator and framewise are not supported \
                 (BinaryBrain5 uses the BinaryBrain4 default thresholds)",
            ));
        }
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = RealToBinary::new(frame_modulation_size)
            .and_then(|layer| layer.with_depth_modulation_size(depth_modulation_size))
            .and_then(|layer| layer.with_input_range(input_range_lo, input_range_hi))
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 2 値から実数への変換（積分）
///
/// フレーム方向に変調されたデータを平均して、実数に戻す。フレーム数は
/// `1 / frame_integration_size` になる。
///
/// `depth_integration_size = D`（出力シェイプは入力の `shape[0] / D`）か `output_shape` を
/// 指定すると、出力ノード `o` には入力ノード `o + k·出力ノード数` もまとめて平均する。
///
/// backward は、平均した数で割った `dy` を各入力に返す。
///
/// Args:
///     frame_integration_size (int): フレーム方向の積分数
///     depth_integration_size (int): チャネル方向の積分数
///     output_shape (List[int]): 出力のシェイプ（省略すると `depth_integration_size` から決める）
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     bin_dtype (DType): 入力の型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 出力の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "BinaryToReal")]
pub struct PyBinaryToReal {
    inner: Shared<BinaryToReal>,
}

layer_methods!(PyBinaryToReal {
    #[new]
    #[pyo3(signature = (
        frame_integration_size=1,
        *,
        depth_integration_size=1,
        output_shape=None,
        input_shape=None,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        frame_integration_size: usize,
        depth_integration_size: usize,
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => Vec::new(),
        };
        let layer = BinaryToReal::new(frame_integration_size)
            .map_err(convert_error)?
            .with_depth_integration(depth_integration_size, output_shape)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 2 次元畳み込み
///
/// `sub_layer` を、`filter_size` の窓ごとに適用する。`sub_layer` には任意の層や
/// ネットワークを使える（`DifferentiableLut` でも `DenseAffine` でもよい）。層のリストは
/// `Sequential` にまとめる。
///
/// 内部では im2col（`ConvolutionIm2Col`）、`sub_layer`、col2im（`ConvolutionCol2Im`）の順に
/// 計算する。`'same'` の窓の起点は `(filter_size - 1) / 2` だけ左上にずらす。画像の外は
/// `border_mode` で読み、その位置には勾配を返さない。
///
/// Args:
///     sub_layer (Model): 窓ごとに適用する層（またはそのリスト）。入力シェイプは
///         `[c, fh, fw]` になる
///     filter_size (Tuple[int, int]): フィルタの大きさ `(高さ, 幅)`
///     stride (Tuple[int, int]): ストライド `(縦, 横)`
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     padding (str): `'valid'`（窓が画像に収まる範囲だけ出力）か `'same'`（出力は `ceil(入力 / stride)`）
///     border_mode (str): 画像の外の読み方。`'reflect_101'`、`'reflect'`、`'replicate'`、`'wrap'`、`'constant'`
///     border_value (float): `'constant'` のときの画像の外の値
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "Convolution2d")]
pub struct PyConvolution2d {
    inner: Shared<Convolution2d>,
    /// The Python sub-layer object (`get_sub_layer`).
    sub_layer: Py<PyAny>,
}

layer_methods!(PyConvolution2d {
    #[new]
    #[pyo3(signature = (
        sub_layer,
        filter_size=(1, 1),
        stride=(1, 1),
        *,
        input_shape=None,
        padding="valid",
        border_mode="reflect_101",
        border_value=0.0,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sub_layer: &Bound<'_, PyAny>,
        filter_size: (usize, usize),
        stride: (usize, usize),
        input_shape: Option<Vec<usize>>,
        padding: &str,
        border_mode: &str,
        border_value: f32,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        // A list becomes a `Sequential` (as BinaryBrain4).
        let sub_layer = if sub_layer.cast::<PyList>().is_ok() {
            Bound::new(sub_layer.py(), PySequential::new_filled(Some(sub_layer))?)?.into_any()
        } else {
            sub_layer.clone()
        };
        let sub = extract_layer(&sub_layer)?;
        let conv =
            Convolution2d::with_stride(sub, filter_size.0, filter_size.1, stride.0, stride.1)
                .map_err(convert_error)?
                .with_bit_dtype(bit)
                .with_padding(padding, BorderMode::from_name(border_mode), border_value)
                .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(conv), name.as_deref()), input_shape)?,
            sub_layer: sub_layer.unbind(),
        })
    }

    /// 窓ごとに適用する層の取得
    ///
    /// Returns:
    ///     Model: `sub_layer`
    fn get_sub_layer(&self, py: Python<'_>) -> Py<PyAny> {
        self.sub_layer.clone_ref(py)
    }

    /// 内部のモデルのリスト取得
    ///
    /// BinaryBrain4 は内部の im2col / col2im の層も返すが、BinaryBrain5 では
    /// `sub_layer` だけを返す。
    ///
    /// Returns:
    ///     List[Model]: `[sub_layer]`
    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        vec![self.sub_layer.clone_ref(py)]
    }
});

/// 逐次実行モデル
///
/// 層のリストを順に `forward` し、逆順に `backward` する。`net[i]` で層を取り出せ、
/// `for layer in net` で順にたどれる。Python でサブクラスを作るときは
/// `super().__init__([...])` を呼ぶ。
///
/// Args:
///     model_list (List[Model]): 層のリスト
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Sequential", subclass)]
pub struct PySequential {
    inner: Shared<Sequential>,
    /// The Python layer objects, for indexing (`net[1]`).
    children: std::sync::Mutex<Vec<Py<PyAny>>>,
}

impl PySequential {
    /// A `Sequential` of `layers`.
    fn new_filled(layers: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let sequential = Self {
            inner: Shared::new(Sequential::new()),
            children: std::sync::Mutex::new(Vec::new()),
        };
        sequential.fill(layers, None)?;
        Ok(sequential)
    }

    fn fill(&self, layers: Option<&Bound<'_, PyAny>>, name: Option<&str>) -> PyResult<()> {
        let mut sequential = Sequential::new();
        let mut children = Vec::new();
        if let Some(layers) = layers.filter(|layers| !layers.is_none()) {
            for item in layers.try_iter()? {
                let item = item?;
                sequential.push(extract_layer(&item)?);
                children.push(item.unbind());
            }
        }
        *self.inner.lock() = sequential;
        *self.children.lock().unwrap_or_else(|e| e.into_inner()) = children;
        if let Some(name) = name {
            self.inner.set_name(name);
        }
        Ok(())
    }
}

// Written out (not `layer_methods!`): PyO3 cannot generate the `__init__`
// slot inside a `macro_rules!` expansion.
impl LayerHandle for PySequential {
    fn boxed(&self) -> Box<dyn Layer> {
        Box::new(self.inner.clone())
    }
}

#[pymethods]
impl PySequential {
    /// 入力シェイプ設定
    ///
    /// モデルの生成時に入力のシェイプを決める必要はなく、ネットワークを組んだ後に
    /// `set_input_shape` を呼ぶと、各層に形状が順に伝わる。パラメータの大きさや結線は
    /// ここで決まるので、ネットワークを組んだ後に一度だけ呼び出すことを想定している。
    ///
    /// Args:
    ///     shape (List[int]): 入力シェイプ
    ///
    /// Returns:
    ///     List[int]: 出力シェイプ
    fn set_input_shape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let shape = shape_arg(shape)?;
        Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)
    }

    /// 入力シェイプ取得
    ///
    /// Returns:
    ///     List[int]: 入力シェイプ
    fn get_input_shape(&self) -> Vec<usize> {
        Layer::input_shape(&self.inner)
    }

    /// 出力シェイプ取得
    ///
    /// Returns:
    ///     List[int]: 出力シェイプ
    fn get_output_shape(&self) -> Vec<usize> {
        Layer::output_shape(&self.inner)
    }

    /// モデル情報取得
    ///
    /// モデルの構成と形状を表示用の文字列で返す。
    ///
    /// Args:
    ///     depth (int): 表示する入れ子の深さ（0 で制限なし）
    ///     columns (int): 表示の幅
    ///     nest (int): 字下げの段数
    ///
    /// Returns:
    ///     str: モデル情報
    #[pyo3(signature = (depth=0, *, columns=70, nest=0))]
    fn get_info(&self, depth: usize, columns: usize, nest: usize) -> String {
        crate::layers::info_string(&self.inner, depth, columns, nest)
    }

    /// Forward
    ///
    /// 学習と推論の順伝搬を行う。`train=True` では学習用に、`backward` で使うデータを
    /// 保持する（Batch Normalization はミニバッチの統計を使う）。`train=False` では推論として
    /// 計算する。
    ///
    /// Args:
    ///     x (FrameBuffer): 入力データ
    ///     train (bool): True で学習、False で推論
    ///
    /// Returns:
    ///     FrameBuffer: 出力データ
    #[pyo3(signature = (x, train=true))]
    fn forward(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
        let mut layer = self.inner.clone();
        run_forward(py, &mut layer, x, train)
    }

    /// Backward
    ///
    /// 直前の `forward` の結果に対する勾配を計算しながら逆伝搬する。必ず `forward`
    /// （`train=True`）と対で呼び出す。パラメータの勾配は加算で蓄積され、最適化の
    /// `update` で消去される。
    ///
    /// Args:
    ///     dy (FrameBuffer): 出力の勾配
    ///
    /// Returns:
    ///     FrameBuffer: 入力の勾配
    fn backward(&self, py: Python<'_>, dy: &PyFrameBuffer) -> PyResult<PyFrameBuffer> {
        let mut layer = self.inner.clone();
        run_backward(py, &mut layer, dy)
    }

    /// パラメータ変数取得
    ///
    /// 学習対象のパラメータを `Variables` として返す。主に最適化
    /// （`Optimizer.set_variables`）に渡すためのもの。
    ///
    /// Returns:
    ///     Variables: パラメータ変数
    fn get_parameters(&self) -> PyVariables {
        PyVariables {
            model: std::sync::Mutex::new(Some(self.boxed())),
        }
    }

    /// 勾配変数取得
    ///
    /// `get_parameters` と対になる勾配を `Variables` として返す。主に最適化
    /// （`Optimizer.set_variables`）に渡すためのもの。
    ///
    /// Returns:
    ///     Variables: 勾配変数
    fn get_gradients(&self) -> PyVariables {
        self.get_parameters()
    }

    /// `forward` と同じ。
    #[pyo3(signature = (x, train=true))]
    fn __call__(&self, py: Python<'_>, x: &PyFrameBuffer, train: bool) -> PyResult<PyFrameBuffer> {
        self.forward(py, x, train)
    }

    /// コマンドの送信
    ///
    /// コマンド文字列で層の設定を変える（例: `"binary false"`、`"parameter_lock true"`、
    /// `"switch_model lut"`）。`Sequential` などのコンテナは、持っている層に再帰的に
    /// コマンドを伝えるので、複数の層をまとめて設定できる。コマンドの一覧は
    /// 「層」のページにある。
    ///
    /// Args:
    ///     command (str): コマンド文字列
    ///     send_to (str): 送信先。層の名前（クラス名）かインスタンス名。`"all"` で全層
    #[pyo3(signature = (command, send_to="all"))]
    fn send_command(&self, command: &str, send_to: &str) {
        let mut layer = self.inner.clone();
        crate::layers::send_command(&mut layer, command, send_to);
    }

    /// インスタンス名の設定
    ///
    /// インスタンス名は、表示や保存時のファイル名に使われる。
    ///
    /// Args:
    ///     name (str): インスタンス名
    fn set_name(&self, name: &str) {
        self.inner.set_name(name);
    }

    /// インスタンス名の取得
    ///
    /// 名前が設定されていない場合はモデル名（クラス名）を返す。
    ///
    /// Returns:
    ///     str: インスタンス名
    fn get_name(&self) -> String {
        let name = self.inner.get_name();
        if name.is_empty() {
            self.get_model_name()
        } else {
            name
        }
    }

    /// モデル名（クラス名）の取得
    ///
    /// Returns:
    ///     str: モデル名
    fn get_model_name(&self) -> String {
        self.inner.lock().name().to_string()
    }

    /// バイトデータにシリアライズ
    ///
    /// モデルのデータを BinaryBrain4 と同じ形式のバイト列にする。
    ///
    /// Returns:
    ///     bytes: シリアライズしたデータ
    fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = dump_layer(self.boxed().as_ref()).map_err(convert_error)?;
        Ok(PyBytes::new(py, &data))
    }

    /// バイトデータからロード
    ///
    /// `dumps`（または BinaryBrain4）で作ったデータを読み込む。
    ///
    /// Args:
    ///     data (bytes): シリアライズしたデータ
    ///
    /// Returns:
    ///     bytes: 読み込んだオブジェクトの後に続くデータ
    fn loads<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let mut layer = self.boxed();
        let used = load_layer(layer.as_mut(), data).map_err(convert_error)?;
        Ok(PyBytes::new(py, &data[used..]))
    }

    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(model_list=None, *, input_shape=None, name=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let _ = (args, kwargs);
        Ok(Self {
            inner: Shared::new(Sequential::new()),
            children: std::sync::Mutex::new(Vec::new()),
        })
    }

    #[pyo3(signature = (model_list=None, *, input_shape=None, name=None))]
    fn __init__(
        &self,
        model_list: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> Result<(), PyErr> {
        self.fill(model_list, name.as_deref())?;
        if let Some(shape) = input_shape {
            Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?;
        }
        Ok(())
    }

    /// 層の追加
    ///
    /// Args:
    ///     layer (Model): 末尾に加える層
    fn append(&self, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let boxed = extract_layer(layer)?;
        self.inner.lock().push(boxed);
        self.children
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(layer.clone().unbind());
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.lock().len()
    }

    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<Py<PyAny>> {
        let children = self.children.lock().unwrap_or_else(|e| e.into_inner());
        let len = children.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if !(0..len).contains(&i) {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "index out of range",
            ));
        }
        Ok(children[i as usize].clone_ref(py))
    }

    /// 層のリスト取得
    ///
    /// Returns:
    ///     List[Model]: 層のリスト
    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        let children = self.children.lock().unwrap_or_else(|e| e.into_inner());
        children.iter().map(|c| c.clone_ref(py)).collect()
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::new(py, self.get_model_list(py))?;
        Ok(list.call_method0("__iter__")?.unbind())
    }

    /// 層のリストの置き換え
    ///
    /// Args:
    ///     model_list (List[Model]): 新しい層のリスト
    fn set_model_list(&self, model_list: &Bound<'_, PyAny>) -> PyResult<()> {
        self.fill(Some(model_list), None)
    }

    /// 層の削除
    ///
    /// Args:
    ///     model (Model): 取り除く層（同じオブジェクト）
    fn remove(&self, py: Python<'_>, model: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut list = self.get_model_list(py);
        let index = list
            .iter()
            .position(|m| m.bind(py).is(model))
            .ok_or_else(|| PyValueError::new_err("Sequential.remove: model not in the list"))?;
        list.remove(index);
        self.fill(Some(PyList::new(py, list)?.as_any()), None)
    }

    fn __setitem__(&self, py: Python<'_>, index: isize, model: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut list = self.get_model_list(py);
        let len = list.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if !(0..len).contains(&i) {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "index out of range",
            ));
        }
        list[i as usize] = model.clone().unbind();
        self.fill(Some(PyList::new(py, list)?.as_any()), None)
    }

    /// ファイルに保存
    ///
    /// `dumps` の結果をファイルに書く。
    ///
    /// Args:
    ///     filename (str): ファイル名
    fn dump(&self, filename: std::path::PathBuf) -> PyResult<()> {
        dump_file(self.boxed().as_ref(), &filename)
    }

    /// ファイルからロード
    ///
    /// `dump` で保存したファイルを読み込む。
    ///
    /// Args:
    ///     filename (str): ファイル名
    fn load(&self, filename: std::path::PathBuf) -> PyResult<()> {
        load_file(self.boxed().as_mut(), &filename)
    }

    /// オブジェクト名の取得
    ///
    /// 保存データのヘッダに書かれる名前（例: `DenseAffine_fp32`）を返す。
    ///
    /// Returns:
    ///     str: オブジェクト名
    fn get_object_name(&self) -> PyResult<String> {
        object_name(self.boxed().as_ref())
    }

    /// インスタンス名の設定確認
    ///
    /// Returns:
    ///     bool: インスタンス名が設定されていれば True
    fn is_named(&self) -> bool {
        !self.inner.get_name().is_empty()
    }

    /// `forward` で `backward` のために保持したデータを捨てる。
    fn clear(&self) {
        Layer::clear(&mut self.inner.clone());
    }

    /// モデル情報表示
    ///
    /// `get_info` の結果を表示する。
    ///
    /// Args:
    ///     depth (int): 表示する入れ子の深さ（0 で制限なし）
    #[pyo3(signature = (depth=0))]
    fn print_info(&self, depth: usize) {
        println!("{}", crate::layers::info_string(&self.inner, depth, 70, 0));
    }

    /// 入力ノード数（入力シェイプの要素数）の取得
    ///
    /// Returns:
    ///     int: 入力ノード数
    fn get_input_node_size(&self) -> usize {
        Layer::input_shape(&self.inner).iter().product()
    }

    /// 出力ノード数（出力シェイプの要素数）の取得
    ///
    /// Returns:
    ///     int: 出力ノード数
    fn get_output_node_size(&self) -> usize {
        Layer::output_shape(&self.inner).iter().product()
    }

    fn __str__(&self) -> String {
        crate::layers::info_string(&self.inner, 1, 70, 0)
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }

    /// 複数入力の Forward
    ///
    /// 入力が 1 つの層では、要素 1 個のリストを受け取って `forward` する。
    ///
    /// Args:
    ///     xs (List[FrameBuffer]): 入力データのリスト（要素 1 個）
    ///     train (bool): True で学習、False で推論
    ///
    /// Returns:
    ///     List[FrameBuffer]: 出力データのリスト
    #[pyo3(signature = (xs, train=true))]
    fn forward_multi(
        &self,
        py: Python<'_>,
        xs: Vec<PyRef<'_, PyFrameBuffer>>,
        train: bool,
    ) -> PyResult<Vec<PyFrameBuffer>> {
        let x = single_item(xs, "forward_multi")?;
        Ok(vec![self.forward(py, &x, train)?])
    }

    /// 複数入力の Backward
    ///
    /// 入力が 1 つの層では、要素 1 個のリストを受け取って `backward` する。
    ///
    /// Args:
    ///     dys (List[FrameBuffer]): 出力の勾配のリスト（要素 1 個）
    ///
    /// Returns:
    ///     List[FrameBuffer]: 入力の勾配のリスト
    fn backward_multi(
        &self,
        py: Python<'_>,
        dys: Vec<PyRef<'_, PyFrameBuffer>>,
    ) -> PyResult<Vec<PyFrameBuffer>> {
        let dy = single_item(dys, "backward_multi")?;
        Ok(vec![self.backward(py, &dy)?])
    }

    /// 複数入力の入力シェイプ設定
    ///
    /// 入力が 1 つの層では、要素 1 個のリストを受け取って `set_input_shape` する。
    ///
    /// Args:
    ///     shapes (List[List[int]]): 入力シェイプのリスト（要素 1 個）
    ///
    /// Returns:
    ///     List[List[int]]: 出力シェイプのリスト
    fn set_input_shape_multi(&self, shapes: Vec<Vec<usize>>) -> PyResult<Vec<Vec<usize>>> {
        let shape = single_item(shapes, "set_input_shape_multi")?;
        Ok(vec![
            Layer::set_input_shape(&mut self.inner.clone(), &shape).map_err(convert_error)?,
        ])
    }
}

/// モデルの切り替え
///
/// 名前を付けた複数のモデルのうち、1 つを選んで実行する。全モデルの出力シェイプは
/// 一致している必要がある。例えば、2 値化した全結合層で学習してから同じ形の LUT 層に
/// 蒸留する、といった使い方をする。
///
/// `switch_model(name)` か `send_command("switch_model name")` で切り替える。
/// `get_parameters()` は、`Optimizer.update()` の時点で選ばれているモデルのパラメータを
/// 返す。`net["name"]` でモデルを取り出せる。
///
/// Args:
///     model_dict (Dict[str, Model]): 名前とモデルの辞書
///     init_model_name (str): 最初に選ぶモデルの名前
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Switcher")]
pub struct PySwitcher {
    inner: Shared<Switcher>,
    /// The Python model objects by name.
    models: std::sync::Mutex<Vec<(String, Py<PyAny>)>>,
}

layer_methods!(PySwitcher {
    #[new]
    #[pyo3(signature = (model_dict=None, init_model_name=None, *, input_shape=None, name=None))]
    fn new(
        model_dict: Option<&Bound<'_, PyDict>>,
        init_model_name: Option<String>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let mut switcher = Switcher::new();
        let mut models = Vec::new();
        if let Some(dict) = model_dict {
            for (key, value) in dict.iter() {
                let key: String = key.extract()?;
                switcher.insert(&key, extract_layer(&value)?);
                models.push((key, value.unbind()));
            }
        }
        if let Some(model) = init_model_name {
            switcher.switch_model(&model);
        }
        Ok(Self {
            inner: with_input_shape(named(Shared::new(switcher), name.as_deref()), input_shape)?,
            models: std::sync::Mutex::new(models),
        })
    }

    /// モデルの切り替え
    ///
    /// Args:
    ///     model_name (str): 選ぶモデルの名前（ないときは何もしない）
    fn switch_model(&self, model_name: &str) {
        self.inner.lock().switch_model(model_name);
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, model)| model.clone_ref(py))
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_string()))
    }

    fn __setitem__(&self, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.lock().insert(&key, extract_layer(value)?);
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        match models.iter_mut().find(|(name, _)| *name == key) {
            Some(entry) => entry.1 = value.clone().unbind(),
            None => models.push((key, value.clone().unbind())),
        }
        Ok(())
    }

    /// モデルのリスト取得
    ///
    /// Returns:
    ///     List[Model]: 登録した順のモデル
    fn get_model_list(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models.iter().map(|(_, model)| model.clone_ref(py)).collect()
    }

    /// 選ばれているモデルの名前の取得
    ///
    /// Returns:
    ///     str: モデルの名前（選ばれていなければ None）
    fn get_current_model_name(&self) -> Option<String> {
        self.inner.lock().current_model_name().map(str::to_string)
    }

    /// 選ばれているモデルの取得
    ///
    /// Returns:
    ///     Model: モデル（選ばれていなければ None）
    fn get_current_model(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match self.get_current_model_name() {
            Some(name) => Ok(Some(self.__getitem__(py, &name)?)),
            None => Ok(None),
        }
    }
});

/// 2 値 LUT モデル（推論専用）
///
/// 各ノードが `N` 入力の 2 値テーブルを持つ。FPGA の LUT そのもので、Verilog 出力の
/// 対象になる。通常は `from_sparse_model` で、学習済みの `DifferentiableLut`、
/// `AverageLut`、`MaxLut` から作る。
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     connection (str): 結線方法。`'random'`、`'serial'`、`'depthwise'`、`'pointwise'`
///     seed (int): 結線の乱数シード
///     N (int): LUT の入力数
///     fw_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "BinaryLut")]
pub struct PyBinaryLut {
    inner: Shared<BinaryLut>,
}

layer_methods!(PyBinaryLut {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        connection="random",
        seed=1,
        N=6,
        fw_dtype=None,
        bw_dtype=None,
        name=None,
    ))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        connection: &str,
        seed: u64,
        N: usize,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = BinaryLut::new(shape_arg(output_shape)?)
            .and_then(|layer| layer.with_n(N))
            .map_err(convert_error)?
            .with_connection(Connection::parse(connection).map_err(convert_error)?)
            .with_seed(seed)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// LUT 層の取り込み
    ///
    /// 同じ形状の LUT 層（`DifferentiableLut` など）から、結線と 2 値テーブルを写す。
    ///
    /// Args:
    ///     layer (Model): 取り込む LUT 層
    fn import_layer(&self, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let source = extract_layer(layer)?;
        self.inner
            .lock()
            .import_layer(source.as_ref())
            .map_err(convert_error)
    }

    /// LUT 層からの生成
    ///
    /// LUT 層（`DifferentiableLut`、`AverageLut`、`MaxLut`）と同じ形状・結線・テーブルの
    /// `BinaryLut` を作る。`DifferentiableLut` のテーブルは、推論時の出力（Batch
    /// Normalization と 2 値化を含む）を入力の全パターンについて計算したもの。
    ///
    /// Args:
    ///     layer (Model): 変換元の LUT 層
    ///     fw_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`
    ///
    /// Returns:
    ///     BinaryLut: 変換した層
    #[staticmethod]
    #[pyo3(signature = (layer, *, fw_dtype=None))]
    fn from_sparse_model(
        layer: &Bound<'_, PyAny>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        let source = extract_layer(layer)?;
        let lut = BinaryLut::from_layer(source.as_ref())
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: Shared::new(lut),
        })
    }

    /// 接続先の取得
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///
    /// Returns:
    ///     int: 接続している入力ノード番号（入力シェイプを平坦にした番号）
    fn get_node_connection_index(&self, output_node: usize, input_index: usize) -> usize {
        self.inner.lock().connection_index(output_node, input_index)
    }

    /// 接続リスト取得
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで返す。入出力のシェイプにかかわらず、
    /// ノード番号は平坦にした番号である。
    ///
    /// Returns:
    ///     List[List[int]]: `[出力ノード][入力]` の入力ノード番号
    fn get_connection_list(&self) -> PyResult<Vec<Vec<usize>>> {
        connection_list(self.boxed().as_ref())
    }

    /// LUT テーブルのリスト取得
    ///
    /// 各出力ノードの 2 値テーブルを返す。パターン番号のビット `j` が入力 `j` の値に
    /// あたる。
    ///
    /// Returns:
    ///     List[List[bool]]: `[出力ノード][パターン]` の出力
    fn get_lut_table_list(&self) -> PyResult<Vec<Vec<bool>>> {
        lut_table_list(self.boxed().as_ref())
    }

    /// 接続リスト設定
    ///
    /// 各出力ノードの入力の接続を 2 次元リストで設定する。ノード番号は入出力のシェイプを
    /// 平坦にした番号である。
    ///
    /// Args:
    ///     connection_list (List[List[int]]): `[出力ノード][入力]` の入力ノード番号
    fn set_connection_list(&self, connection_list: Vec<Vec<usize>>) -> PyResult<()> {
        let rows = self.get_output_node_size();
        let inputs = self.get_input_node_size();
        if connection_list.len() != rows {
            return Err(PyValueError::new_err("connection list: wrong number of output nodes"));
        }
        for (node, row) in connection_list.iter().enumerate() {
            if row.len() != self.get_node_connection_size(node)? {
                return Err(PyValueError::new_err("connection list: wrong number of inputs"));
            }
            if let Some(&bad) = row.iter().find(|&&index| index >= inputs) {
                return Err(PyValueError::new_err(format!(
                    "connection list: input node {bad} out of range"
                )));
            }
        }
        for (node, row) in connection_list.iter().enumerate() {
            for (i, &index) in row.iter().enumerate() {
                self.set_node_connection_index(node, i, index)?;
            }
        }
        Ok(())
    }


    /// ノードの入力数（LUT の入力数 `N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: 入力数
    fn get_node_connection_size(&self, _node: usize) -> PyResult<usize> {
        Ok(self.inner.lock().n())
    }

    /// ノードの LUT テーブルの大きさ（`2**N`）の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///
    /// Returns:
    ///     int: テーブルの大きさ
    fn get_lut_table_size(&self, node: usize) -> PyResult<usize> {
        Ok(1 << self.get_node_connection_size(node)?)
    }

    /// 接続先の設定
    ///
    /// Args:
    ///     output_node (int): 出力ノード番号
    ///     input_index (int): そのノードの何番目の入力か
    ///     input_node (int): 接続する入力ノード番号（入力シェイプを平坦にした番号）
    fn set_node_connection_index(
        &self,
        output_node: usize,
        input_index: usize,
        input_node: usize,
    ) -> PyResult<()> {
        self.inner
            .lock()
            .set_connection_index(output_node, input_index, input_node)
            .map_err(convert_error)
    }

    /// LUT テーブルの値の取得
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///     bitpos (int): 入力パターン（ビット `j` が入力 `j` の値）
    ///
    /// Returns:
    ///     bool: そのパターンでの出力
    fn get_lut_table(&self, node: usize, bitpos: usize) -> bool {
        self.inner.lock().lut_value(node, bitpos)
    }

    /// LUT テーブルの値の設定
    ///
    /// Args:
    ///     node (int): 出力ノード番号
    ///     bitpos (int): 入力パターン（ビット `j` が入力 `j` の値）
    ///     value (bool): そのパターンでの出力
    fn set_lut_table(&self, node: usize, bitpos: usize, value: bool) {
        self.inner.lock().set_lut_value(node, bitpos, value);
    }

    /// 出力シェイプ（`get_output_shape` と同じ）
    #[getter(output_shape)]
    fn output_shape_property(&self) -> Vec<usize> {
        self.inner.lock().output_shape().to_vec()
    }

    /// 入力シェイプ（`get_input_shape` と同じ）
    #[getter(input_shape)]
    fn input_shape_property(&self) -> Vec<usize> {
        self.inner.lock().input_shape().to_vec()
    }
});

// ---------------------------------------------------------------------------
// FP32 layers
// ---------------------------------------------------------------------------

/// 全結合層
///
/// `y = W x + b` を計算する。入力ノード数は `set_input_shape`（または最初の
/// `forward`）で決まり、そこで重みを初期化する。
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     initialize_std (float): 重みの初期値の標準偏差（`'normal'`、`'uniform'` で使う）
///     initializer (str): 初期化方法。`''`（既定。`±sqrt(1/入力数)` の一様分布）、`'normal'`、`'uniform'`、`'he'`、`'xavier'`
///     seed (int): 重みの初期値の乱数シード
///     name (str): インスタンス名
///     dtype (DType): 型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "DenseAffine")]
pub struct PyDenseAffine {
    inner: Shared<DenseAffine>,
}

layer_methods!(PyDenseAffine {
    #[new]
    #[pyo3(signature = (
        output_shape,
        *,
        input_shape=None,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: &Bound<'_, PyAny>,
        input_shape: Option<Vec<usize>>,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let layer = DenseAffine::with_output_shape(shape_arg(output_shape)?)
            .map_err(convert_error)?
            .with_initializer(initializer, initialize_std, seed);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重みの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// バイアスの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスのコピー
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().bias().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みの勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (values, _) = layer.gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// バイアスの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスの勾配のコピー
    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (_, values) = self.inner.lock().gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// 重みとバイアスの設定
    ///
    /// Args:
    ///     W (numpy.ndarray): `(出力ノード数, 入力ノード数)` の重み
    ///     b (numpy.ndarray): `(出力ノード数,)` のバイアス
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().set_parameters(w, b).map_err(convert_error)
    }
});

/// 量子化付きの全結合層
///
/// `DenseAffine` の入力を `input_bits`、重みとバイアスを `weight_bits` ビットに符号付き
/// 量子化する（ビット数 0 はその量子化をしない。スケールが 0 以下ならビット数から決める）。
/// backward は量子化をそのまま通す。
///
/// コマンド: `quantize`
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     quantize (bool): 量子化を有効にするか
///     weight_bits (int): 重みの量子化ビット数（0 で量子化しない）
///     output_bits (int): 出力の量子化ビット数（0 で量子化しない）
///     input_bits (int): 入力の量子化ビット数（0 で量子化しない）
///     weight_scale (float): 重みの量子化の刻み（0 以下ならビット数から決める）
///     output_scale (float): 出力の量子化の刻み（0 以下ならビット数から決める）
///     input_scale (float): 入力の量子化の刻み（0 以下ならビット数から決める）
///     initialize_std (float): 重みの初期値の標準偏差
///     initializer (str): 初期化方法。`''`（既定。`±sqrt(1/入力数)` の一様分布）、`'normal'`、`'uniform'`、`'he'`、`'xavier'`
///     seed (int): 重みの初期値の乱数シード
///     name (str): インスタンス名
///     dtype (DType): 型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "DenseAffineQuantize")]
pub struct PyDenseAffineQuantize {
    inner: Shared<DenseAffine>,
}

layer_methods!(PyDenseAffineQuantize {
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        quantize=true,
        weight_bits=8,
        output_bits=16,
        input_bits=0,
        weight_scale=1.0 / 256.0,
        output_scale=1.0 / 256.0,
        input_scale=1.0 / 256.0,
        initialize_std=0.01,
        initializer="",
        seed=1,
        name=None,
        dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        quantize: bool,
        weight_bits: i32,
        output_bits: i32,
        input_bits: i32,
        weight_scale: f32,
        output_scale: f32,
        input_scale: f32,
        initialize_std: f32,
        initializer: &str,
        seed: u64,
        name: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => return Err(PyValueError::new_err("DenseAffineQuantize needs output_shape")),
        };
        let layer = DenseAffine::with_output_shape(output_shape)
            .and_then(|layer| {
                layer
                    .with_initializer(initializer, initialize_std, seed)
                    .with_quantize(DenseQuantize {
                        quantize,
                        weight_bits,
                        output_bits,
                        input_bits,
                        weight_scale,
                        output_scale,
                        input_scale,
                    })
            })
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重みの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// バイアスの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスのコピー
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().bias().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みの勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (values, _) = layer.gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// バイアスの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスの勾配のコピー
    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (_, values) = self.inner.lock().gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// 量子化した重みの取得（量子化しないときは重みそのもの）
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重み
    #[allow(non_snake_case)]
    fn WQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.quantized_weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.input_size())
    }

    /// 量子化したバイアスの取得（重みと同じビット数）
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアス
    #[allow(non_snake_case)]
    fn bQ<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().quantized_bias().map_err(convert_error)?;
        to_numpy_2d(py, &values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
    }

    /// 重みとバイアスの設定
    ///
    /// Args:
    ///     W (numpy.ndarray): `(出力ノード数, 入力ノード数)` の重み
    ///     b (numpy.ndarray): `(出力ノード数,)` のバイアス
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().set_parameters(w, b).map_err(convert_error)
    }
});

/// 2 値出力の全結合層
///
/// `DenseAffine`、`BatchNormalization`（`batch_norm`）、`Binarize`（`activation`）を
/// まとめた層。LUT 層へ蒸留する前の、2 値化した全結合ネットワークに使う。
///
/// コマンド: `batch_norm`、`activation`、`memory_saving`（保存のみ）
///
/// Args:
///     output_shape (List[int]): 出力のシェイプ
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     batch_norm (bool): Batch Normalization を有効にするか
///     activation (bool): 2 値化を有効にするか
///     initialize_std (float): 重みの初期値の標準偏差
///     initializer (str): 初期化方法。`''`（既定。`±sqrt(1/入力数)` の一様分布）、`'normal'`、`'uniform'`、`'he'`、`'xavier'`
///     momentum (float): 移動平均の momentum
///     gamma (float): gamma の初期値
///     beta (float): beta の初期値
///     fix_gamma (bool): gamma を学習しない
///     fix_beta (bool): beta を学習しない
///     binary_th (float): 2 値化の閾値
///     binary_low (float): 2 値化の Low の値
///     binary_high (float): 2 値化の High の値
///     hardtanh_min (float): backward の hard-tanh の下限
///     hardtanh_max (float): backward の hard-tanh の上限
///     seed (int): 重みの初期値の乱数シード
///     memory_saving (bool): BinaryBrain4 の設定（保存されるだけで、計算には影響しない）
///     name (str): インスタンス名
///     bin_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`（0/1）
///     real_dtype (DType): 実数の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "BinaryDenseAffine")]
pub struct PyBinaryDenseAffine {
    inner: Shared<BinaryDenseAffine>,
}

layer_methods!(PyBinaryDenseAffine {
    #[new]
    #[pyo3(signature = (
        output_shape=None,
        *,
        input_shape=None,
        batch_norm=true,
        activation=true,
        initialize_std=0.01,
        initializer="",
        momentum=0.9,
        gamma=1.0,
        beta=0.0,
        fix_gamma=false,
        fix_beta=false,
        binary_th=0.0,
        binary_low=-1.0,
        binary_high=1.0,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        seed=1,
        memory_saving=true,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        output_shape: Option<&Bound<'_, PyAny>>,
        input_shape: Option<Vec<usize>>,
        batch_norm: bool,
        activation: bool,
        initialize_std: f32,
        initializer: &str,
        momentum: f32,
        gamma: f32,
        beta: f32,
        fix_gamma: bool,
        fix_beta: bool,
        binary_th: f32,
        binary_low: f32,
        binary_high: f32,
        hardtanh_min: f32,
        hardtanh_max: f32,
        seed: u64,
        memory_saving: bool,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let output_shape = match output_shape {
            Some(shape) => shape_arg(shape)?,
            None => return Err(PyValueError::new_err("BinaryDenseAffine needs output_shape")),
        };
        let affine = DenseAffine::with_output_shape(output_shape)
            .map_err(convert_error)?
            .with_initializer(initializer, initialize_std, seed);
        let norm = BatchNormalization::new()
            .with_momentum(momentum)
            .with_initial(gamma, beta)
            .with_fixed(fix_gamma, fix_beta);
        let mut act = Binarize::new()
            .with_threshold(binary_th)
            .with_levels(binary_low, binary_high)
            .with_hardtanh_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        if bit {
            act = act.with_bit_output();
        }
        let layer = BinaryDenseAffine::new(affine, norm, act, bit)
            .with_batch_norm(batch_norm)
            .with_activation(activation)
            .with_memory_saving(memory_saving);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// 重みの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みのコピー
    #[allow(non_snake_case)]
    fn W<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let values = layer.affine().weights().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.affine().input_size())
    }

    /// バイアスの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスのコピー
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let values = self.inner.lock().affine().bias().map_err(convert_error)?;
        to_numpy_1d(py, &values)
    }

    /// 重みの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数, 入力ノード数)` の重みの勾配のコピー
    #[allow(non_snake_case)]
    fn dW<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let layer = self.inner.lock();
        let (values, _) = layer.affine().gradients().map_err(convert_error)?;
        to_numpy_2d(py, &values, layer.affine().input_size())
    }

    /// バイアスの勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(出力ノード数,)` のバイアスの勾配のコピー
    fn db<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (_, values) = self.inner.lock().affine().gradients().map_err(convert_error)?;
        to_numpy_1d(py, &values)
    }

    /// gammaの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のgammaのコピー
    fn gamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().gamma().map_err(convert_error)?)
    }

    /// betaの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のbetaのコピー
    fn beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().beta().map_err(convert_error)?)
    }

    /// gamma の勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のgamma の勾配のコピー
    fn dgamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().dgamma().map_err(convert_error)?)
    }

    /// beta の勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のbeta の勾配のコピー
    fn dbeta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().dbeta().map_err(convert_error)?)
    }

    /// 直前の学習時 forward のミニバッチ平均の取得（`backward` の後は空）
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の平均のコピー
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().batch_stats().map_err(convert_error)?.0)
    }

    /// 直前の学習時 forward の `1 / sqrt(分散 + ε)` の取得（`backward` の後は空）
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の値のコピー
    fn rstd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().batch_stats().map_err(convert_error)?.1)
    }

    /// 移動平均の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の移動平均のコピー
    fn running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().running_mean().map_err(convert_error)?)
    }

    /// 移動分散の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の移動分散のコピー
    fn running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_norm().running_var().map_err(convert_error)?)
    }

    /// 重みとバイアスの設定
    ///
    /// Args:
    ///     W (numpy.ndarray): `(出力ノード数, 入力ノード数)` の重み
    ///     b (numpy.ndarray): `(出力ノード数,)` のバイアス
    #[allow(non_snake_case)]
    fn set_parameters(&self, W: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<()> {
        let (w, b) = (from_numpy_f32(W)?, from_numpy_f32(b)?);
        self.inner.lock().affine_mut().set_parameters(w, b).map_err(convert_error)
    }
});

macro_rules! simple_layer {
    ($py:ident, $name:literal, $rust:ident, $doc:literal) => {
        #[doc = $doc]
        #[pyclass(module = "binarybrain5", name = $name)]
        pub struct $py {
            inner: Shared<$rust>,
        }

        layer_methods!($py {
            #[new]
            #[pyo3(signature = (*, input_shape=None, name=None, bin_dtype=None, real_dtype=None, dtype=None))]
            fn new(
                input_shape: Option<Vec<usize>>,
                name: Option<String>,
                bin_dtype: Option<&Bound<'_, PyAny>>,
                real_dtype: Option<&Bound<'_, PyAny>>,
                dtype: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                if binary_dtype_arg(bin_dtype)?.unwrap_or(false) {
                    return Err(PyValueError::new_err(concat!(
                        $name,
                        ": bin_dtype=BIT is not supported"
                    )));
                }
                real_dtype_arg(real_dtype)?;
                real_dtype_arg(dtype)?;
                Ok(Self {
                    inner: with_input_shape(
                        named(Shared::new($rust::new()), name.as_deref()),
                        input_shape,
                    )?,
                })
            }
        });
    };
}

/// ReLU
///
/// 要素ごとに `y = max(x, 0)` を計算する。BinaryBrain4 と同じく、`bin_dtype=DType.BIT`
/// （または FP32 で `send_command("binary true")`）では `Binarize`（`x > 0`、backward は
/// hard-tanh）になる。
///
/// Args:
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     bin_dtype (DType): `DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 実数の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "ReLU")]
pub struct PyReLU {
    inner: Shared<ReLU>,
}

layer_methods!(PyReLU {
    #[new]
    #[pyo3(signature = (*, input_shape=None, name=None, bin_dtype=None, real_dtype=None))]
    fn new(
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = ReLU::new().with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

simple_layer!(
    PySigmoid,
    "Sigmoid",
    Sigmoid,
    "Sigmoid\n\n要素ごとに `y = 1 / (1 + exp(-x))` を計算する。\n\nArgs:\n    input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）\n    name (str): インスタンス名\n    bin_dtype (DType): `DType.FP32` のみ\n    real_dtype (DType): `DType.FP32` のみ\n    dtype (DType): `DType.FP32` のみ"
);
simple_layer!(
    PySoftmax,
    "Softmax",
    Softmax,
    "Softmax\n\nフレームごとに、全ノードについて Softmax を計算する。\n\nArgs:\n    input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）\n    name (str): インスタンス名\n    bin_dtype (DType): `DType.FP32` のみ\n    real_dtype (DType): `DType.FP32` のみ\n    dtype (DType): `DType.FP32` のみ"
);

/// 平均値プーリング
///
/// 重なりのない窓ごとに平均をとる。出力の大きさは切り上げる。
///
/// Args:
///     filter_size (Tuple[int, int]): 窓の大きさ `(高さ, 幅)`
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "AveragePooling")]
pub struct PyAveragePooling {
    inner: Shared<AveragePooling2d>,
}

layer_methods!(PyAveragePooling {
    #[new]
    #[pyo3(signature = (filter_size=(2, 2), *, name=None))]
    fn new(filter_size: (usize, usize), name: Option<String>) -> PyResult<Self> {
        let layer = AveragePooling2d::new(filter_size.0, filter_size.1).map_err(convert_error)?;
        Ok(Self {
            inner: named(Shared::new(layer), name.as_deref()),
        })
    }
});

/// アップサンプリング
///
/// 各画素を `filter_size` のブロックに広げる。`fill=False` ではブロックの中央だけに
/// 値を置き、ほかは 0 にする。backward はブロックの勾配の和。BIT の入力は BIT で出力する。
///
/// Args:
///     filter_size (Tuple[int, int]): 拡大率 `(縦, 横)`
///     fill (bool): ブロック全体を埋めるか
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "UpSampling")]
pub struct PyUpSampling {
    inner: Shared<UpSampling>,
}

layer_methods!(PyUpSampling {
    #[new]
    #[pyo3(signature = (
        filter_size=(2, 2),
        *,
        fill=true,
        input_shape=None,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    fn new(
        filter_size: (usize, usize),
        fill: bool,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
                let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = UpSampling::new(filter_size.0, filter_size.1)
            .map_err(convert_error)?
            .with_fill(fill)
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// Dropout
///
/// 学習時は、ノードごとに確率 `rate` で 0 にする（ミニバッチの全フレームで同じマスク。
/// BinaryBrain4 と同じ）。推論時は `1 - rate` 倍する（BIT の入力はそのまま）。
/// backward は同じマスクを掛ける。
///
/// Args:
///     rate (float): 0 にする確率
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     seed (int): 乱数シード
///     name (str): インスタンス名
///     fw_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     bw_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "Dropout")]
pub struct PyDropout {
    inner: Shared<Dropout>,
}

layer_methods!(PyDropout {
    #[new]
    #[pyo3(signature = (
        *,
        rate=0.5,
        input_shape=None,
        seed=1,
        name=None,
        fw_dtype=None,
        bw_dtype=None,
    ))]
    fn new(
        rate: f64,
        input_shape: Option<Vec<usize>>,
        seed: u64,
        name: Option<String>,
        fw_dtype: Option<&Bound<'_, PyAny>>,
        bw_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(fw_dtype)?.unwrap_or(false);
        real_dtype_arg(bw_dtype)?;
        let layer = Dropout::new(rate, seed)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// ノードの並べ替え（ShuffleNet 型）
///
/// ノードを `shuffle_unit` 個のグループに分けて交互に並べる
/// （`y[i·unit + j] = x[j·(n/unit) + i]`）。型を問わない。
///
/// Args:
///     shuffle_unit (int): グループの数
///     output_shape (List[int]): 出力のシェイプ（省略すると入力と同じ）
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Shuffle")]
pub struct PyShuffle {
    inner: Shared<Shuffle>,
}

layer_methods!(PyShuffle {
    #[new]
    #[pyo3(signature = (shuffle_unit, *, output_shape=None, input_shape=None, name=None))]
    fn new(
        shuffle_unit: usize,
        output_shape: Option<Vec<usize>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let layer =
            Shuffle::new(shuffle_unit, output_shape.unwrap_or_default()).map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// ビットエンコード
///
/// `[0, 1]` の実数を `(int)(x·(2^bit_size - 1))` の `bit_size` ビットにし、ビット `b` を
/// ノード `b·n + node` に出す（シェイプの先頭が `bit_size` 倍になる）。勾配は 0。
///
/// Args:
///     bit_size (int): ビット数
///     output_shape (List[int]): 出力のシェイプ（省略すると先頭を `bit_size` 倍した入力シェイプ）
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     bin_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 入力の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "BitEncode")]
pub struct PyBitEncode {
    inner: Shared<BitEncode>,
}

layer_methods!(PyBitEncode {
    #[new]
    #[pyo3(signature = (
        bit_size=1,
        *,
        output_shape=None,
        input_shape=None,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        bit_size: usize,
        output_shape: Option<Vec<usize>>,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = BitEncode::new(bit_size, output_shape.unwrap_or_default())
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// ビットエラーの挿入
///
/// 学習時に、2 値を確率 `error_rate` で反転する（`mask_mode=True` では 0 にする）。その
/// 位置の勾配も反転（0 に）する。推論時は何もしない。ビットエラーに強いネットワークを
/// 学習するのに使う。
///
/// Args:
///     error_rate (float): エラーの確率
///     mask_mode (bool): 反転の代わりに 0 にする
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     name (str): インスタンス名
///     bin_dtype (DType): データの型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 勾配の型（`DType.FP32` のみ）
#[pyclass(module = "binarybrain5", name = "InsertBitError")]
pub struct PyInsertBitError {
    inner: Shared<InsertBitError>,
}

layer_methods!(PyInsertBitError {
    #[new]
    #[pyo3(signature = (
        error_rate,
        mask_mode=false,
        *,
        input_shape=None,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        error_rate: f64,
        mask_mode: bool,
        input_shape: Option<Vec<usize>>,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let layer = InsertBitError::new(error_rate, mask_mode)
            .map_err(convert_error)?
            .with_bit_dtype(bit);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// 連結
///
/// 複数の入力を、シェイプの先頭の次元（`[C, H, W]` のチャネル）で連結する。
/// `forward([x0, x1, ...])` に入力のリストを渡し、`backward(dy)` は入力ごとの勾配の
/// リストを返す。
///
/// Args:
///     input_shape (List[List[int]]): 入力のシェイプのリスト（指定すると `set_input_shape_multi` する）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Concatenate")]
pub struct PyConcatenate {
    inner: Shared<Concatenate>,
}

layer_methods!(@base PyConcatenate {
    #[new]
    #[pyo3(signature = (*, input_shape=None, name=None))]
    fn new(input_shape: Option<&Bound<'_, PyAny>>, name: Option<String>) -> PyResult<Self> {
        let layer = Shared::new(Concatenate::new());
        let this = Self {
            inner: named(layer, name.as_deref()),
        };
        if let Some(shape) = input_shape {
            this.set_input_shape_multi(shape)?;
        }
        Ok(this)
    }

    /// 入力シェイプ設定
    ///
    /// `[[c0, h, w], [c1, h, w], ...]` から出力シェイプ `[c0 + c1 + ..., h, w]` を決める。
    ///
    /// Args:
    ///     shapes (List[List[int]]): 入力シェイプのリスト
    ///
    /// Returns:
    ///     List[int]: 出力シェイプ
    fn set_input_shape_multi(&self, shapes: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let shapes: Vec<Vec<usize>> = match shapes.extract::<Vec<Vec<usize>>>() {
            Ok(shapes) => shapes,
            Err(_) => vec![shape_arg(shapes)?],
        };
        self.inner
            .lock()
            .set_input_shape_multi(&shapes)
            .map_err(convert_error)
    }

    /// Forward
    ///
    /// Args:
    ///     x (List[FrameBuffer]): 入力データのリスト
    ///     train (bool): True で学習、False で推論
    ///
    /// Returns:
    ///     FrameBuffer: 連結した出力データ
    #[pyo3(signature = (x, train=true))]
    fn forward(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<PyFrameBuffer> {
        let inputs: Vec<FrameBuffer> = match x.extract::<PyRef<'_, PyFrameBuffer>>() {
            Ok(buffer) => vec![buffer.inner.clone()],
            Err(_) => x
                .try_iter()?
                .map(|item| Ok(item?.extract::<PyRef<'_, PyFrameBuffer>>()?.inner.clone()))
                .collect::<PyResult<_>>()?,
        };
        let layer = self.inner.clone();
        let output = py
            .detach(|| layer.lock().forward_multi(&inputs, train))
            .map_err(convert_error)?;
        Ok(PyFrameBuffer { inner: output })
    }

    /// `forward` と同じで、出力を要素 1 個のリストで返す。
    ///
    /// Args:
    ///     x (List[FrameBuffer]): 入力データのリスト
    ///     train (bool): True で学習、False で推論
    ///
    /// Returns:
    ///     List[FrameBuffer]: 出力データのリスト（要素 1 個）
    #[pyo3(signature = (x, train=true))]
    fn forward_multi(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<Vec<PyFrameBuffer>> {
        Ok(vec![self.forward(py, x, train)?])
    }

    /// Backward
    ///
    /// Args:
    ///     dy (FrameBuffer): 出力の勾配
    ///
    /// Returns:
    ///     List[FrameBuffer]: 入力ごとの勾配のリスト（入力が 1 つなら FrameBuffer）
    fn backward(&self, py: Python<'_>, dy: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let grads = self.backward_multi(py, dy)?;
        if grads.len() == 1 {
            return Ok(grads.into_iter().next().expect("one gradient").into_pyobject(py)?.into_any().unbind());
        }
        Ok(grads.into_pyobject(py)?.into_any().unbind())
    }

    /// Backward（常にリストで返す）
    ///
    /// Args:
    ///     dy (FrameBuffer または List[FrameBuffer]): 出力の勾配
    ///
    /// Returns:
    ///     List[FrameBuffer]: 入力ごとの勾配のリスト
    fn backward_multi(&self, py: Python<'_>, dy: &Bound<'_, PyAny>) -> PyResult<Vec<PyFrameBuffer>> {
        let dy = match dy.extract::<PyRef<'_, PyFrameBuffer>>() {
            Ok(buffer) => buffer.inner.clone(),
            Err(_) => {
                let list: Vec<PyRef<'_, PyFrameBuffer>> = dy.extract()?;
                if list.len() != 1 {
                    return Err(PyValueError::new_err("Concatenate.backward takes one gradient"));
                }
                list[0].inner.clone()
            }
        };
        let layer = self.inner.clone();
        let grads = py
            .detach(|| layer.lock().backward_multi(&dy))
            .map_err(convert_error)?;
        Ok(grads.into_iter().map(|inner| PyFrameBuffer { inner }).collect())
    }

    /// `forward` と同じ。
    #[pyo3(signature = (x, train=true))]
    fn __call__(&self, py: Python<'_>, x: &Bound<'_, PyAny>, train: bool) -> PyResult<PyFrameBuffer> {
        self.forward(py, x, train)
    }
});

/// シェイプの変更
///
/// データはそのままで、ノードのシェイプだけを変える。
///
/// Args:
///     shape (List[int]): 出力のシェイプ
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Reshape")]
pub struct PyReshape {
    inner: Shared<Reshape>,
}

layer_methods!(PyReshape {
    #[new]
    #[pyo3(signature = (shape, *, name=None))]
    fn new(shape: &Bound<'_, PyAny>, name: Option<String>) -> PyResult<Self> {
        let layer = Reshape::new(shape_arg(shape)?).map_err(convert_error)?;
        Ok(Self {
            inner: named(Shared::new(layer), name.as_deref()),
        })
    }
});

/// Batch Normalization
///
/// ノードごとに `y = (x - mean) / sqrt(var + 1e-7) · gamma + beta` を計算する。学習時は
/// ミニバッチの統計を使い、移動平均を `momentum` で更新する。推論時は移動平均を使う。
///
/// Args:
///     momentum (float): 移動平均の momentum
///     gamma (float): gamma の初期値
///     beta (float): beta の初期値
///     fix_gamma (bool): gamma を学習しない
///     fix_beta (bool): beta を学習しない
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     dtype (DType): 型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "BatchNormalization")]
pub struct PyBatchNormalization {
    inner: Shared<BatchNormalization>,
}

fn to_numpy_1d<'py>(py: Python<'py>, values: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    to_numpy_2d(py, values, values.len()).and_then(|a| a.call_method1("reshape", (-1,)))
}

layer_methods!(PyBatchNormalization {
    #[new]
    #[pyo3(signature = (
        *,
        momentum=0.9,
        gamma=1.0,
        beta=0.0,
        fix_gamma=false,
        fix_beta=false,
        input_shape=None,
        dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        momentum: f32,
        gamma: f32,
        beta: f32,
        fix_gamma: bool,
        fix_beta: bool,
        input_shape: Option<Vec<usize>>,
        dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        real_dtype_arg(dtype)?;
        let layer = BatchNormalization::new()
            .with_momentum(momentum)
            .with_initial(gamma, beta)
            .with_fixed(fix_gamma, fix_beta);
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }

    /// gammaの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のgammaのコピー
    fn gamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().gamma().map_err(convert_error)?)
    }

    /// betaの取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のbetaのコピー
    fn beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().beta().map_err(convert_error)?)
    }

    /// gamma の勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のgamma の勾配のコピー
    fn dgamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().dgamma().map_err(convert_error)?)
    }

    /// beta の勾配の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` のbeta の勾配のコピー
    fn dbeta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().dbeta().map_err(convert_error)?)
    }

    /// 移動平均の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の移動平均のコピー
    fn running_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().running_mean().map_err(convert_error)?)
    }

    /// 移動分散の取得
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の移動分散のコピー
    fn running_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().running_var().map_err(convert_error)?)
    }

    /// 直前の学習時 forward のミニバッチ平均の取得（`backward` の後は空）
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の平均のコピー
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_stats().map_err(convert_error)?.0)
    }

    /// 直前の学習時 forward の `1 / sqrt(分散 + ε)` の取得（`backward` の後は空）
    ///
    /// Returns:
    ///     numpy.ndarray: `(ノード数,)` の値のコピー
    fn rstd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy_1d(py, &self.inner.lock().batch_stats().map_err(convert_error)?.1)
    }

    /// gamma と beta の設定
    ///
    /// Args:
    ///     gamma (numpy.ndarray): `(ノード数,)` の gamma
    ///     beta (numpy.ndarray): `(ノード数,)` の beta
    fn set_gamma_beta(&self, gamma: &Bound<'_, PyAny>, beta: &Bound<'_, PyAny>) -> PyResult<()> {
        let (gamma, beta) = (from_numpy_f32(gamma)?, from_numpy_f32(beta)?);
        self.inner
            .lock()
            .set_gamma_beta(&gamma, &beta)
            .map_err(convert_error)
    }

    /// 移動平均と移動分散の設定
    ///
    /// Args:
    ///     mean (numpy.ndarray): `(ノード数,)` の平均
    ///     var (numpy.ndarray): `(ノード数,)` の分散
    fn set_running_stats(&self, mean: &Bound<'_, PyAny>, var: &Bound<'_, PyAny>) -> PyResult<()> {
        let (mean, var) = (from_numpy_f32(mean)?, from_numpy_f32(var)?);
        self.inner
            .lock()
            .set_running_stats(&mean, &var)
            .map_err(convert_error)
    }
});

/// 2 値化
///
/// `y = x > binary_th ? binary_high : binary_low` を計算する。backward は hard-tanh
/// （`hardtanh_min < x < hardtanh_max` のときだけ勾配を通す）。`bin_dtype=DType.BIT` では、
/// LUT 層と同じく出力を 0 / 1 にする。
///
/// Args:
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     binary_th (float): 閾値
///     binary_low (float): Low の値
///     binary_high (float): High の値
///     hardtanh_min (float): backward の hard-tanh の下限
///     hardtanh_max (float): backward の hard-tanh の上限
///     bin_dtype (DType): 出力の型。`DType.FP32`（既定）か `DType.BIT`
///     real_dtype (DType): 入力の型（`DType.FP32` のみ）
///     name (str): インスタンス名
#[pyclass(module = "binarybrain5", name = "Binarize")]
pub struct PyBinarize {
    inner: Shared<Binarize>,
}

layer_methods!(PyBinarize {
    #[new]
    #[pyo3(signature = (
        *,
        input_shape=None,
        binary_th=0.0,
        binary_low=-1.0,
        binary_high=1.0,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        bin_dtype=None,
        real_dtype=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_shape: Option<Vec<usize>>,
        binary_th: f32,
        binary_low: f32,
        binary_high: f32,
        hardtanh_min: f32,
        hardtanh_max: f32,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let bit = binary_dtype_arg(bin_dtype)?.unwrap_or(false);
        real_dtype_arg(real_dtype)?;
        let mut layer = Binarize::new()
            .with_threshold(binary_th)
            .with_levels(binary_low, binary_high)
            .with_hardtanh_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        if bit {
            layer = layer.with_bit_output();
        }
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

/// HardTanh
///
/// `y = clamp(x, hardtanh_min, hardtanh_max)` を計算する。backward は範囲内だけ勾配を
/// 通す。
///
/// Args:
///     input_shape (List[int]): 入力のシェイプ（指定すると `set_input_shape` する）
///     hardtanh_min (float): 下限
///     hardtanh_max (float): 上限
///     name (str): インスタンス名
///     bin_dtype (DType): `DType.FP32` のみ
///     real_dtype (DType): `DType.FP32` のみ
#[pyclass(module = "binarybrain5", name = "HardTanh")]
pub struct PyHardTanh {
    inner: Shared<HardTanh>,
}

layer_methods!(PyHardTanh {
    #[new]
    #[pyo3(signature = (
        *,
        input_shape=None,
        hardtanh_min=-1.0,
        hardtanh_max=1.0,
        name=None,
        bin_dtype=None,
        real_dtype=None,
    ))]
    fn new(
        input_shape: Option<Vec<usize>>,
        hardtanh_min: f32,
        hardtanh_max: f32,
        name: Option<String>,
        bin_dtype: Option<&Bound<'_, PyAny>>,
        real_dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if binary_dtype_arg(bin_dtype)?.unwrap_or(false) {
            return Err(PyValueError::new_err("HardTanh: bin_dtype=BIT is not supported"));
        }
        real_dtype_arg(real_dtype)?;
        let layer = HardTanh::new()
            .with_range(hardtanh_min, hardtanh_max)
            .map_err(convert_error)?;
        Ok(Self {
            inner: with_input_shape(named(Shared::new(layer), name.as_deref()), input_shape)?,
        })
    }
});

// ---------------------------------------------------------------------------
// Data types, variables and optimizer
// ---------------------------------------------------------------------------

/// データ型
///
/// BinaryBrain4 の `binarybrain.DType` と同じ値の定数。LUT ネットワークでよく使うのは
/// `DType.FP32`（実数、既定）と `DType.BIT`（1 ビットに詰めた 0/1）である。
#[pyclass(module = "binarybrain5", name = "DType")]
pub struct PyDType;

#[pymethods]
impl PyDType {
    #[classattr]
    const BIT: u32 = 0x0001;
    #[classattr]
    const BINARY: u32 = 0x0002;
    #[classattr]
    const FP16: u32 = 0x0110;
    #[classattr]
    const FP32: u32 = 0x0120;
    #[classattr]
    const FP64: u32 = 0x0140;
    #[classattr]
    const INT8: u32 = 0x0208;
    #[classattr]
    const INT16: u32 = 0x0210;
    #[classattr]
    const INT32: u32 = 0x0220;
    #[classattr]
    const INT64: u32 = 0x0240;
    #[classattr]
    const UINT8: u32 = 0x0308;
    #[classattr]
    const UINT16: u32 = 0x0310;
    #[classattr]
    const UINT32: u32 = 0x0320;
    #[classattr]
    const UINT64: u32 = 0x0340;
}

/// Parses a `bin_dtype` / `fw_dtype` argument: `Some(true)` for BIT,
/// `Some(false)` for FP32, `None` when omitted.
fn binary_dtype_arg(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Option<bool>> {
    let Some(dtype) = dtype else {
        return Ok(None);
    };
    if dtype.is_none() {
        return Ok(None);
    }
    if let Ok(value) = dtype.extract::<u32>() {
        return match value {
            PyDType::BIT => Ok(Some(true)),
            PyDType::FP32 => Ok(Some(false)),
            _ => Err(PyValueError::new_err(format!(
                "unsupported dtype {value:#x}: use DType.BIT or DType.FP32"
            ))),
        };
    }
    let name = dtype.extract::<String>()?;
    match name.to_ascii_lowercase().as_str() {
        "bit" | "bool" | "binary" => Ok(Some(true)),
        "fp32" | "f32" | "float32" => Ok(Some(false)),
        _ => Err(PyValueError::new_err(format!(
            "unsupported dtype {name:?}: use DType.BIT or DType.FP32"
        ))),
    }
}

fn real_dtype_arg(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if binary_dtype_arg(dtype)? == Some(true) {
        return Err(PyValueError::new_err("bw_dtype must be DType.FP32"));
    }
    Ok(())
}

/// パラメータ変数
///
/// `get_parameters()` / `get_gradients()` が返す、モデルのパラメータの集まり。主に
/// 最適化の `set_variables` に渡す。`Variables()` で空の集まりを作り、`append` で
/// 複数のモデルのパラメータをまとめられる。
///
/// BinaryBrain4 と違い、`at(i)` / `[i]` は値のコピーを返す（書き換えてもモデルには
/// 反映されない）。パラメータを書き換えるときは、各層の `set_W` などを使う。
#[pyclass(module = "binarybrain5", name = "Variables")]
pub struct PyVariables {
    model: std::sync::Mutex<Option<Box<dyn Layer>>>,
}

impl PyVariables {
    fn take_model(&self) -> PyResult<Box<dyn Layer>> {
        self.model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .ok_or_else(|| PyValueError::new_err("variables were already used"))
    }

    /// The parameter values (`grad` = false) or gradients, as copies.
    fn snapshot(&self, grad: bool) -> PyResult<Vec<Vec<f32>>> {
        let mut model = self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let model = model
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("variables were already used"))?;
        let mut values = Vec::new();
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut error: Option<crate::layers::LayerError> = None;
        model.visit_parameters(&mut |parameter| match parameter {
            crate::layers::Parameter::Host { value, grad: g } => {
                values.push(if grad { g.to_vec() } else { value.to_vec() })
            }
            #[cfg(feature = "cuda")]
            crate::layers::Parameter::Device {
                value,
                grad: g,
                len,
            } => {
                let ptr = if grad { g } else { value };
                match crate::layers::device::copy_to_host(ptr, len) {
                    Ok(v) => values.push(v),
                    Err(e) => error = Some(e),
                }
            }
        });
        match error {
            Some(e) => Err(convert_error(e)),
            None => Ok(values),
        }
    }
}

#[pymethods]
impl PyVariables {
    #[new]
    fn new() -> Self {
        Self {
            model: std::sync::Mutex::new(Some(Box::new(Sequential::new()))),
        }
    }

    /// パラメータの追加
    ///
    /// `variables` のパラメータを加える。加えた `variables` は単独では使えなくなる。
    ///
    /// Args:
    ///     variables (Variables): 加えるパラメータ変数
    fn append(&self, variables: &PyVariables) -> PyResult<()> {
        let mut all = Sequential::new();
        all.push(self.take_model()?);
        all.push(variables.take_model()?);
        *self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Box::new(all));
        Ok(())
    }

    /// パラメータの数（テンソルの数）の取得
    ///
    /// Returns:
    ///     int: パラメータの数
    fn get_size(&self) -> PyResult<usize> {
        Ok(self.snapshot(false)?.len())
    }

    fn __len__(&self) -> PyResult<usize> {
        self.get_size()
    }

    /// パラメータの値の取得
    ///
    /// Args:
    ///     index (int): パラメータの番号
    ///
    /// Returns:
    ///     Tensor: 値の 1 次元のコピー
    fn at(&self, index: usize) -> PyResult<super::PyTensor> {
        let values = self.snapshot(false)?;
        let value = values
            .get(index)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("index out of range"))?;
        let tensor = crate::tensor::Tensor::from_values(
            vec![value.len()],
            crate::tensor::DType::F32,
            value.iter().map(|&v| v as f64).collect(),
            false,
        )
        .map_err(convert_error)?;
        Ok(super::PyTensor { inner: tensor })
    }

    fn __getitem__(&self, index: usize) -> PyResult<super::PyTensor> {
        self.at(index)
    }
}

/// BinaryBrain4 optimizer classes: `set_variables(params, grads)` (or
/// `set_model(net)`), `update()` (= `step()` + `zero_grad()`),
/// `set_learning_rate(lr)`.
macro_rules! py_optimizer {
    ($py:ident, $name:literal, $doc:literal, $ty:ty, ($($sig:tt)*), ($($param:ident: $pty:ty),*), $new:expr) => {
        #[doc = $doc]
        #[pyclass(module = "binarybrain5", name = $name, extends = PyOptimizer)]
        pub struct $py {
            inner: $ty,
            model: Option<std::sync::Mutex<Box<dyn Layer>>>,
        }

        impl $py {
            fn with_model<R>(
                &mut self,
                py: Python<'_>,
                f: impl FnOnce(&mut $ty, &mut dyn Layer) -> Result<R, crate::layers::LayerError> + Send,
            ) -> PyResult<R>
            where
                R: Send,
            {
                let model = self.model.as_mut().ok_or_else(|| {
                    PyValueError::new_err("call set_model() or set_variables() first")
                })?;
                let model = model
                    .get_mut()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let optimizer = &mut self.inner;
                py.detach(|| f(optimizer, model.as_mut())).map_err(convert_error)
            }
        }

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = ($($sig)*))]
            #[allow(unused_variables)]
            fn new($($param: $pty),*) -> PyResult<PyClassInitializer<Self>> {
                Ok(PyClassInitializer::from(PyOptimizer).add_subclass(Self {
                    inner: $new,
                    model: None,
                }))
            }

            /// 対象モデルの登録
            ///
            /// Args:
            ///     model (Model): パラメータを更新するモデル
            fn set_model(&mut self, model: &Bound<'_, PyAny>) -> PyResult<()> {
                self.model = Some(std::sync::Mutex::new(extract_layer(model)?));
                Ok(())
            }

            /// 対象パラメータの登録
            ///
            /// Args:
            ///     params (Variables): `net.get_parameters()`
            ///     grads (Variables): `net.get_gradients()`
            fn set_variables(&mut self, params: &PyVariables, grads: &PyVariables) -> PyResult<()> {
                let _ = grads;
                self.model = Some(std::sync::Mutex::new(params.take_model()?));
                Ok(())
            }

            /// パラメータの更新
            ///
            /// 勾配でパラメータを 1 回更新し、勾配を 0 に戻す（`step()` と `zero_grad()`）。
            fn update(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |o, m| o.update(m))
            }

            /// 勾配でパラメータを 1 回更新する（勾配は消さない）。
            fn step(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |o, m| o.step(m))
            }

            /// 勾配を 0 に戻す。
            fn zero_grad(&mut self, py: Python<'_>) -> PyResult<()> {
                self.with_model(py, |_, m| crate::layers::zero_grad(m))
            }

            /// 学習率の設定
            ///
            /// Args:
            ///     learning_rate (float): 学習率
            #[pyo3(name = "set_learning_rate")]
            fn set_learning_rate_method(&mut self, learning_rate: f32) {
                self.inner.set_learning_rate(learning_rate);
            }

            /// 学習率
            #[getter]
            fn learning_rate(&self) -> f32 {
                self.inner.learning_rate()
            }

            #[setter]
            fn set_learning_rate(&mut self, learning_rate: f32) {
                self.inner.set_learning_rate(learning_rate);
            }

            /// バイトデータにシリアライズ
            ///
            /// ハイパーパラメータを BinaryBrain4 と同じ形式で保存する（BinaryBrain4 と同じく、
            /// パラメータごとの内部状態は含まない）。
            ///
            /// Returns:
            ///     bytes: シリアライズしたデータ
            fn dumps<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                let mut writer = crate::layers::ObjectWriter::new();
                self.inner.dump_object(&mut writer);
                PyBytes::new(py, &writer.into_bytes())
            }

            /// バイトデータからロード
            ///
            /// Args:
            ///     data (bytes): シリアライズしたデータ
            ///
            /// Returns:
            ///     bytes: 読み込んだオブジェクトの後に続くデータ
            fn loads<'py>(&mut self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
                let mut reader = crate::layers::ObjectReader::new(data);
                self.inner.load_object(&mut reader).map_err(convert_error)?;
                Ok(PyBytes::new(py, &data[reader.position()..]))
            }

            /// ファイルに保存
            ///
            /// Args:
            ///     filename (str): ファイル名
            fn dump(&self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
                std::fs::write(&filename, self.dumps(py).as_bytes())
                    .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))
            }

            /// ファイルからロード
            ///
            /// Args:
            ///     filename (str): ファイル名
            fn load(&mut self, py: Python<'_>, filename: std::path::PathBuf) -> PyResult<()> {
                let data = std::fs::read(&filename)
                    .map_err(|e| PyOSError::new_err(format!("{}: {e}", filename.display())))?;
                if !self.loads(py, &data)?.as_bytes().is_empty() {
                    println!("[Model.loads] warrning: data is too long");
                }
                Ok(())
            }

            /// オブジェクト名の取得
            ///
            /// Returns:
            ///     str: オブジェクト名
            fn get_object_name(&self) -> String {
                format!("{}_fp32", $name)
            }
        }
    };
}

/// 最適化の基底クラス
///
/// `isinstance(optimizer, bb.Optimizer)` の判定に使う。
#[pyclass(module = "binarybrain5", name = "Optimizer", subclass)]
pub struct PyOptimizer;

py_optimizer!(
    PyOptimizerAdam,
    "OptimizerAdam",
    "Adam\n\n`m = β1·m + (1-β1)·g`、`v = β2·v + (1-β2)·g²`、`lr_t = lr·sqrt(1-β2^t)/(1-β1^t)` として `p -= lr_t·m/(sqrt(v)+1e-7)` で更新する。\n\n`set_variables(net.get_parameters(), net.get_gradients())`（または `set_model(net)`）で対象を登録し、`backward` のあとに `update()` を呼ぶ。\n\nArgs:\n    learning_rate (float): 学習率\n    beta1 (float): 1 次モーメントの減衰率\n    beta2 (float): 2 次モーメントの減衰率\n    dtype (DType): 型（`DType.FP32` のみ）",
    OptimizerAdam,
    (learning_rate=0.001, beta1=0.9, beta2=0.999, dtype=None),
    (learning_rate: f32, beta1: f32, beta2: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerAdam::new(learning_rate, beta1, beta2)
);
py_optimizer!(
    PyOptimizerSgd,
    "OptimizerSgd",
    "SGD（確率的勾配降下法）\n\n`p -= lr·g` で更新する。\n\n`set_variables(net.get_parameters(), net.get_gradients())`（または `set_model(net)`）で対象を登録し、`backward` のあとに `update()` を呼ぶ。\n\nArgs:\n    learning_rate (float): 学習率\n    dtype (DType): 型（`DType.FP32` のみ）",
    OptimizerSgd,
    (learning_rate=0.001, dtype=None),
    (learning_rate: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerSgd::new(learning_rate)
);
py_optimizer!(
    PyOptimizerAdaGrad,
    "OptimizerAdaGrad",
    "AdaGrad\n\n`h += g²` として `p -= lr·g/(sqrt(h)+1e-7)` で更新する。\n\n`set_variables(net.get_parameters(), net.get_gradients())`（または `set_model(net)`）で対象を登録し、`backward` のあとに `update()` を呼ぶ。\n\nArgs:\n    learning_rate (float): 学習率\n    dtype (DType): 型（`DType.FP32` のみ）",
    OptimizerAdaGrad,
    (learning_rate=0.01, dtype=None),
    (learning_rate: f32, dtype: Option<&Bound<'_, PyAny>>),
    OptimizerAdaGrad::new(learning_rate)
);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDType>()?;
    module.add_class::<PyVariables>()?;
    module.add_class::<PyDifferentiableLut>()?;
    module.add_class::<PyAverageLut>()?;
    module.add_class::<PyMaxPooling>()?;
    module.add_class::<PyRealToBinary>()?;
    module.add_class::<PyBinaryToReal>()?;
    module.add_class::<PyConvolution2d>()?;
    module.add_class::<PySequential>()?;
    module.add_class::<PySwitcher>()?;
    module.add_class::<PyStochasticMaxPooling>()?;
    module.add_class::<PyReduce>()?;
    module.add_class::<PyDepthwiseDenseAffineQuantize>()?;
    module.add_class::<PyDenseAffine>()?;
    module.add_class::<PyReLU>()?;
    module.add_class::<PySigmoid>()?;
    module.add_class::<PySoftmax>()?;
    module.add_class::<PyAveragePooling>()?;
    module.add_class::<PyUpSampling>()?;
    module.add_class::<PyReshape>()?;
    module.add_class::<PyDropout>()?;
    module.add_class::<PyShuffle>()?;
    module.add_class::<PyBitEncode>()?;
    module.add_class::<PyInsertBitError>()?;
    module.add_class::<PyConcatenate>()?;
    module.add_class::<PyMaxLut>()?;
    module.add_class::<PyConvolutionIm2Col>()?;
    module.add_class::<PyConvolutionCol2Im>()?;
    module.add_class::<PyDepthwiseDenseAffine>()?;
    module.add_class::<PyDenseAffineQuantize>()?;
    module.add_class::<PyBinaryDenseAffine>()?;
    module.add_class::<PyBatchNormalization>()?;
    module.add_class::<PyBinarize>()?;
    module.add_class::<PyHardTanh>()?;
    module.add_class::<PyBinaryLut>()?;
    module.add_class::<PyOptimizer>()?;
    module.add_class::<PyOptimizerAdam>()?;
    module.add_class::<PyOptimizerSgd>()?;
    module.add_class::<PyOptimizerAdaGrad>()?;
    module.add_function(wrap_pyfunction!(save_networks, module)?)?;
    module.add_function(wrap_pyfunction!(load_networks, module)?)?;
    module.add_function(wrap_pyfunction!(save_models, module)?)?;
    module.add_function(wrap_pyfunction!(load_models, module)?)?;
    module.add_function(wrap_pyfunction!(get_date_string, module)?)?;
    module.add_function(wrap_pyfunction!(get_version_string, module)?)?;
    module.add_function(wrap_pyfunction!(device_synchronize, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_count, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_name, module)?)?;
    module.add_function(wrap_pyfunction!(set_device, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_properties_string, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_properties, module)?)?;
    module.add_function(wrap_pyfunction!(get_cuda_driver_version, module)?)?;
    module.add_function(wrap_pyfunction!(get_cuda_driver_version_string, module)?)?;
    module.add_function(wrap_pyfunction!(is_device_available, module)?)?;
    module.add_function(wrap_pyfunction!(is_cublas_available, module)?)?;
    module.add_function(wrap_pyfunction!(set_host_only, module)?)?;
    module.add_function(wrap_pyfunction!(omp_set_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_allocated_memory_size, module)?)?;
    module.add_function(wrap_pyfunction!(garbage_collect_device_memory, module)?)?;
    let helpers = PyModule::from_code(
        module.py(),
        &std::ffi::CString::new(include_str!("helpers.py")).expect("no NUL in helpers.py"),
        c"binarybrain5_helpers.py",
        c"binarybrain5._helpers",
    )?;
    for name in helpers
        .getattr("HELPER_FUNCTIONS")?
        .extract::<Vec<String>>()?
    {
        let function = helpers.getattr(name.as_str())?;
        function.setattr("__module__", "binarybrain5")?;
        module.add(name.as_str(), function)?;
    }
    let classes = helpers.call_method1("make_classes", (module,))?;
    for (name, class) in classes.cast::<PyDict>()?.iter() {
        class.setattr("__module__", "binarybrain5")?;
        module.add(name.extract::<String>()?, class)?;
    }
    module.add_function(wrap_pyfunction!(get_latest_path, module)?)?;
    module.add_function(wrap_pyfunction!(make_hls_lut_layer, module)?)?;
    module.add_function(wrap_pyfunction!(dump_hls_lut_layer, module)?)?;
    module.add_function(wrap_pyfunction!(make_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(dump_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(export_verilog_lut_layers, module)?)?;
    module.add_function(wrap_pyfunction!(make_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(dump_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(export_verilog_lut_cnv_layers, module)?)?;
    module.add_function(wrap_pyfunction!(
        dump_verilog_readmemb_image_classification,
        module
    )?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Storage and Verilog export (BinaryBrain4 `binarybrain.storage` /
// `binarybrain.verilog`)
// ---------------------------------------------------------------------------

/// A layer, or a list of layers as a `Sequential` (BinaryBrain4 functions
/// accept both).
fn extract_net(net: &Bound<'_, PyAny>) -> PyResult<Box<dyn Layer>> {
    if let Ok(list) = net.cast::<PyList>() {
        let mut sequential = Sequential::new();
        for item in list.iter() {
            sequential.push(extract_layer(&item)?);
        }
        return Ok(Box::new(sequential));
    }
    extract_layer(net)
}

fn unsupported_option(name: &str) -> PyErr {
    PyValueError::new_err(format!("{name} is not supported by binarybrain5"))
}

fn check_file_format(file_format: Option<&str>) -> PyResult<()> {
    match file_format {
        None | Some("bb_net") => Ok(()),
        Some(other) => Err(unsupported_option(&format!("file_format={other:?}"))),
    }
}

/// The `.bb_net` file name of `net`: its `get_name()` (the instance name, or
/// the layer name when unnamed), as BinaryBrain4.
fn instance_file_name(net: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    match net.call_method0("get_name") {
        Ok(name) => Ok(Some(name.extract()?)),
        Err(_) => Ok(None),
    }
}

/// ネットの保存
///
/// `path` の下に日時（または `name`）のディレクトリを作り、ネットを `.bb_net` 形式で
/// 保存する。ファイル名はネットのインスタンス名（なければモデル名）。古いものから
/// 削除して、`backups` 個まで残す。
///
/// Args:
///     path (str): 保存先のパス
///     net (Model): 対象のネット（モデルかモデルのリスト）
///     name (str): ディレクトリ名（省略すると日時 `YYYYMMDD_hhmmss`）
///     backups (int): 残す数（-1 ですべて残す）
///     write_layers (bool): 層ごとの保存（未対応。False のみ）
///     file_format (str): 保存形式。None か `'bb_net'` のみ（BinaryBrain4 の `.bin` / `.pickle` には未対応）
///
/// Returns:
///     str: 保存したディレクトリ名
#[pyfunction]
#[pyo3(signature = (path, net, name=None, *, backups=10, write_layers=false, file_format=None))]
fn save_networks(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    name: Option<&str>,
    backups: i64,
    write_layers: bool,
    file_format: Option<&str>,
) -> PyResult<String> {
    if write_layers {
        return Err(unsupported_option("write_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    py.detach(move || {
        crate::layers::save_networks_as(&path, net.as_mut(), name, backups, file_name.as_deref())
    })
    .map_err(convert_error)
}

/// ネットの読み込み
///
/// `save_networks` で保存したもののうち、最新（または `name`）のディレクトリから
/// 読み込む。
///
/// Args:
///     path (str): 読み込むパス
///     net (Model): 対象のネット（モデルかモデルのリスト）
///     name (str): ディレクトリ名（省略すると最新）
///     read_layers (bool): 層ごとの読み込み（未対応。False のみ）
///     file_format (str): 保存形式。None か `'bb_net'` のみ（BinaryBrain4 の `.bin` / `.pickle` には未対応）
///     verbose (bool): 見つからないときに表示する
///
/// Returns:
///     bool: 読み込めたら True
#[pyfunction]
#[pyo3(signature = (path, net, name=None, *, read_layers=false, file_format=None, verbose=true))]
fn load_networks(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    name: Option<&str>,
    read_layers: bool,
    file_format: Option<&str>,
    verbose: bool,
) -> PyResult<bool> {
    if read_layers {
        return Err(unsupported_option("read_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    let loaded = py
        .detach(|| crate::layers::load_networks_as(&path, net.as_mut(), name, file_name.as_deref()))
        .map_err(convert_error)?;
    if !loaded && verbose {
        println!("not loaded : file not found");
    }
    Ok(loaded)
}

/// モデルの保存
///
/// `path` の下に `.bb_net` 形式で保存する（`save_networks` と違い、日時のディレクトリは
/// 作らない）。
///
/// Args:
///     path (str): 保存先のパス
///     net (Model): 対象のネット（モデルかモデルのリスト）
///     write_layers (bool): 層ごとの保存（未対応。False のみ）
///     file_format (str): 保存形式。None か `'bb_net'` のみ（BinaryBrain4 の `.bin` / `.pickle` には未対応）
#[pyfunction]
#[pyo3(signature = (path, net, *, write_layers=false, file_format=None))]
fn save_models(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    write_layers: bool,
    file_format: Option<&str>,
) -> PyResult<()> {
    if write_layers {
        return Err(unsupported_option("write_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    py.detach(move || crate::layers::save_models(&path, net.as_mut(), file_name.as_deref()))
        .map_err(convert_error)
}

/// モデルの読み込み
///
/// `save_models` で保存したものを読み込む。
///
/// Args:
///     path (str): 読み込むパス
///     net (Model): 対象のネット（モデルかモデルのリスト）
///     read_layers (bool): 層ごとの読み込み（未対応。False のみ）
///     file_format (str): 保存形式。None か `'bb_net'` のみ（BinaryBrain4 の `.bin` / `.pickle` には未対応）
///     verbose (bool): 見つからないときに表示する
///
/// Returns:
///     bool: 読み込めたら True
#[pyfunction]
#[pyo3(signature = (path, net, *, read_layers=false, file_format=None, verbose=true))]
fn load_models(
    py: Python<'_>,
    path: std::path::PathBuf,
    net: &Bound<'_, PyAny>,
    read_layers: bool,
    file_format: Option<&str>,
    verbose: bool,
) -> PyResult<bool> {
    if read_layers {
        return Err(unsupported_option("read_layers=True"));
    }
    check_file_format(file_format)?;
    let file_name = instance_file_name(net)?;
    let mut net = extract_net(net)?;
    let loaded = py
        .detach(|| {
            let loaded = match file_name.as_deref() {
                Some(file) => crate::layers::load_models(&path, net.as_mut(), Some(file))?,
                None => false,
            };
            if loaded {
                return Ok(true);
            }
            crate::layers::load_models(&path, net.as_mut(), None)
        })
        .map_err(convert_error)?;
    if !loaded && verbose {
        println!("file not found : {}", path.join(net.name()).display());
    }
    Ok(loaded)
}

/// GPU の処理が終わるのを待つ。
#[pyfunction]
fn device_synchronize() -> PyResult<()> {
    crate::layers::device_synchronize().map_err(convert_error)
}

/// BinaryBrain5 のバージョン
///
/// Returns:
///     str: バージョン（例: `'0.1.0'`）
#[pyfunction]
fn get_version_string() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// GPU のメモリ使用量の取得
///
/// 使用中のバッファが確保している GPU メモリの量を返す（解放後に再利用のために
/// とってある分は含まない）。
///
/// Returns:
///     int: バイト数
#[pyfunction]
fn get_device_allocated_memory_size() -> usize {
    crate::memory::device_allocated_size()
}

/// 再利用のためにとってある GPU メモリを CUDA に返す。
#[pyfunction]
fn garbage_collect_device_memory() {
    crate::memory::garbage_collect_device_memory()
}

/// GPU の数の取得
///
/// Returns:
///     int: CUDA デバイスの数（CUDA 版でなければ 0）
#[pyfunction]
fn get_device_count() -> usize {
    crate::layers::get_device_count()
}

/// GPU の名前の取得
///
/// Args:
///     device (int): デバイス番号
///
/// Returns:
///     str: 名前（そのデバイスがなければ空文字列）
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_name(device: usize) -> String {
    crate::layers::get_device_name(device).unwrap_or_default()
}

/// 使う GPU の設定
///
/// Args:
///     device (int): デバイス番号
#[pyfunction]
#[pyo3(signature = (device=0))]
fn set_device(device: usize) -> PyResult<()> {
    crate::layers::set_device(device).map_err(convert_error)
}

/// GPU の情報の取得
///
/// Args:
///     device (int): デバイス番号
///
/// Returns:
///     str: 表示用の文字列（そのデバイスがなければ `'no CUDA'`）
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_properties_string(device: usize) -> String {
    crate::layers::get_device_properties_string(device).unwrap_or_else(|| "no CUDA\n".into())
}

/// GPU の情報の取得（辞書）
///
/// `get_device_properties_string` の項目を辞書にする（数値は int）。
///
/// Args:
///     device (int): デバイス番号
///
/// Returns:
///     dict: 項目名と値
#[pyfunction]
#[pyo3(signature = (device=0))]
fn get_device_properties(
    py: Python<'_>,
    device: usize,
) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    let dict = pyo3::types::PyDict::new(py);
    for line in crate::layers::get_device_properties_string(device)
        .unwrap_or_default()
        .lines()
    {
        if let Some((key, value)) = line.split_once(" : ") {
            let (key, value) = (key.trim(), value.trim());
            match value.parse::<i64>() {
                Ok(number) => dict.set_item(key, number)?,
                Err(_) => dict.set_item(key, value)?,
            }
        }
    }
    Ok(dict)
}

/// CUDA ドライバのバージョンの取得
///
/// Returns:
///     int: バージョン（例: 13000。CUDA がなければ 0）
#[pyfunction]
fn get_cuda_driver_version() -> i32 {
    crate::layers::get_cuda_driver_version()
}

/// CUDA ドライバのバージョンの取得（文字列）
///
/// Returns:
///     str: `'major.minor'`
#[pyfunction]
fn get_cuda_driver_version_string() -> String {
    let version = crate::layers::get_cuda_driver_version();
    format!("{}.{}", version / 1000, version % 1000 / 10)
}

/// GPU が使えるか
///
/// CUDA 版で、デバイスがあり、`set_host_only(False)` のときに True。
///
/// Returns:
///     bool: 新しく作るバッファが GPU を使えるなら True
#[pyfunction]
fn is_device_available() -> bool {
    crate::layers::is_device_available()
}

/// cuBLAS が使えるか（BinaryBrain5 の拡張）
///
/// GPU で `DenseAffine` を計算するのに cuBLAS を使う。pip の `nvidia-cublas` パッケージ
/// （`pip install binarybrain5[cuda]`）、CUDA Toolkit、`LD_LIBRARY_PATH` の順に探す。
/// 見つからないときは、`DenseAffine` だけ CPU で計算する。
///
/// Returns:
///     bool: cuBLAS を開けたら True
#[pyfunction]
fn is_cublas_available() -> bool {
    #[cfg(feature = "cuda")]
    return crate::cuda::runtime::cublas_available();
    #[cfg(not(feature = "cuda"))]
    false
}

/// CPU だけで計算する設定
///
/// True の間に作るバッファと層は、CPU だけで計算する。
///
/// Args:
///     host_only (bool): True で CPU のみ
#[pyfunction]
fn set_host_only(host_only: bool) {
    crate::layers::set_host_only(host_only)
}

/// CPU のスレッド数の設定
///
/// Args:
///     threads (int): スレッド数（0 で全 CPU）
#[pyfunction]
fn omp_set_num_threads(threads: usize) {
    crate::layers::set_num_threads(threads)
}

/// 現在の日時の文字列（`YYYYMMDD_hhmmss`）
///
/// Returns:
///     str: 日時
#[pyfunction]
fn get_date_string() -> String {
    crate::layers::get_date_string()
}

/// 最新の保存先の取得
///
/// `path` の下にある日時のディレクトリのうち、最新のものを返す。
///
/// Args:
///     path (str): 探すパス
///
/// Returns:
///     str: 見つかったパス（見つからなければ None）
#[pyfunction]
fn get_latest_path(path: std::path::PathBuf) -> Option<String> {
    crate::layers::get_latest_path(&path).map(|p| p.to_string_lossy().into_owned())
}

/// LUT 層の HLS ソース生成
///
/// LUT 層 1 つを、C++ 高位合成用の関数にする（LUT ごとの関数と、層全体の
/// `ap_uint<出力数> name(ap_uint<入力数> in_data)`）。
///
/// Args:
///     name (str): 関数名
///     lut (Model): 変換する LUT 層
///
/// Returns:
///     str: HLS のソースコード
#[pyfunction]
fn make_hls_lut_layer(name: &str, lut: &Bound<'_, PyAny>) -> PyResult<String> {
    let layer = extract_layer(lut)?;
    crate::layers::hls::make_hls_lut_layer(name, layer.as_ref()).map_err(convert_error)
}

/// LUT 層の HLS ソース出力
///
/// `make_hls_lut_layer` の結果をストリームに書く。
///
/// Args:
///     f (StreamIO): 出力先のストリーム
///     name (str): 関数名
///     lut (Model): 変換する LUT 層
#[pyfunction]
fn dump_hls_lut_layer(f: &Bound<'_, PyAny>, name: &str, lut: &Bound<'_, PyAny>) -> PyResult<()> {
    f.call_method1("write", (make_hls_lut_layer(name, lut)?,))?;
    Ok(())
}

/// LUT 層の Verilog ソース生成
///
/// ネットの中の LUT 層（`Sequential` と `Convolution2d` の中までたどる）を順に並べ、
/// パイプライン化したモジュールにする。LUT 層以外の層は、影響のない層とみなして
/// 無視するので注意する。出力は BinaryBrain4 と同じ。
///
/// Args:
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
///
/// Returns:
///     str: Verilog のソースコード
#[pyfunction]
#[pyo3(signature = (module_name, net, device=""))]
fn make_verilog_lut_layers(
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<String> {
    let net = extract_net(net)?;
    crate::layers::verilog::make_verilog_lut_layers(module_name, net.as_ref(), device)
        .map_err(convert_error)
}

/// LUT 層の Verilog ソース出力
///
/// `make_verilog_lut_layers` の結果をストリームに書く。
///
/// Args:
///     f (StreamIO): 出力先のストリーム
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
#[pyfunction]
#[pyo3(signature = (f, module_name, net, device=""))]
fn dump_verilog_lut_layers(
    f: &Bound<'_, PyAny>,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    f.call_method1(
        "write",
        (make_verilog_lut_layers(module_name, net, device)?,),
    )?;
    Ok(())
}

/// LUT 層の Verilog ソースのファイル出力
///
/// `make_verilog_lut_layers` の結果をファイルに書く。
///
/// Args:
///     file_name (str): 出力するファイル名
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
#[pyfunction]
#[pyo3(signature = (file_name, module_name, net, device=""))]
fn export_verilog_lut_layers(
    file_name: std::path::PathBuf,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    let text = make_verilog_lut_layers(module_name, net, device)?;
    std::fs::write(&file_name, text)
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", file_name.display())))
}

/// 畳み込み LUT 層の Verilog ソース生成
///
/// 畳み込み層を含むネットを、AXI4-Stream Video 形式の画像処理モジュールにする。
/// ネットの直下（入れ子の `Sequential` の中も含む）の `Convolution2d` と `MaxPooling` が
/// 1 段ずつのステージになり、各畳み込みの中の LUT 層がサブモジュールになる。縮小を伴う
/// `MaxPooling` は最後に 1 つだけ置ける。jelly ライブラリのモジュールを使う。
///
/// Args:
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
///
/// Returns:
///     str: Verilog のソースコード
#[pyfunction]
#[pyo3(signature = (module_name, net, device=""))]
fn make_verilog_lut_cnv_layers(
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<String> {
    let net = extract_net(net)?;
    crate::layers::verilog::make_verilog_lut_cnv_layers(module_name, net.as_ref(), device)
        .map_err(convert_error)
}

/// 畳み込み LUT 層の Verilog ソース出力
///
/// `make_verilog_lut_cnv_layers` の結果をストリームに書く。
///
/// Args:
///     f (StreamIO): 出力先のストリーム
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
#[pyfunction]
#[pyo3(signature = (f, module_name, net, device=""))]
fn dump_verilog_lut_cnv_layers(
    f: &Bound<'_, PyAny>,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    f.call_method1(
        "write",
        (make_verilog_lut_cnv_layers(module_name, net, device)?,),
    )?;
    Ok(())
}

/// 畳み込み LUT 層の Verilog ソースのファイル出力
///
/// `make_verilog_lut_cnv_layers` の結果をファイルに書く。
///
/// Args:
///     file_name (str): 出力するファイル名
///     module_name (str): モジュール名
///     net (Model): 変換するネット
///     device (str): LUT の書き方。`''`（テーブルを wire として書く）、`'RTL'`
///         （`bb_lut` のインスタンス）、`'7SERIES'` などの Xilinx のデバイス名（6 入力 LUT を
///         `LUT6` プリミティブにする）
#[pyfunction]
#[pyo3(signature = (file_name, module_name, net, device=""))]
fn export_verilog_lut_cnv_layers(
    file_name: std::path::PathBuf,
    module_name: &str,
    net: &Bound<'_, PyAny>,
    device: &str,
) -> PyResult<()> {
    let text = make_verilog_lut_cnv_layers(module_name, net, device)?;
    std::fs::write(&file_name, text)
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", file_name.display())))
}

/// RTL シミュレーション用データの出力
///
/// Verilog の `$readmemb()` で読み込むデータを作る。1 行が 1 サンプルで、クラス番号
/// （`class_digits` ビットの 2 進数）、`_`、画像の 2 値（`> 0.5`）を並べる。画素は
/// 逆順に書くので、Verilog のベクタのビット `i` が画素 `i` になる。
///
/// Args:
///     f (StreamIO): 出力先のストリーム
///     loader (Iterable): `(images, labels)` のミニバッチを返すもの
///     class_digits (int): クラス番号のビット数
#[pyfunction]
#[pyo3(signature = (f, loader, *, class_digits=8))]
fn dump_verilog_readmemb_image_classification(
    f: &Bound<'_, PyAny>,
    loader: &Bound<'_, PyAny>,
    class_digits: usize,
) -> PyResult<()> {
    let numpy = PyModule::import(f.py(), "numpy")?;
    for batch in loader.try_iter()? {
        let batch = batch?;
        let images = batch.get_item(0)?;
        let labels = batch.get_item(1)?;
        let images = numpy.getattr("asarray")?.call1((images, "float32"))?;
        let count = images.len()?;
        let images: Vec<Vec<f32>> = images
            .call_method1("reshape", (count, -1))?
            .call_method0("tolist")?
            .extract()?;
        let labels: Vec<usize> = numpy
            .getattr("asarray")?
            .call1((labels,))?
            .call_method1("astype", ("int64",))?
            .call_method0("tolist")?
            .extract()?;
        let text = crate::layers::verilog::make_verilog_readmemb_image_classification(
            &images,
            &labels,
            class_digits,
        );
        f.call_method1("write", (text,))?;
    }
    Ok(())
}
