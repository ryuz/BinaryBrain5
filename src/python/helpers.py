# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""BinaryBrain4 helper functions written in Python (loaded by the extension)."""

import glob
import os
import re
import shutil

import numpy as np


def make_image_tile(rows, cols, img_gen):
    """画像のタイル化

    `img_gen` から取り出した画像を、`rows` × `cols` に並べた 1 枚の画像にする。

    Args:
        rows (int): 縦の枚数
        cols (int): 横の枚数
        img_gen (Iterator): 画像（`[c, h, w]` か `[h, w]` の配列）を返すイテレータ

    Returns:
        numpy.ndarray: 並べた画像
    """

    def row(cols):
        img = np.asarray(next(img_gen))
        for _ in range(1, cols):
            img = np.concatenate((img, np.asarray(next(img_gen))), axis=img.ndim - 1)
        return img

    img = row(cols)
    for _ in range(1, rows):
        img = np.concatenate((img, row(cols)), axis=img.ndim - 2)
    return img


def write_ppm(fname, img):
    """PPM 画像の保存

    `[c, h, w]`（`c` は 1 か 3 以上）か `[h, w]` の画像を、テキスト形式の PPM（P3）で書く。

    Args:
        fname (str): ファイル名
        img (numpy.ndarray): 画像（0〜255）
    """
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] == 1:
        img = np.tile(img, (3, 1, 1))
    elif img.ndim == 2:
        img = np.stack((img, img, img))
    if not (img.ndim == 3 and img.shape[0] >= 3):
        raise ValueError("write_ppm: the image must be [c, h, w] (c = 1 or >= 3) or [h, w]")
    with open(fname, "w") as f:
        f.write("P3\n")
        f.write("%d %d\n" % (img.shape[2], img.shape[1]))
        f.write("255\n")
        for v in img[:3].transpose(1, 2, 0).reshape(-1, 3):
            f.write("%d %d %d\n" % (v[0], v[1], v[2]))


# ---- BinaryBrain4 serialization helpers (object.py) ----

def int_to_bytes(value: int):
    """整数を 8 バイトのリトルエンディアンにする（保存形式用）。

    Args:
        value (int): 値

    Returns:
        bytes: バイト列
    """
    return value.to_bytes(8, 'little')


def int_from_bytes(data: bytes):
    """8 バイトのリトルエンディアンの整数を読む（保存形式用）。

    Args:
        data (bytes): バイト列

    Returns:
        Tuple[bytes, int]: 残りのバイト列と値
    """
    return data[8:], int.from_bytes(data[0:8], 'little')


def bool_to_bytes(value: bool):
    """真偽値を 1 バイトにする（保存形式用）。

    Args:
        value (bool): 値

    Returns:
        bytes: バイト列
    """
    return value.to_bytes(1, 'little')


def bool_from_bytes(data: bytes):
    """1 バイトの真偽値を読む（保存形式用）。

    Args:
        data (bytes): バイト列

    Returns:
        Tuple[bytes, bool]: 残りのバイト列と値
    """
    return data[1:], bool.from_bytes(data[0:1], 'little')


def string_to_bytes(value: str):
    """文字列を、8 バイトの長さと UTF-8 のバイト列にする（保存形式用）。

    Args:
        value (str): 文字列

    Returns:
        bytes: バイト列
    """
    value = value.encode(encoding='utf-8')
    return int_to_bytes(len(value)) + value


def string_from_bytes(data: bytes):
    """`string_to_bytes` の形式の文字列を読む（保存形式用）。

    Args:
        data (bytes): バイト列

    Returns:
        Tuple[bytes, str]: 残りのバイト列と文字列
    """
    data, size = int_from_bytes(data)
    return data[size:], data[0:size].decode(encoding='utf-8')


_OBJECT_TAG = b'BB_OBJ'


def dump_object_header(object_name):
    """保存するオブジェクトの先頭に付けるヘッダ（`BB_OBJ`、版数、オブジェクト名）

    Args:
        object_name (str): オブジェクト名

    Returns:
        bytes: ヘッダ
    """
    return _OBJECT_TAG + int_to_bytes(1) + string_to_bytes(object_name)


def load_object_header(data):
    """オブジェクトのヘッダを読む。

    Args:
        data (bytes): バイト列

    Returns:
        Tuple[bytes, str]: 残りのバイト列とオブジェクト名
    """
    if data[0:len(_OBJECT_TAG)] != _OBJECT_TAG:
        raise ValueError('object data: missing BB_OBJ tag')
    data, version = int_from_bytes(data[len(_OBJECT_TAG):])
    if version != 1:
        raise ValueError('object data: unsupported header version %d' % version)
    return string_from_bytes(data)


# ---- storage.py ----

def is_date_string(text: str):
    """`save_networks` が作る日時の名前（`YYYYmmdd_HHMMSS`）か

    Args:
        text (str): 名前

    Returns:
        bool: 日時の名前なら True
    """
    return re.fullmatch(
        '[12][0-9]{3}[01][0-9][0-3][0-9]_[0-2][0-9][0-5][0-9][0-5][0-9]', text) is not None


def remove_backups(path: str, keeps: int = -1):
    """古い保存の削除

    `path` の下の日時のディレクトリを、新しいものから `keeps` 個残して削除する。
    `__no_delete__` というファイルのあるディレクトリは残す。

    Args:
        path (str): パス
        keeps (int): 残す数（負ならすべて残す）
    """
    if keeps < 0:
        return
    targets = [d for d in os.listdir(path)
               if os.path.isdir(os.path.join(path, d)) and is_date_string(d)
               and not os.path.exists(os.path.join(path, d, '__no_delete__'))]
    targets.sort(reverse=True)
    for t in targets[keeps:]:
        shutil.rmtree(os.path.join(path, t))


def get_load_networks_path(path: str, net=None, name=None):
    """`load_networks` が読むディレクトリの取得

    Args:
        path (str): パス
        net (Model): 使わない（BinaryBrain4 との互換のため）
        name (str): ディレクトリ名（省略すると最新の日時のディレクトリ）

    Returns:
        str: ディレクトリのパス（見つからなければ None）
    """
    if name is None:
        dirs = [d for d in os.listdir(path)
                if os.path.isdir(os.path.join(path, d)) and is_date_string(d)] \
            if os.path.exists(path) else []
        return os.path.join(path, max(dirs)) if dirs else None
    return os.path.join(path, name)


def copy_network_files(data_path, dst_name, src_name, wildcard='*', exist_ok=False, verbose=1):
    """保存したネットのファイルのコピー

    `data_path/src_name` のファイルを `data_path/dst_name` にコピーする。

    Args:
        data_path (str): パス
        dst_name (str): コピー先のディレクトリ名
        src_name (str): コピー元のディレクトリ名
        wildcard (str): コピーするファイルのパターン
        exist_ok (bool): コピー先が既にあってもコピーする
        verbose (int): 1 以上でコピーしたファイルを表示する

    Returns:
        bool: コピーしたら True
    """
    dst_path = os.path.join(data_path, dst_name)
    src_path = os.path.join(data_path, src_name)
    if os.path.exists(dst_path):
        if not exist_ok:
            print('already exists: %s' % dst_path)
            return False
    else:
        os.makedirs(dst_path, exist_ok=exist_ok)
    for file in glob.glob(os.path.join(src_path, wildcard)):
        if verbose >= 1:
            print(file)
        shutil.copy(file, dst_path)
    return True


# ---- hls.py ----

def make_lut_func_name(name, node):
    """HLS 出力での LUT の関数名（`{name}_lut_{node}`）

    Args:
        name (str): 層の関数名
        node (int): ノード番号

    Returns:
        str: 関数名
    """
    return "%s_lut_%d" % (name, node)


def dump_hls_lut_node(f, name, lut, node):
    """LUT 1 個の HLS 関数の出力

    Args:
        f (StreamIO): 出力先のストリーム
        name (str): 層の関数名
        lut (Model): LUT 層
        node (int): ノード番号
    """
    f.write("\ninline ap_uint<1> %s(\n" % (make_lut_func_name(name, node)))
    n = lut.get_node_connection_size(node)
    s = lut.get_lut_table_size(node)
    for i in range(n):
        f.write("        ap_uint<1> in_data%d" % (i))
        f.write(",\n" if i < n - 1 else ")\n")
    f.write("{\n")
    f.write("    #pragma HLS inline\n\n")
    f.write("    ap_uint<%d> index;\n" % (n))
    for i in range(n):
        f.write("    index[%d] = in_data%d;\n" % (i, i))
    f.write("    \n")
    f.write("    const ap_uint<1> table[%d] = {" % (s))
    for i in range(s):
        f.write("%d," % (lut.get_lut_table(node, i)))
    f.write("};\n")
    f.write("    #pragma HLS bind_storage variable=table type=ROM_1P impl=LUTRAM\n")
    f.write("    return table[index];\n")
    f.write("}\n\n")


# ---- dtype.py ----

_NUMPY_TYPES = [
    ('fp32', 0x0100 + 32, np.float32), ('fp64', 0x0100 + 64, np.float64),
    ('int8', 0x0200 + 8, np.int8), ('int16', 0x0200 + 16, np.int16),
    ('int32', 0x0200 + 32, np.int32), ('int64', 0x0200 + 64, np.int64),
    ('uint8', 0x0300 + 8, np.uint8), ('uint16', 0x0300 + 16, np.uint16),
    ('uint32', 0x0300 + 32, np.uint32), ('uint64', 0x0300 + 64, np.uint64),
]
_TYPE_NAMES = [('bit', 0x0001)] + [(name, code) for name, code, _ in _NUMPY_TYPES]


def dtype_numpy_to_bb(dtype):
    """NumPy の型から `DType` の値への変換

    Args:
        dtype (numpy.dtype): NumPy の型

    Returns:
        int: `DType` の値（対応しなければ None）
    """
    for _, code, np_type in _NUMPY_TYPES:
        if dtype == np_type:
            return code
    return None


def dtype_bb_to_numpy(dtype):
    """`DType` の値から NumPy の型への変換

    Args:
        dtype (int): `DType` の値

    Returns:
        numpy.dtype: NumPy の型（対応しなければ None）
    """
    for _, code, np_type in _NUMPY_TYPES:
        if int(dtype) == code:
            return np_type
    return None


def dtype_to_name(dtype):
    """`DType` の値から名前（`'fp32'`、`'bit'` など）への変換

    Args:
        dtype (int): `DType` の値

    Returns:
        str: 名前（対応しなければ None）
    """
    for name, code in _TYPE_NAMES:
        if int(dtype) == code:
            return name
    return None


def dtype_from_name(name):
    """名前（`'fp32'`、`'bit'` など）から `DType` の値への変換

    Args:
        name (str): 名前

    Returns:
        int: `DType` の値（対応しなければ None）
    """
    for type_name, code in _TYPE_NAMES:
        if name == type_name:
            return code
    return None


HELPER_FUNCTIONS = [
    'make_image_tile', 'write_ppm',
    'int_to_bytes', 'int_from_bytes', 'bool_to_bytes', 'bool_from_bytes',
    'string_to_bytes', 'string_from_bytes', 'dump_object_header', 'load_object_header',
    'is_date_string', 'remove_backups', 'get_load_networks_path', 'copy_network_files',
    'make_lut_func_name', 'dump_hls_lut_node',
    'dtype_numpy_to_bb', 'dtype_bb_to_numpy', 'dtype_to_name', 'dtype_from_name',
]


_DTYPE_BITS = {
    "bit": 1, "binary": 8, "f16": 16, "f32": 32, "f64": 64,
    "i8": 8, "i16": 16, "i32": 32, "i64": 64,
    "u8": 8, "u16": 16, "u32": 32, "u64": 64,
}


def make_classes(bb):
    """Python classes that derive from the extension classes of `bb`."""

    class DifferentiableLutBlock(bb.Sequential):
        """DifferentiableLut のブロック

        `depth` 段の LUT 層を、ノード数を 6 倍ずつ広げて並べた `Sequential`。最後の段が
        `AverageLut`、それ以外は `DifferentiableLut`。先頭の段だけ `random` 接続で、ほかは
        `serial` 接続。各段の名前は `name_段番号`（後ろの段から 0）。BinaryBrain4 と違い、
        引数の `output_shape` を書き換えない。

        Args:
            output_shape (List[int]): 出力のシェイプ
            depth (int): 段数
            name (str): インスタンス名
            batch_norm (bool): Batch Normalization を有効にするか
            binarize (bool): 2 値化出力を有効にするか
            bin_dtype (DType): 2 値出力の型。`DType.FP32`（既定）か `DType.BIT`
        """

        def __init__(self, output_shape, depth, name=None, batch_norm=True, binarize=True,
                     bin_dtype=bb.DType.FP32):
            shape = list(output_shape) if isinstance(output_shape, (list, tuple)) else [output_shape]
            layers = []
            for i in range(depth):
                layer_name = None if name is None else name + '_' + str(i)
                connection = 'serial' if i < depth - 1 else 'random'
                if i == 0:
                    layer = bb.AverageLut(list(shape), connection=connection, binarize=binarize,
                                          name=layer_name, bin_dtype=bin_dtype)
                else:
                    layer = bb.DifferentiableLut(list(shape), connection=connection,
                                                 batch_norm=batch_norm, binarize=binarize,
                                                 name=layer_name, bin_dtype=bin_dtype)
                layers.insert(0, layer)
                shape[0] *= 6
            self.layers = layers
            super().__init__(layers, name=name)

    import abc
    import enum

    class Object(metaclass=abc.ABCMeta):
        """オブジェクトの基底クラス

        `dumps` / `loads` で保存・読み込みできるオブジェクトの基底。BinaryBrain5 の
        クラスは仮想サブクラスとして登録されていて、`isinstance(layer, bb.Object)` が成り立つ。
        """

    class Model(Object):
        """モデル（層）の基底クラス

        `Object` と同じく、BinaryBrain5 の層が仮想サブクラスとして登録されている。
        """

    class SparseModel(Model):
        """疎結合モデルの基底クラス

        結線を持つ LUT 層（`DifferentiableLut`、`AverageLut`、`MaxLut`、`BinaryLut`）が
        仮想サブクラスとして登録されている。
        """

    class Border(enum.IntEnum):
        """畳み込みの画像の外の読み方（`border_mode` の値）"""
        CONSTANT = 0
        REFLECT = 1
        REFLECT_101 = 2
        REPLICATE = 3
        WRAP = 4

    classes = [getattr(bb, name) for name in dir(bb) if isinstance(getattr(bb, name), type)]
    for cls in classes:
        if hasattr(cls, 'forward') and hasattr(cls, 'get_model_name'):
            Model.register(cls)
        elif hasattr(cls, 'dumps'):
            Object.register(cls)
    for cls in [bb.LossFunction, bb.Metrics, bb.Optimizer, bb.FrameBuffer, bb.Tensor]:
        Object.register(cls)
    for name in ['DifferentiableLut', 'AverageLut', 'MaxLut', 'BinaryLut']:
        SparseModel.register(getattr(bb, name))

    def get_model_list(net, flatten: bool = False):
        """モデルのリスト取得

        Args:
            net (Model): モデルかモデルのリスト
            flatten (bool): True ならコンテナの中までたどり、末端のモデルを並べる

        Returns:
            List[Model]: モデルのリスト
        """
        if type(net) is not list:
            net = [net]
        if not flatten:
            return net
        out = []

        def walk(models):
            for model in models:
                if hasattr(model, 'get_model_list'):
                    walk(model.get_model_list())
                else:
                    out.append(model)
        walk(net)
        return out

    def get_model_list_for_rtl(net):
        """RTL 出力の対象のモデルのリスト取得

        コンテナの中までたどる。ただし `Convolution2d` はそのまま並べ、`Switcher` は
        選ばれているモデルを使う。

        Args:
            net (Model): モデルかモデルのリスト

        Returns:
            List[Model]: モデルのリスト
        """
        if type(net) is not list:
            net = [net]
        out = []

        def walk(models):
            for model in models:
                if isinstance(model, bb.Switcher):
                    model = model.get_current_model()
                if not isinstance(model, bb.Convolution2d) and hasattr(model, 'get_model_list'):
                    walk(model.get_model_list())
                else:
                    out.append(model)
        walk(net)
        return out

    # BinaryBrain4 getter methods whose names PyO3 reserves for the
    # BinaryBrain5 properties (`frame_size` -> `get_frame_size`, ...).
    bb.FrameBuffer.get_frame_size = lambda self: self.frame_size
    bb.FrameBuffer.get_node_size = lambda self: self.node_size
    bb.FrameBuffer.get_node_shape = lambda self: self.node_shape
    bb.FrameBuffer.get_frame_stride = lambda self: (
        (self.frame_size * _DTYPE_BITS[self.dtype] + 255) // 256 * 32)
    bb.Tensor.get_shape = lambda self: self.shape
    bb.FrameBuffer.get_frame_size.__doc__ = "フレーム数の取得（`frame_size` と同じ）"
    bb.FrameBuffer.get_node_size.__doc__ = "ノード数の取得（`node_size` と同じ）"
    bb.FrameBuffer.get_node_shape.__doc__ = "ノードのシェイプの取得（`node_shape` と同じ）"
    bb.FrameBuffer.get_frame_stride.__doc__ = (
        "1 ノードあたりのバイト数の取得（BinaryBrain4 の値。32 バイトの倍数）")
    bb.Tensor.get_shape.__doc__ = "シェイプの取得（`shape` と同じ）"

    return {
        "DifferentiableLutBlock": DifferentiableLutBlock,
        "Object": Object,
        "Model": Model,
        "SparseModel": SparseModel,
        "Border": Border,
        "get_model_list": get_model_list,
        "get_model_list_for_rtl": get_model_list_for_rtl,
    }
