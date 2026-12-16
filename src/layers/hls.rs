// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! HLS (C++ high-level synthesis) source of LUT layers, the same text as
//! BinaryBrain4's `binarybrain.hls.make_hls_lut_layer`.

use super::{Layer, LayerError, LutTable};
use std::fmt::Write;

fn lut_func_name(name: &str, node: usize) -> String {
    format!("{name}_lut_{node}")
}

fn hls_lut_node(f: &mut String, name: &str, lut: &LutTable, node: usize) {
    let n = lut.n;
    let size = lut.table_size();
    let _ = writeln!(f, "\ninline ap_uint<1> {}(", lut_func_name(name, node));
    for i in 0..n {
        let _ = write!(f, "        ap_uint<1> in_data{i}");
        f.push_str(if i < n - 1 { ",\n" } else { ")\n" });
    }
    f.push_str("{\n");
    f.push_str("    #pragma HLS inline\n\n");
    let _ = writeln!(f, "    ap_uint<{n}> index;");
    for i in 0..n {
        let _ = writeln!(f, "    index[{i}] = in_data{i};");
    }
    f.push_str("    \n");
    let _ = write!(f, "    const ap_uint<1> table[{size}] = {{");
    for i in 0..size {
        let _ = write!(f, "{},", u8::from(lut.table[node * size + i]));
    }
    f.push_str("};\n");
    f.push_str("    #pragma HLS bind_storage variable=table type=ROM_1P impl=LUTRAM\n");
    f.push_str("    return table[index];\n");
    f.push_str("}\n\n");
}

/// HLS source of one LUT layer: a function per LUT and the layer function
/// `ap_uint<outputs> name(ap_uint<inputs> in_data)`.
pub fn make_hls_lut_table(name: &str, lut: &LutTable) -> String {
    let ins = lut.input_node_size();
    let outs = lut.output_node_size();
    let mut f = String::new();
    for node in 0..outs {
        hls_lut_node(&mut f, name, lut, node);
    }
    f.push('\n');
    let _ = writeln!(f, "inline ap_uint<{outs}> {name}(ap_uint<{ins}> in_data)");
    f.push_str("{\n");
    let _ = writeln!(f, "    ap_uint<{outs}>  out_data;");
    for node in 0..outs {
        let _ = write!(f, "    out_data[{node}] = {}(", lut_func_name(name, node));
        for i in 0..lut.n {
            let _ = write!(f, "in_data[{}]", lut.connection(node, i));
            f.push_str(if i < lut.n - 1 { "," } else { ");\n" });
        }
    }
    f.push_str("    return out_data;\n");
    f.push_str("}\n\n");
    f
}

/// [`make_hls_lut_table`] of a LUT layer (DifferentiableLut, AverageLut,
/// BinaryLut).
pub fn make_hls_lut_layer(name: &str, layer: &dyn Layer) -> Result<String, LayerError> {
    let lut = layer.lut_table()?.ok_or_else(|| {
        LayerError::InvalidParameter(format!("{} is not a LUT layer", layer.name()))
    })?;
    Ok(make_hls_lut_table(name, &lut))
}
