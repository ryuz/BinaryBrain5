// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Verilog export of LUT networks (BinaryBrain4 `ExportVerilog.h` and
//! `binarybrain.verilog`). The generated text is identical to
//! BinaryBrain4's for the same network.
//!
//! - [`make_verilog_lut_layers`]: the LUT layers of a network as a pipeline
//!   of registered LUT stages with valid/user signals.
//! - [`make_verilog_lut_cnv_layers`]: convolution and max pooling layers as
//!   an AXI4-Stream video module (uses the `jelly` library modules, as
//!   BinaryBrain4).
//!
//! The fixed template parts are BinaryBrain4's text written as escaped
//! literals, so that the whitespace-only lines survive editors.

use super::{Filter2dInfo, Filter2dKind, Layer, LayerError, LutTable};
use std::fmt::Write;

const XILINX_DEVICES: [&str; 6] = [
    "XILINX",
    "SPARTAN6",
    "VIRTEX6",
    "7SERIES",
    "ULTRASCALE",
    "ULTRASCALE_PLUS",
];

/// The LUT layers of `net` in forward order, looking into `Sequential` and
/// `Convolution2d` (BinaryBrain4 `get_model_list(net, flatten=True)`
/// followed by the `SparseModel` filter).
pub fn collect_lut_layers(net: &dyn Layer) -> Result<Vec<LutTable>, LayerError> {
    fn walk(layer: &dyn Layer, out: &mut Vec<LutTable>) -> Result<(), LayerError> {
        if let Some(table) = layer.lut_table()? {
            out.push(table);
            return Ok(());
        }
        let mut result = Ok(());
        layer.visit_layers(&mut |child| {
            if result.is_ok() {
                result = walk(child, out);
            }
        });
        result
    }
    let mut out = Vec::new();
    walk(net, &mut out)?;
    Ok(out)
}

/// Verilog source of the LUT layers of `net` (BinaryBrain4
/// `make_verilog_lut_layers`). `device` is `""` (LUT tables as wires),
/// `"RTL"` (`bb_lut` instances) or a Xilinx family such as `"7SERIES"`
/// (`LUT6` primitives for 6-input LUTs).
pub fn make_verilog_lut_layers(
    module_name: &str,
    net: &dyn Layer,
    device: &str,
) -> Result<String, LayerError> {
    let layers = collect_lut_layers(net)?;
    if layers.is_empty() {
        return Err(LayerError::InvalidParameter(
            "the network has no LUT layers".into(),
        ));
    }
    let mut os = String::new();
    lut_models(&mut os, module_name, &layers, device);
    Ok(os)
}

/// Verilog source of the convolution layers of `net` as an AXI4-Stream
/// video module (BinaryBrain4 `make_verilog_lut_cnv_layers`). The direct
/// `Convolution2d` and `MaxPooling` layers of `net` (through nested
/// `Sequential`s) become the stages; the LUT layers inside each
/// convolution become its sub module.
pub fn make_verilog_lut_cnv_layers(
    module_name: &str,
    net: &dyn Layer,
    device: &str,
) -> Result<String, LayerError> {
    struct Stage {
        info: Filter2dInfo,
        luts: Vec<LutTable>,
    }
    fn walk(layer: &dyn Layer, out: &mut Vec<Stage>) -> Result<(), LayerError> {
        if let Some(info) = layer.filter2d() {
            let luts = if info.kind == Filter2dKind::Convolution {
                let mut luts = Vec::new();
                let mut result = Ok(());
                layer.visit_layers(&mut |child| {
                    if result.is_ok() {
                        result = collect_lut_layers(child).map(|t| luts.extend(t));
                    }
                });
                result?;
                luts
            } else {
                Vec::new()
            };
            out.push(Stage { info, luts });
            return Ok(());
        }
        let mut result = Ok(());
        layer.visit_layers(&mut |child| {
            if result.is_ok() {
                result = walk(child, out);
            }
        });
        result
    }
    let mut stages = Vec::new();
    walk(net, &mut stages)?;
    if stages.is_empty() {
        return Err(LayerError::InvalidParameter(
            "the network has no Convolution2d / MaxPooling layers (set the input shape first)"
                .into(),
        ));
    }
    for stage in &stages {
        if stage.info.kind == Filter2dKind::Convolution && stage.luts.is_empty() {
            return Err(LayerError::InvalidParameter(
                "a Convolution2d has no LUT layers".into(),
            ));
        }
    }
    let mut os = String::new();
    let infos: Vec<&Filter2dInfo> = stages.iter().map(|s| &s.info).collect();
    cnn_layers_axi4s(&mut os, module_name, &infos);
    for (i, stage) in stages.iter().enumerate() {
        if stage.info.kind == Filter2dKind::Convolution {
            let name = format!("{module_name}_l{i}");
            let sub_name = format!("{name}_sub");
            let n = &stage.info;
            convolution_module(
                &mut os,
                &name,
                &sub_name,
                n.input_shape[0],
                n.output_shape[0],
                n.filter_h,
                n.filter_w,
            );
            lut_models(&mut os, &sub_name, &stage.luts, device);
        }
    }
    Ok(os)
}

fn table_bits(lut: &LutTable, node: usize) -> String {
    (0..lut.table_size())
        .rev()
        .map(|bit| if lut.value(node, bit) { '1' } else { '0' })
        .collect()
}

/// `ExportVerilog_LutModel`.
fn lut_model(os: &mut String, module_name: &str, lut: &LutTable, device: &str) {
    let _ = write!(
        os,
        "\n\nmodule {module_name}\n        #(\n            parameter USE_REG  = 1,\n            parameter INIT_REG = 1'bx,\n            parameter DEVICE   = \"RTL\"\n        )\n        (\n            input  wire         reset,\n            input  wire         clk,\n            input  wire         cke,\n            \n            input  wire [{}:0]  in_data,\n            output wire [{}:0]  out_data\n        );\n    \n",
        lut.input_node_size() as i64 - 1,
        lut.output_node_size() as i64 - 1
    );
    let n = lut.n;
    let table_size = lut.table_size();
    for node in 0..lut.output_node_size() {
        if XILINX_DEVICES.contains(&device) && n == 6 {
            let _ = write!(
                os,
                "    \n    // LUT : {node}\n    \n    wire lut_{node}_out;\n    \n    LUT6\n            #(\n                .INIT({table_size}'b{})\n            )\n        i_lut6_{node}\n            (\n                .O  (lut_{node}_out),\n",
                table_bits(lut, node)
            );
            for i in 0..6 {
                let _ = writeln!(
                    os,
                    "                .I{i} (in_data[{}]){}",
                    lut.connection(node, i),
                    if i < 5 { "," } else { "" }
                );
            }
            os.push_str("            );\n\n");
        } else if device == "RTL" {
            let _ = write!(
                os,
                "    \n    // LUT : {node}\n    \n    wire lut_{node}_out;\n    \n    bb_lut\n            #(\n                .N({n}),\n                .INIT({table_size}'b{}),\n                .INIT_REG  (INIT_REG),\n                .DEVICE    (DEVICE)\n            )\n        i_lut_{node}\n            (\n                .in_data({{\n",
                table_bits(lut, node)
            );
            for bit in (1..n).rev() {
                let _ = writeln!(
                    os,
                    "                             in_data[{}],",
                    lut.connection(node, bit)
                );
            }
            let _ = write!(
                os,
                "                             in_data[{}]\n                        }}),\n                .out_data(lut_{node}_out)\n            );\n    \n",
                lut.connection(node, 0)
            );
        } else {
            let _ = write!(
                os,
                "    \n    // LUT : {node}\n    wire [{}:0] lut_{node}_table = {table_size}'b{};\n    wire [{}:0] lut_{node}_select = {{\n",
                table_size - 1,
                table_bits(lut, node),
                n - 1
            );
            for bit in (1..n).rev() {
                let _ = writeln!(
                    os,
                    "                             in_data[{}],",
                    lut.connection(node, bit)
                );
            }
            let _ = write!(
                os,
                "                             in_data[{}]}};\n    \n    wire lut_{node}_out = lut_{node}_table[lut_{node}_select];\n",
                lut.connection(node, 0)
            );
        }
        let _ = write!(
            os,
            "    \n    generate\n    if ( USE_REG ) begin : ff_{node}\n        reg   lut_{node}_ff;\n        always @(posedge clk) begin\n            if ( reset ) begin\n                lut_{node}_ff <= INIT_REG;\n            end\n            else if ( cke ) begin\n                lut_{node}_ff <= lut_{node}_out;\n            end\n        end\n        \n        assign out_data[{node}] = lut_{node}_ff;\n    end\n    else begin : no_ff_{node}\n        assign out_data[{node}] = lut_{node}_out;\n    end\n    endgenerate\n    \n    \n"
        );
    }
    os.push_str("endmodule\n\n");
}

/// `ExportVerilog_LutModelStream`.
fn lut_model_stream(os: &mut String, module_name: &str, lut: &LutTable, device: &str) {
    let _ = write!(
        os,
        "\n\nmodule {module_name}\n        #(\n            parameter USER_WIDTH = 0,\n            parameter USE_REG    = 1,\n            parameter INIT_REG   = 1'bx,\n            parameter DEVICE     = \"RTL\",\n            \n            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1\n        )\n        (\n            input  wire         reset,\n            input  wire         clk,\n            input  wire         cke,\n            \n            input  wire [USER_BITS-1:0]  in_user,\n            input  wire [{:>11}:0]  in_data,\n            input  wire                  in_valid,\n            \n            output wire [USER_BITS-1:0]  out_user,\n            output wire [{:>11}:0]  out_data,\n            output wire                  out_valid\n        );\n    \n    {module_name}_base\n            #(\n                .USE_REG   (USE_REG),\n                .INIT_REG  (INIT_REG),\n                .DEVICE    (DEVICE)\n            )\n        i_{module_name}_base\n            (\n                .reset     (reset),\n                .clk       (clk),\n                .cke       (cke),\n                \n                .in_data   (in_data),\n                .out_data  (out_data)\n            );\n    \n    generate\n    if ( USE_REG ) begin : ff\n        reg   [USER_BITS-1:0]  reg_out_user;\n        reg                    reg_out_valid;\n        always @(posedge clk) begin\n            if ( reset ) begin\n                reg_out_user  <= {{USER_BITS{{1'bx}}}};\n                reg_out_valid <= 1'b0;\n            end\n            else if ( cke ) begin\n                reg_out_user  <= in_user;\n                reg_out_valid <= in_valid;\n            end\n        end\n        assign out_user  = reg_out_user;\n        assign out_valid = reg_out_valid;\n    end\n    else begin : no_ff\n        assign out_user  = in_user;\n        assign out_valid = in_valid;\n    end\n    endgenerate\n    \n    \nendmodule\n\n\n",
        lut.input_node_size() as i64 - 1,
        lut.output_node_size() as i64 - 1
    );
    lut_model(os, &format!("{module_name}_base"), lut, device);
}

/// `ExportVerilog_LutModels`.
fn lut_models(os: &mut String, module_name: &str, layers: &[LutTable], device: &str) {
    let first = &layers[0];
    let last = &layers[layers.len() - 1];
    let _ = write!(
        os,
        "\n\nmodule {module_name}\n        #(\n            parameter USER_WIDTH = 0,\n            parameter USE_REG    = 1,\n            parameter INIT_REG   = 1'bx,\n            parameter DEVICE     = \"RTL\",\n            \n            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1\n        )\n        (\n            input  wire                  reset,\n            input  wire                  clk,\n            input  wire                  cke,\n            \n            input  wire [USER_BITS-1:0]  in_user,\n            input  wire [{:>9}-1:0]  in_data,\n            input  wire                  in_valid,\n            \n            output wire [USER_BITS-1:0]  out_user,\n            output wire [{:>9}-1:0]  out_data,\n            output wire                  out_valid\n        );\n    \n    \n",
        first.input_node_size(),
        last.output_node_size()
    );
    for (i, layer) in layers.iter().enumerate() {
        let sub = format!("{module_name}_sub{i}");
        let _ = write!(
            os,
            "    wire  [USER_BITS-1:0]  layer{i}_user;\n    wire  [{:>9}-1:0]  layer{i}_data;\n    wire                   layer{i}_valid;\n    \n    {sub}\n            #(\n                .USER_WIDTH (USER_WIDTH),\n                .USE_REG    (USE_REG),\n                .INIT_REG   (INIT_REG),\n                .DEVICE     (DEVICE)\n            )\n        i_{sub}\n            (\n                .reset      (reset),\n                .clk        (clk),\n                .cke        (cke),\n                \n",
            layer.output_node_size()
        );
        if i == 0 {
            os.push_str("                .in_user    (in_user),\n                .in_data    (in_data),\n                .in_valid   (in_valid),\n");
        } else {
            let p = i - 1;
            let _ = write!(
                os,
                "                .in_user    (layer{p}_user),\n                .in_data    (layer{p}_data),\n                .in_valid   (layer{p}_valid),\n"
            );
        }
        let _ = write!(
            os,
            "                \n                .out_user   (layer{i}_user),\n                .out_data   (layer{i}_data),\n                .out_valid  (layer{i}_valid)\n             );\n    \n"
        );
    }
    let l = layers.len() - 1;
    let _ = write!(
        os,
        "    assign out_data  = layer{l}_data;\n    assign out_user  = layer{l}_user;\n    assign out_valid = layer{l}_valid;\n    \nendmodule\n\n\n"
    );
    for (i, layer) in layers.iter().enumerate() {
        lut_model_stream(os, &format!("{module_name}_sub{i}"), layer, device);
    }
}

/// `ExportVerilog_LutConvolutionModule`.
fn convolution_module(
    os: &mut String,
    module_name: &str,
    mlp_name: &str,
    in_c: usize,
    out_c: usize,
    n: usize,
    m: usize,
) {
    let _ = write!(
        os,
        "\n\n\nmodule {module_name}\n        #(\n            parameter   USER_WIDTH = 0,\n            parameter   MAX_X_NUM  = 1024,\n            parameter   RAM_TYPE   = \"block\",\n            parameter   INIT_REG   = 1'bx,\n            parameter   DEVICE     = \"rtl\",\n            parameter   S_C  = {in_c},\n            parameter   M_C  = {out_c},\n            parameter   N  = {n},\n            parameter   M  = {m},\n"
    );
    os.push_str(CONVOLUTION_BODY);
    let _ = write!(os, "\n\n    {mlp_name}\n");
    os.push_str(CONVOLUTION_MLP);
}

const CONVOLUTION_BODY: &str = concat!(
    "            parameter   USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1\n",
    "        )\n",
    "        (\n",
    "            input   wire                            reset,\n",
    "            input   wire                            clk,\n",
    "            input   wire                            cke,\n",
    "            \n",
    "            input   wire                            s_img_line_first,\n",
    "            input   wire                            s_img_line_last,\n",
    "            input   wire                            s_img_pixel_first,\n",
    "            input   wire                            s_img_pixel_last,\n",
    "            input   wire                            s_img_de,\n",
    "            input   wire    [USER_BITS-1:0]         s_img_user,\n",
    "            input   wire    [S_C-1:0]               s_img_data,\n",
    "            input   wire                            s_img_valid,\n",
    "            \n",
    "            output  wire                            m_img_line_first,\n",
    "            output  wire                            m_img_line_last,\n",
    "            output  wire                            m_img_pixel_first,\n",
    "            output  wire                            m_img_pixel_last,\n",
    "            output  wire                            m_img_de,\n",
    "            output  wire    [USER_BITS-1:0]         m_img_user,\n",
    "            output  wire    [M_C-1:0]               m_img_data,\n",
    "            output  wire                            m_img_valid\n",
    "        );\n",
    "\n",
    "    localparam  NC = (N-1) / 2;\n",
    "    localparam  MC = (M-1) / 2;\n",
    "    \n",
    "    \n",
    "    wire                            img_blk_line_first;\n",
    "    wire                            img_blk_line_last;\n",
    "    wire                            img_blk_pixel_first;\n",
    "    wire                            img_blk_pixel_last;\n",
    "    wire                            img_blk_de;\n",
    "    wire    [USER_BITS-1:0]         img_blk_user;\n",
    "    wire    [N*M*S_C-1:0]           img_blk_data;\n",
    "    wire                            img_blk_valid;\n",
    "    \n",
    "    jelly_img_blk_buffer\n",
    "            #(\n",
    "                .USER_WIDTH         (USER_WIDTH),\n",
    "                .DATA_WIDTH         (S_C),\n",
    "                .LINE_NUM           (N),\n",
    "                .PIXEL_NUM          (M),\n",
    "                .LINE_CENTER        (NC),\n",
    "                .PIXEL_CENTER       (MC),\n",
    "                .MAX_X_NUM          (MAX_X_NUM),\n",
    "                .RAM_TYPE           (RAM_TYPE),\n",
    "                .BORDER_MODE        (\"CONSTANT\"),\n",
    "                .BORDER_VALUE       ({(N*M){1'b0}})\n",
    "            )\n",
    "        i_img_blk_buffer\n",
    "            (\n",
    "                .reset              (reset),\n",
    "                .clk                (clk),\n",
    "                .cke                (cke),\n",
    "                \n",
    "                .s_img_line_first   (s_img_line_first),\n",
    "                .s_img_line_last    (s_img_line_last),\n",
    "                .s_img_pixel_first  (s_img_pixel_first),\n",
    "                .s_img_pixel_last   (s_img_pixel_last),\n",
    "                .s_img_de           (s_img_de),\n",
    "                .s_img_user         (s_img_user),\n",
    "                .s_img_data         (s_img_data),\n",
    "                .s_img_valid        (s_img_valid),\n",
    "                \n",
    "                .m_img_line_first   (img_blk_line_first),\n",
    "                .m_img_line_last    (img_blk_line_last),\n",
    "                .m_img_pixel_first  (img_blk_pixel_first),\n",
    "                .m_img_pixel_last   (img_blk_pixel_last),\n",
    "                .m_img_de           (img_blk_de),\n",
    "                .m_img_user         (img_blk_user),\n",
    "                .m_img_data         (img_blk_data),\n",
    "                .m_img_valid        (img_blk_valid)\n",
    "            );\n",
    "    \n",
    "    genvar                          i, j, k;\n",
    "    wire    [N*M*S_C-1:0]           img_blk_data_shuffle;\n",
    "    generate\n",
    "    for ( i = 0; i < S_C; i = i+1 ) begin : loop_i\n",
    "        for ( j = 0; j < N; j = j+1 ) begin : loop_j\n",
    "            for ( k = 0; k < M; k = k+1 ) begin : loop_j\n",
    "                assign img_blk_data_shuffle[i*(N*M) + j*M + k] = img_blk_data[(j*M + k)*S_C + i];\n",
    "            end\n",
    "        end\n",
    "    end\n",
    "    endgenerate\n",
    "\n",
);

const CONVOLUTION_MLP: &str = concat!(
    "\n",
    "            #(\n",
    "                .USER_WIDTH (USER_BITS + 5),\n",
    "                .INIT_REG   (INIT_REG),\n",
    "                .DEVICE     (DEVICE)\n",
    "            )\n",
    "        i_mlp\n",
    "            (\n",
    "                .reset      (reset),\n",
    "                .clk        (clk),\n",
    "                .cke        (cke),\n",
    "            \n",
    "                .in_user    ({\n",
    "                                img_blk_user,\n",
    "                                img_blk_line_first,\n",
    "                                img_blk_line_last,\n",
    "                                img_blk_pixel_first,\n",
    "                                img_blk_pixel_last,\n",
    "                                img_blk_de\n",
    "                            }),\n",
    "                .in_data    (img_blk_data_shuffle),\n",
    "                .in_valid   (img_blk_valid),\n",
    "            \n",
    "                .out_user   ({\n",
    "                                m_img_user,\n",
    "                                m_img_line_first,\n",
    "                                m_img_line_last,\n",
    "                                m_img_pixel_first,\n",
    "                                m_img_pixel_last,\n",
    "                                m_img_de\n",
    "                            }),\n",
    "                .out_data   (m_img_data),\n",
    "                .out_valid  (m_img_valid)\n",
    "            );\n",
    "\n",
    "\n",
    "endmodule\n",
);

/// `ExportVerilog_LutCnnLayersAxi4s` (the top module; the convolution
/// modules follow it).
fn cnn_layers_axi4s(os: &mut String, module_name: &str, layers: &[&Filter2dInfo]) {
    let in_c = layers[0].input_shape[0];
    let out_c = layers[layers.len() - 1].output_shape[0];
    let _ = write!(os, "module {module_name}");
    os.push_str(CNN_PARAMETERS);
    let _ = write!(
        os,
        "            parameter   S_TDATA_WIDTH  = {in_c},\n            parameter   M_TDATA_WIDTH  = {out_c}"
    );
    os.push_str(CNN_PORTS);
    os.push_str(CNN_AXI4S);
    let _ = writeln!(os, "    localparam DATA0_WIDTH = {in_c};");
    for (i, layer) in layers.iter().enumerate() {
        let _ = writeln!(
            os,
            "    localparam DATA{}_WIDTH = {};",
            i + 1,
            layer.output_shape[0]
        );
    }
    os.push_str("    \n");
    for i in 0..=layers.len() {
        let _ = write!(
            os,
            "    \n    wire                           img{i}_line_first;\n    wire                           img{i}_line_last;\n    wire                           img{i}_pixel_first;\n    wire                           img{i}_pixel_last;\n    wire                           img{i}_de;\n    wire   [USER_WIDTH-1:0]        img{i}_user;\n    wire   [DATA{i}_WIDTH-1:0]       img{i}_data;\n    wire                           img{i}_valid;\n"
        );
    }
    for (i, layer) in layers.iter().enumerate() {
        os.push_str("\n\n");
        match layer.kind {
            Filter2dKind::Convolution => {
                let _ = write!(
                    os,
                    "    {module_name}_l{i}\n            #(\n                .USER_WIDTH              (USER_WIDTH),\n                .MAX_X_NUM               (MAX_X_NUM),\n                .RAM_TYPE                (RAM_TYPE),\n                .INIT_REG                (INIT_REG),\n                .DEVICE                  (DEVICE)\n            )\n        i_{module_name}_l{i}\n"
                );
            }
            Filter2dKind::MaxPooling => {
                let _ = write!(
                    os,
                    "    jelly_img_dnn_maxpol\n            #(\n                .C                       ({}),\n                .N                       ({}),\n                .M                       ({}),\n                .USER_WIDTH              (USER_WIDTH),\n                .MAX_X_NUM               (MAX_X_NUM),\n                .RAM_TYPE                (RAM_TYPE)\n            )\n        i_i_img_dnn_maxpol_l{i}\n",
                    layer.output_shape[0], layer.filter_w, layer.filter_h
                );
            }
        }
        let j = i + 1;
        let _ = write!(
            os,
            "            (\n                .reset                   (reset),\n                .clk                     (clk),\n                .cke                     (cke),\n                \n                .s_img_line_first        (img{i}_line_first),\n                .s_img_line_last         (img{i}_line_last),\n                .s_img_pixel_first       (img{i}_pixel_first),\n                .s_img_pixel_last        (img{i}_pixel_last),\n                .s_img_de                (img{i}_de),\n                .s_img_user              (img{i}_user),\n                .s_img_data              (img{i}_data),\n                .s_img_valid             (img{i}_valid),\n                \n                .m_img_line_first        (img{j}_line_first),\n                .m_img_line_last         (img{j}_line_last),\n                .m_img_pixel_first       (img{j}_pixel_first),\n                .m_img_pixel_last        (img{j}_pixel_last),\n                .m_img_de                (img{j}_de),\n                .m_img_user              (img{j}_user),\n                .m_img_data              (img{j}_data),\n                .m_img_valid             (img{j}_valid)\n            );\n"
        );
    }
    let l = layers.len();
    let _ = write!(
        os,
        "    \n    \n    assign img0_line_first  = src_img_line_first;\n    assign img0_line_last   = src_img_line_last;\n    assign img0_pixel_first = src_img_pixel_first;\n    assign img0_pixel_last  = src_img_pixel_last;\n    assign img0_de          = src_img_de;\n    assign img0_user        = src_img_user;\n    assign img0_data        = src_img_data;\n    assign img0_valid       = src_img_valid;\n    \n    assign sink_img_line_first  = img{l}_line_first;\n    assign sink_img_line_last   = img{l}_line_last;\n    assign sink_img_pixel_first = img{l}_pixel_first;\n    assign sink_img_pixel_last  = img{l}_pixel_last;\n    assign sink_img_de          = img{l}_de;\n    assign sink_img_user        = img{l}_user;\n    assign sink_img_data        = img{l}_data;\n    assign sink_img_valid       = img{l}_valid;\n    \n    \nendmodule\n\n"
    );
}

const CNN_PARAMETERS: &str = concat!(
    "\n",
    "        #(\n",
    "            parameter   TUSER_WIDTH    = 1,\n",
    "            parameter   IMG_X_WIDTH    = 10,\n",
    "            parameter   IMG_Y_WIDTH    = 9,\n",
    "            parameter   IMG_Y_NUM      = 480,\n",
    "            parameter   MAX_X_NUM      = 1024,\n",
    "            parameter   BLANK_Y_WIDTH  = 8,\n",
    "            parameter   INIT_Y_NUM     = IMG_Y_NUM,\n",
    "            parameter   FIFO_PTR_WIDTH = 9,\n",
    "            parameter   FIFO_RAM_TYPE  = \"block\",\n",
    "            parameter   RAM_TYPE       = \"block\",\n",
    "            parameter   IMG_CKE_BUFG   = 0,\n",
    "            parameter   INIT_REG       = 1'bx,\n",
    "            parameter   DEVICE         = \"rtl\",\n",
);

const CNN_PORTS: &str = concat!(
    "\n",
    "        )\n",
    "        (\n",
    "            input   wire                                reset,\n",
    "            input   wire                                clk,\n",
    "            \n",
    "            input   wire    [BLANK_Y_WIDTH-1:0]         param_blank_num,\n",
    "            \n",
    "            input   wire    [TUSER_WIDTH-1:0]           s_axi4s_tuser,\n",
    "            input   wire                                s_axi4s_tlast,\n",
    "            input   wire    [S_TDATA_WIDTH-1:0]         s_axi4s_tdata,\n",
    "            input   wire                                s_axi4s_tvalid,\n",
    "            output  wire                                s_axi4s_tready,\n",
    "            \n",
    "            output  wire    [TUSER_WIDTH-1:0]           m_axi4s_tuser,\n",
    "            output  wire                                m_axi4s_tlast,\n",
    "            output  wire    [M_TDATA_WIDTH-1:0]         m_axi4s_tdata,\n",
    "            output  wire                                m_axi4s_tvalid,\n",
    "            input   wire                                m_axi4s_tready\n",
    "        );\n",
);

const CNN_AXI4S: &str = concat!(
    "\n",
    "\n",
    "    localparam  USER_WIDTH = TUSER_WIDTH > 1 ? TUSER_WIDTH - 1 : 1;\n",
    "\n",
    "    wire                                cke;\n",
    "    \n",
    "    wire                                src_img_line_first;\n",
    "    wire                                src_img_line_last;\n",
    "    wire                                src_img_pixel_first;\n",
    "    wire                                src_img_pixel_last;\n",
    "    wire                                src_img_de;\n",
    "    wire    [USER_WIDTH-1:0]            src_img_user;\n",
    "    wire    [S_TDATA_WIDTH-1:0]         src_img_data;\n",
    "    wire                                src_img_valid;\n",
    "    \n",
    "    wire                                sink_img_line_first;\n",
    "    wire                                sink_img_line_last;\n",
    "    wire                                sink_img_pixel_first;\n",
    "    wire                                sink_img_pixel_last;\n",
    "    wire                                sink_img_de;\n",
    "    wire    [USER_WIDTH-1:0]            sink_img_user;\n",
    "    wire    [M_TDATA_WIDTH-1:0]         sink_img_data;\n",
    "    wire                                sink_img_valid;\n",
    "    \n",
    "    jelly_axi4s_img\n",
    "            #(\n",
    "                .TUSER_WIDTH            (TUSER_WIDTH),\n",
    "                .S_TDATA_WIDTH          (S_TDATA_WIDTH),\n",
    "                .M_TDATA_WIDTH          (M_TDATA_WIDTH),\n",
    "                .IMG_X_WIDTH            (IMG_X_WIDTH),\n",
    "                .IMG_Y_WIDTH            (IMG_Y_WIDTH),\n",
    "                .IMG_Y_NUM              (IMG_Y_NUM),\n",
    "                .USE_DE                 (1),\n",
    "                .USE_VALID              (1),\n",
    "                .BLANK_Y_WIDTH          (BLANK_Y_WIDTH),\n",
    "                .INIT_Y_NUM             (INIT_Y_NUM),\n",
    "                .FIFO_PTR_WIDTH         (FIFO_PTR_WIDTH),\n",
    "                .FIFO_RAM_TYPE          (FIFO_RAM_TYPE),\n",
    "                .IMG_CKE_BUFG           (IMG_CKE_BUFG)\n",
    "            )\n",
    "        i_axi4s_img\n",
    "            (\n",
    "                .reset                  (reset),\n",
    "                .clk                    (clk),\n",
    "                \n",
    "                .param_blank_num        (param_blank_num),\n",
    "                \n",
    "                .s_axi4s_tuser          (s_axi4s_tuser),\n",
    "                .s_axi4s_tlast          (s_axi4s_tlast),\n",
    "                .s_axi4s_tdata          (s_axi4s_tdata),\n",
    "                .s_axi4s_tvalid         (s_axi4s_tvalid),\n",
    "                .s_axi4s_tready         (s_axi4s_tready),\n",
    "                \n",
    "                .m_axi4s_tuser          (m_axi4s_tuser),\n",
    "                .m_axi4s_tlast          (m_axi4s_tlast),\n",
    "                .m_axi4s_tdata          (m_axi4s_tdata),\n",
    "                .m_axi4s_tvalid         (m_axi4s_tvalid),\n",
    "                .m_axi4s_tready         (m_axi4s_tready),\n",
    "                \n",
    "                \n",
    "                .img_cke                (cke),\n",
    "                \n",
    "                .src_img_line_first     (src_img_line_first),\n",
    "                .src_img_line_last      (src_img_line_last),\n",
    "                .src_img_pixel_first    (src_img_pixel_first),\n",
    "                .src_img_pixel_last     (src_img_pixel_last),\n",
    "                .src_img_de             (src_img_de),\n",
    "                .src_img_user           (src_img_user),\n",
    "                .src_img_data           (src_img_data),\n",
    "                .src_img_valid          (src_img_valid),\n",
    "                \n",
    "                .sink_img_line_first    (sink_img_line_first),\n",
    "                .sink_img_line_last     (sink_img_line_last),\n",
    "                .sink_img_pixel_first   (sink_img_pixel_first),\n",
    "                .sink_img_pixel_last    (sink_img_pixel_last),\n",
    "                .sink_img_de            (sink_img_de),\n",
    "                .sink_img_user          (sink_img_user),\n",
    "                .sink_img_data          (sink_img_data),\n",
    "                .sink_img_valid         (sink_img_valid)\n",
    "            );\n",
    "    \n",
    "    \n",
);

/// `$readmemb` test data of an image classification set (BinaryBrain4
/// `dump_verilog_readmemb_image_classification`): per line the class as
/// `class_digits` binary digits, `_`, then the image pixels in reverse
/// order as `1` (`> 0.5`) or `0`.
pub fn make_verilog_readmemb_image_classification(
    images: &[Vec<f32>],
    labels: &[usize],
    class_digits: usize,
) -> String {
    let mut os = String::new();
    for (image, &label) in images.iter().zip(labels) {
        for i in 0..class_digits {
            os.push(if (label >> (class_digits - 1 - i)) & 1 == 1 {
                '1'
            } else {
                '0'
            });
        }
        os.push('_');
        for &value in image.iter().rev() {
            os.push(if value > 0.5 { '1' } else { '0' });
        }
        os.push('\n');
    }
    os
}
