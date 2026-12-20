// ---------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// ---------------------------------------------------------------------------

// Testbench of the MNIST LUT-Network CNN (the three convolution blocks
// MnistLutCnnCnv0..2 written by examples/mnist_lut_cnn.py, connected as
// BinaryBrain4 samples/verilog/mnist/tb_mnist_lut_cnn/video_mnist_cnn_core.v).
//
// Reads the binary image "cnn_input.txt" ($readmemb: one line per image row,
// the rightmost character is x = 0), streams it as AXI4-Stream frames and
// writes the first output frame (1/4 size, raster order, one "%b" line per
// pixel, MSB = class 9) to "rtl_output.txt". Both files are in the working
// directory.
//
// Defines: IMG_X_NUM, IMG_Y_NUM (image size, default 112), DUMP (write
// tb_mnist_lut_cnn.vcd).


`timescale 1ns / 1ps
`default_nettype none

`ifndef IMG_X_NUM
`define IMG_X_NUM 112
`endif

`ifndef IMG_Y_NUM
`define IMG_Y_NUM 112
`endif


module tb_mnist_lut_cnn();
    localparam RATE = 1000.0/300.0;

    localparam  IMG_X_NUM   = `IMG_X_NUM;
    localparam  IMG_Y_NUM   = `IMG_Y_NUM;
    localparam  OUT_X_NUM   = IMG_X_NUM / 4;
    localparam  OUT_Y_NUM   = IMG_Y_NUM / 4;
    localparam  FRAME_NUM   = 3;                    // frames sent (the first output is checked)
    localparam  CLASS_NUM   = 10;

    localparam  L0_TDATA_WIDTH = 2*36;
    localparam  L1_TDATA_WIDTH = 4*36;
    localparam  L2_TDATA_WIDTH = CLASS_NUM;

    initial begin
`ifdef DUMP
        $dumpfile("tb_mnist_lut_cnn.vcd");
        $dumpvars(0, tb_mnist_lut_cnn);
`endif
        #(RATE * (IMG_X_NUM + 64) * (IMG_Y_NUM + 64) * FRAME_NUM * 2);
        $display("timeout");
        $finish;
    end

    reg     reset = 1'b1;
    initial #(RATE*100) reset = 1'b0;

    reg     clk = 1'b1;
    always #(RATE/2.0)  clk = ~clk;


    // ----------------------------------
    //  source image (AXI4-Stream)
    // ----------------------------------

    reg     [IMG_X_NUM-1:0]     image   [0:IMG_Y_NUM-1];
    initial begin
        $readmemb("cnn_input.txt", image);
    end

    integer     src_frame = 0;
    integer     src_x     = 0;
    integer     src_y     = 0;
    reg         s_axi4s_tuser;
    reg         s_axi4s_tlast;
    reg  [0:0]  s_axi4s_tdata;
    reg         s_axi4s_tvalid;
    wire        s_axi4s_tready;

    always @* begin
        s_axi4s_tvalid = !reset && (src_frame < FRAME_NUM);
        s_axi4s_tuser  = (src_x == 0 && src_y == 0);
        s_axi4s_tlast  = (src_x == IMG_X_NUM-1);
        s_axi4s_tdata  = s_axi4s_tvalid ? image[src_y][src_x] : 1'b0;
    end

    always @(posedge clk) begin
        if ( !reset && s_axi4s_tvalid && s_axi4s_tready ) begin
            src_x <= src_x + 1;
            if ( src_x == IMG_X_NUM-1 ) begin
                src_x <= 0;
                src_y <= src_y + 1;
                if ( src_y == IMG_Y_NUM-1 ) begin
                    src_y     <= 0;
                    src_frame <= src_frame + 1;
                end
            end
        end
    end


    // ----------------------------------
    //  network
    // ----------------------------------

    wire                            axi4s_l0_tuser;
    wire                            axi4s_l0_tlast;
    wire    [L0_TDATA_WIDTH-1:0]    axi4s_l0_tdata;
    wire                            axi4s_l0_tvalid;
    wire                            axi4s_l0_tready;

    MnistLutCnnCnv0
            #(
                .IMG_Y_NUM          (IMG_Y_NUM),
                .INIT_Y_NUM         (IMG_Y_NUM)
            )
        i_MnistLutCnnCnv0
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd3),

                .s_axi4s_tuser      (s_axi4s_tuser),
                .s_axi4s_tlast      (s_axi4s_tlast),
                .s_axi4s_tdata      (s_axi4s_tdata),
                .s_axi4s_tvalid     (s_axi4s_tvalid),
                .s_axi4s_tready     (s_axi4s_tready),

                .m_axi4s_tuser      (axi4s_l0_tuser),
                .m_axi4s_tlast      (axi4s_l0_tlast),
                .m_axi4s_tdata      (axi4s_l0_tdata),
                .m_axi4s_tvalid     (axi4s_l0_tvalid),
                .m_axi4s_tready     (axi4s_l0_tready)
            );

    wire                            axi4s_l1_tuser;
    wire                            axi4s_l1_tlast;
    wire    [L1_TDATA_WIDTH-1:0]    axi4s_l1_tdata;
    wire                            axi4s_l1_tvalid;
    wire                            axi4s_l1_tready;

    MnistLutCnnCnv1
            #(
                .IMG_Y_NUM          (IMG_Y_NUM/2),
                .INIT_Y_NUM         (IMG_Y_NUM/2)
            )
        i_MnistLutCnnCnv1
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd3),

                .s_axi4s_tuser      (axi4s_l0_tuser),
                .s_axi4s_tlast      (axi4s_l0_tlast),
                .s_axi4s_tdata      (axi4s_l0_tdata),
                .s_axi4s_tvalid     (axi4s_l0_tvalid),
                .s_axi4s_tready     (axi4s_l0_tready),

                .m_axi4s_tuser      (axi4s_l1_tuser),
                .m_axi4s_tlast      (axi4s_l1_tlast),
                .m_axi4s_tdata      (axi4s_l1_tdata),
                .m_axi4s_tvalid     (axi4s_l1_tvalid),
                .m_axi4s_tready     (axi4s_l1_tready)
            );

    wire                            m_axi4s_tuser;
    wire                            m_axi4s_tlast;
    wire    [L2_TDATA_WIDTH-1:0]    m_axi4s_tdata;
    wire                            m_axi4s_tvalid;
    wire                            m_axi4s_tready = 1'b1;

    MnistLutCnnCnv2
            #(
                .IMG_Y_NUM          (IMG_Y_NUM/4),
                .INIT_Y_NUM         (IMG_Y_NUM/4)
            )
        i_MnistLutCnnCnv2
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd3),

                .s_axi4s_tuser      (axi4s_l1_tuser),
                .s_axi4s_tlast      (axi4s_l1_tlast),
                .s_axi4s_tdata      (axi4s_l1_tdata),
                .s_axi4s_tvalid     (axi4s_l1_tvalid),
                .s_axi4s_tready     (axi4s_l1_tready),

                .m_axi4s_tuser      (m_axi4s_tuser),
                .m_axi4s_tlast      (m_axi4s_tlast),
                .m_axi4s_tdata      (m_axi4s_tdata),
                .m_axi4s_tvalid     (m_axi4s_tvalid),
                .m_axi4s_tready     (m_axi4s_tready)
            );


    // ----------------------------------
    //  output (the first frame)
    // ----------------------------------

    integer     fd;
    integer     out_frame = -1;
    integer     out_count = 0;
    initial fd = $fopen("rtl_output.txt", "w");

    always @(posedge clk) begin
        if ( !reset && m_axi4s_tvalid && m_axi4s_tready ) begin
            if ( m_axi4s_tuser ) begin
                out_frame = out_frame + 1;
            end
            if ( out_frame == 0 ) begin
                $fdisplay(fd, "%b", m_axi4s_tdata);
                out_count = out_count + 1;
                if ( out_count == OUT_X_NUM * OUT_Y_NUM ) begin
                    $fclose(fd);
                    $display("output = %0d pixels (%0d x %0d)", out_count, OUT_X_NUM, OUT_Y_NUM);
                    $finish;
                end
            end
        end
    end

endmodule


`default_nettype wire


// end of file
