// ---------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// ---------------------------------------------------------------------------

// Testbench of the MNIST segmentation and classification (the modules
// MnistConv, MnistClassification and MnistSegmentation written by
// examples/mnist_segmentation_and_classification.py, connected as BinaryBrain4
// samples/verilog/mnist/tb_mnist_segmentation_and_classification/
// video_mnist_segmentation_and_classification.v).
//
// Reads the binary image "segcls_input.txt" ($readmemb: one line per image row,
// the rightmost character is x = 0), streams it as AXI4-Stream frames and
// writes the first output frame (the same size, raster order, one "%b" line
// per pixel: the segmentation bit, then the 10 class bits) to "rtl_output.txt". Both files are in the
// working directory.
//
// Defines: IMG_X_NUM, IMG_Y_NUM (image size, default 84), DUMP (write
// tb_mnist_segmentation_and_classification.vcd).


`timescale 1ns / 1ps
`default_nettype none

`ifndef IMG_X_NUM
`define IMG_X_NUM 84
`endif

`ifndef IMG_Y_NUM
`define IMG_Y_NUM 84
`endif


module tb_mnist_segmentation_and_classification();
    localparam RATE = 1000.0/300.0;

    localparam  IMG_X_NUM   = `IMG_X_NUM;
    localparam  IMG_Y_NUM   = `IMG_Y_NUM;
    localparam  OUT_X_NUM   = IMG_X_NUM;
    localparam  OUT_Y_NUM   = IMG_Y_NUM;
    localparam  FRAME_NUM   = 3;                    // frames sent (the first output is checked)
    localparam  CLASS_NUM   = 10;

    initial begin
`ifdef DUMP
        $dumpfile("tb_mnist_segmentation_and_classification.vcd");
        $dumpvars(0, tb_mnist_segmentation_and_classification);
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
        $readmemb("segcls_input.txt", image);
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

    wire                            axi4s_cnv_tuser;
    wire                            axi4s_cnv_tlast;
    wire    [36-1:0]                axi4s_cnv_tdata;
    wire                            axi4s_cnv_tvalid;
    wire                            axi4s_cnv_tready;

    MnistConv
            #(
                .IMG_Y_NUM          (IMG_Y_NUM),
                .INIT_Y_NUM         (IMG_Y_NUM)
            )
        i_MnistConv
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd58),

                .s_axi4s_tuser      (s_axi4s_tuser),
                .s_axi4s_tlast      (s_axi4s_tlast),
                .s_axi4s_tdata      (s_axi4s_tdata),
                .s_axi4s_tvalid     (s_axi4s_tvalid),
                .s_axi4s_tready     (s_axi4s_tready),

                .m_axi4s_tuser      (axi4s_cnv_tuser),
                .m_axi4s_tlast      (axi4s_cnv_tlast),
                .m_axi4s_tdata      (axi4s_cnv_tdata),
                .m_axi4s_tvalid     (axi4s_cnv_tvalid),
                .m_axi4s_tready     (axi4s_cnv_tready)
            );

    wire                            m_axi4s_tuser;
    wire                            m_axi4s_tlast;
    wire    [CLASS_NUM-1:0]         axi4s_cls_tdata;
    wire    [0:0]                   axi4s_seg_tdata;
    wire    [CLASS_NUM:0]           m_axi4s_tdata = {axi4s_seg_tdata, axi4s_cls_tdata};
    wire                            m_axi4s_tvalid;
    wire                            m_axi4s_tready = 1'b1;

    MnistClassification
            #(
                .IMG_Y_NUM          (IMG_Y_NUM),
                .INIT_Y_NUM         (IMG_Y_NUM)
            )
        i_MnistClassification
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd0),

                .s_axi4s_tuser      (axi4s_cnv_tuser),
                .s_axi4s_tlast      (axi4s_cnv_tlast),
                .s_axi4s_tdata      (axi4s_cnv_tdata),
                .s_axi4s_tvalid     (axi4s_cnv_tvalid),
                .s_axi4s_tready     (axi4s_cnv_tready),

                .m_axi4s_tuser      (m_axi4s_tuser),
                .m_axi4s_tlast      (m_axi4s_tlast),
                .m_axi4s_tdata      (axi4s_cls_tdata),
                .m_axi4s_tvalid     (m_axi4s_tvalid),
                .m_axi4s_tready     (m_axi4s_tready)
            );

    // runs in step with MnistClassification (as BinaryBrain4)
    MnistSegmentation
            #(
                .IMG_Y_NUM          (IMG_Y_NUM),
                .INIT_Y_NUM         (IMG_Y_NUM)
            )
        i_MnistSegmentation
            (
                .reset              (reset),
                .clk                (clk),
                .param_blank_num    (8'd0),

                .s_axi4s_tuser      (1'b0),
                .s_axi4s_tlast      (axi4s_cnv_tlast),
                .s_axi4s_tdata      (axi4s_cnv_tdata),
                .s_axi4s_tvalid     (axi4s_cnv_tvalid),
                .s_axi4s_tready     (),

                .m_axi4s_tuser      (),
                .m_axi4s_tlast      (),
                .m_axi4s_tdata      (axi4s_seg_tdata),
                .m_axi4s_tvalid     (),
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
