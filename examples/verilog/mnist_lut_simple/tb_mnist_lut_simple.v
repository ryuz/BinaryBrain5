// ---------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// ---------------------------------------------------------------------------

// Testbench of the MNIST LUT-Network MLP (BinaryBrain4
// samples/verilog/mnist/tb_mnist_lut_simple).
//
// Reads "mnist_test.txt" ($readmemb: 8-bit label _ 784 pixel bits), feeds one
// image per clock to MnistLutSimple, writes every image's output bits to
// "rtl_output.txt" (one "%b" line per image, MSB = class 9) and prints the
// accuracy. Both files are in the working directory.
//
// Defines: DATA_SIZE (images to simulate, default 10000), MEM_SIZE (images
// in mnist_test.txt, default 10000), USE_REG (default 1),
// DUMP (write tb_mnist_lut_simple.vcd).


`timescale 1ns / 1ps
`default_nettype none

`ifndef DATA_SIZE
`define DATA_SIZE 10000
`endif

`ifndef MEM_SIZE
`define MEM_SIZE 10000
`endif

`ifndef USE_REG
`define USE_REG 1
`endif


module tb_mnist_lut_simple();
    localparam RATE = 1000.0/300.0;

    localparam  DATA_SIZE    = `DATA_SIZE;
    localparam  USER_WIDTH   = 8;
    localparam  INPUT_WIDTH  = 28*28;
    localparam  CLASS_NUM    = 10;
    localparam  OUTPUT_WIDTH = CLASS_NUM;

    initial begin
`ifdef DUMP
        $dumpfile("tb_mnist_lut_simple.vcd");
        $dumpvars(2, tb_mnist_lut_simple);
`endif
        #(RATE * (DATA_SIZE + 1000));
        $display("timeout");
        $finish;
    end

    reg     reset = 1'b1;
    initial #(RATE*100) reset = 1'b0;

    reg     clk = 1'b1;
    always #(RATE/2.0)  clk = ~clk;

    wire    cke = 1'b1;


    // input
    reg     [USER_WIDTH+INPUT_WIDTH-1:0]    mem     [0:`MEM_SIZE-1];
    initial begin
        $readmemb("mnist_test.txt", mem);
    end

    integer                                 index = 0;
    wire                                    in_last = (index == DATA_SIZE-1);
    wire        [USER_WIDTH-1:0]            in_user;
    wire        [INPUT_WIDTH-1:0]           in_data;
    reg                                     in_valid = 1'b0;

    assign {in_user, in_data} = in_valid ? mem[index] : {(USER_WIDTH+INPUT_WIDTH){1'b0}};

    always @(posedge clk) begin
        if ( reset ) begin
            index    <= 0;
            in_valid <= 1'b0;
        end
        else begin
            // one image per clock, then stop after the last one
            index    <= index + in_valid;
            in_valid <= in_valid ? !in_last : (index == 0);
        end
    end


    // network
    wire                                out_last;
    wire        [USER_WIDTH-1:0]        out_user;
    wire        [OUTPUT_WIDTH-1:0]      out_data;
    wire                                out_valid;

    MnistLutSimple
            #(
                .USE_REG        (`USE_REG),
                .USER_WIDTH     (1+USER_WIDTH)
            )
        i_MnistLutSimple
            (
                .reset          (reset),
                .clk            (clk),
                .cke            (cke),

                .in_user        ({in_last, in_user}),
                .in_data        (in_data),
                .in_valid       (in_valid),

                .out_user       ({out_last, out_user}),
                .out_data       (out_data),
                .out_valid      (out_valid)
            );


    // output: the class with the most 1 bits (the first one on a tie)
    integer     i;
    integer     max_index;
    always @* begin
        max_index = -1;
        for ( i = CLASS_NUM - 1; i >= 0; i = i - 1 ) begin
            if ( out_data[i] ) begin
                max_index = i;
            end
        end
    end

    integer     fd;
    integer     out_data_counter = 0;
    integer     out_ok_counter   = 0;
    initial fd = $fopen("rtl_output.txt", "w");

    always @(posedge clk) begin
        if ( !reset && out_valid ) begin
            $fdisplay(fd, "%b", out_data);
            out_data_counter = out_data_counter + 1;
            out_ok_counter   = out_ok_counter + (max_index == out_user);
            if ( out_last ) begin
                $fclose(fd);
                $display("accuracy = %0d/%0d", out_ok_counter, out_data_counter);
                $finish;
            end
        end
    end

endmodule


`default_nettype wire


// end of file
