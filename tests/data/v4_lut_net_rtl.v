

module LutNet
        #(
            parameter USER_WIDTH = 0,
            parameter USE_REG    = 1,
            parameter INIT_REG   = 1'bx,
            parameter DEVICE     = "RTL",
            
            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1
        )
        (
            input  wire                  reset,
            input  wire                  clk,
            input  wire                  cke,
            
            input  wire [USER_BITS-1:0]  in_user,
            input  wire [       16-1:0]  in_data,
            input  wire                  in_valid,
            
            output wire [USER_BITS-1:0]  out_user,
            output wire [        2-1:0]  out_data,
            output wire                  out_valid
        );
    
    
    wire  [USER_BITS-1:0]  layer0_user;
    wire  [       12-1:0]  layer0_data;
    wire                   layer0_valid;
    
    LutNet_sub0
            #(
                .USER_WIDTH (USER_WIDTH),
                .USE_REG    (USE_REG),
                .INIT_REG   (INIT_REG),
                .DEVICE     (DEVICE)
            )
        i_LutNet_sub0
            (
                .reset      (reset),
                .clk        (clk),
                .cke        (cke),
                
                .in_user    (in_user),
                .in_data    (in_data),
                .in_valid   (in_valid),
                
                .out_user   (layer0_user),
                .out_data   (layer0_data),
                .out_valid  (layer0_valid)
             );
    
    wire  [USER_BITS-1:0]  layer1_user;
    wire  [        6-1:0]  layer1_data;
    wire                   layer1_valid;
    
    LutNet_sub1
            #(
                .USER_WIDTH (USER_WIDTH),
                .USE_REG    (USE_REG),
                .INIT_REG   (INIT_REG),
                .DEVICE     (DEVICE)
            )
        i_LutNet_sub1
            (
                .reset      (reset),
                .clk        (clk),
                .cke        (cke),
                
                .in_user    (layer0_user),
                .in_data    (layer0_data),
                .in_valid   (layer0_valid),
                
                .out_user   (layer1_user),
                .out_data   (layer1_data),
                .out_valid  (layer1_valid)
             );
    
    wire  [USER_BITS-1:0]  layer2_user;
    wire  [        2-1:0]  layer2_data;
    wire                   layer2_valid;
    
    LutNet_sub2
            #(
                .USER_WIDTH (USER_WIDTH),
                .USE_REG    (USE_REG),
                .INIT_REG   (INIT_REG),
                .DEVICE     (DEVICE)
            )
        i_LutNet_sub2
            (
                .reset      (reset),
                .clk        (clk),
                .cke        (cke),
                
                .in_user    (layer1_user),
                .in_data    (layer1_data),
                .in_valid   (layer1_valid),
                
                .out_user   (layer2_user),
                .out_data   (layer2_data),
                .out_valid  (layer2_valid)
             );
    
    assign out_data  = layer2_data;
    assign out_user  = layer2_user;
    assign out_valid = layer2_valid;
    
endmodule




module LutNet_sub0
        #(
            parameter USER_WIDTH = 0,
            parameter USE_REG    = 1,
            parameter INIT_REG   = 1'bx,
            parameter DEVICE     = "RTL",
            
            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [USER_BITS-1:0]  in_user,
            input  wire [         15:0]  in_data,
            input  wire                  in_valid,
            
            output wire [USER_BITS-1:0]  out_user,
            output wire [         11:0]  out_data,
            output wire                  out_valid
        );
    
    LutNet_sub0_base
            #(
                .USE_REG   (USE_REG),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_LutNet_sub0_base
            (
                .reset     (reset),
                .clk       (clk),
                .cke       (cke),
                
                .in_data   (in_data),
                .out_data  (out_data)
            );
    
    generate
    if ( USE_REG ) begin : ff
        reg   [USER_BITS-1:0]  reg_out_user;
        reg                    reg_out_valid;
        always @(posedge clk) begin
            if ( reset ) begin
                reg_out_user  <= {USER_BITS{1'bx}};
                reg_out_valid <= 1'b0;
            end
            else if ( cke ) begin
                reg_out_user  <= in_user;
                reg_out_valid <= in_valid;
            end
        end
        assign out_user  = reg_out_user;
        assign out_valid = reg_out_valid;
    end
    else begin : no_ff
        assign out_user  = in_user;
        assign out_valid = in_valid;
    end
    endgenerate
    
    
endmodule




module LutNet_sub0_base
        #(
            parameter USE_REG  = 1,
            parameter INIT_REG = 1'bx,
            parameter DEVICE   = "RTL"
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [15:0]  in_data,
            output wire [11:0]  out_data
        );
    
    
    // LUT : 0
    
    wire lut_0_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b0000110000001100010111110100010111001100110011001101110111011101),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_0
            (
                .in_data({
                             in_data[4],
                             in_data[6],
                             in_data[2],
                             in_data[1],
                             in_data[11],
                             in_data[8]
                        }),
                .out_data(lut_0_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_0
        reg   lut_0_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_0_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_0_ff <= lut_0_out;
            end
        end
        
        assign out_data[0] = lut_0_ff;
    end
    else begin : no_ff_0
        assign out_data[0] = lut_0_out;
    end
    endgenerate
    
    
    
    // LUT : 1
    
    wire lut_1_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1101100100000000111110110001001011011101000100011111111100111011),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_1
            (
                .in_data({
                             in_data[12],
                             in_data[13],
                             in_data[14],
                             in_data[9],
                             in_data[7],
                             in_data[0]
                        }),
                .out_data(lut_1_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_1
        reg   lut_1_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_1_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_1_ff <= lut_1_out;
            end
        end
        
        assign out_data[1] = lut_1_ff;
    end
    else begin : no_ff_1
        assign out_data[1] = lut_1_out;
    end
    endgenerate
    
    
    
    // LUT : 2
    
    wire lut_2_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1111111110101101110011000000010011111010101111000111000000110000),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_2
            (
                .in_data({
                             in_data[11],
                             in_data[7],
                             in_data[5],
                             in_data[10],
                             in_data[3],
                             in_data[15]
                        }),
                .out_data(lut_2_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_2
        reg   lut_2_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_2_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_2_ff <= lut_2_out;
            end
        end
        
        assign out_data[2] = lut_2_ff;
    end
    else begin : no_ff_2
        assign out_data[2] = lut_2_out;
    end
    endgenerate
    
    
    
    // LUT : 3
    
    wire lut_3_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b0000000010110000101110000011000011111000111110101111101010111010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_3
            (
                .in_data({
                             in_data[1],
                             in_data[0],
                             in_data[4],
                             in_data[14],
                             in_data[12],
                             in_data[6]
                        }),
                .out_data(lut_3_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_3
        reg   lut_3_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_3_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_3_ff <= lut_3_out;
            end
        end
        
        assign out_data[3] = lut_3_ff;
    end
    else begin : no_ff_3
        assign out_data[3] = lut_3_out;
    end
    endgenerate
    
    
    
    // LUT : 4
    
    wire lut_4_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1111111111111010101111100011001111111110000000000111000000010000),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_4
            (
                .in_data({
                             in_data[15],
                             in_data[7],
                             in_data[13],
                             in_data[2],
                             in_data[9],
                             in_data[8]
                        }),
                .out_data(lut_4_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_4
        reg   lut_4_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_4_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_4_ff <= lut_4_out;
            end
        end
        
        assign out_data[4] = lut_4_ff;
    end
    else begin : no_ff_4
        assign out_data[4] = lut_4_out;
    end
    endgenerate
    
    
    
    // LUT : 5
    
    wire lut_5_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1010111010101010100010111000101010001110100010100000111110001010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_5
            (
                .in_data({
                             in_data[14],
                             in_data[6],
                             in_data[5],
                             in_data[0],
                             in_data[1],
                             in_data[4]
                        }),
                .out_data(lut_5_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_5
        reg   lut_5_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_5_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_5_ff <= lut_5_out;
            end
        end
        
        assign out_data[5] = lut_5_ff;
    end
    else begin : no_ff_5
        assign out_data[5] = lut_5_out;
    end
    endgenerate
    
    
    
    // LUT : 6
    
    wire lut_6_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1111110111000000110000001000000011111111111010111100010010000000),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_6
            (
                .in_data({
                             in_data[15],
                             in_data[5],
                             in_data[12],
                             in_data[10],
                             in_data[11],
                             in_data[3]
                        }),
                .out_data(lut_6_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_6
        reg   lut_6_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_6_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_6_ff <= lut_6_out;
            end
        end
        
        assign out_data[6] = lut_6_ff;
    end
    else begin : no_ff_6
        assign out_data[6] = lut_6_out;
    end
    endgenerate
    
    
    
    // LUT : 7
    
    wire lut_7_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b0100000001000000010011000100110001010101000000011101111101011111),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_7
            (
                .in_data({
                             in_data[6],
                             in_data[7],
                             in_data[0],
                             in_data[9],
                             in_data[2],
                             in_data[1]
                        }),
                .out_data(lut_7_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_7
        reg   lut_7_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_7_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_7_ff <= lut_7_out;
            end
        end
        
        assign out_data[7] = lut_7_ff;
    end
    else begin : no_ff_7
        assign out_data[7] = lut_7_out;
    end
    endgenerate
    
    
    
    // LUT : 8
    
    wire lut_8_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1111111110000000001110110000000010111111101011100011101100000010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_8
            (
                .in_data({
                             in_data[3],
                             in_data[6],
                             in_data[8],
                             in_data[4],
                             in_data[14],
                             in_data[13]
                        }),
                .out_data(lut_8_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_8
        reg   lut_8_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_8_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_8_ff <= lut_8_out;
            end
        end
        
        assign out_data[8] = lut_8_ff;
    end
    else begin : no_ff_8
        assign out_data[8] = lut_8_out;
    end
    endgenerate
    
    
    
    // LUT : 9
    
    wire lut_9_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1010101010101111100011100100110100000010000011111000111110001111),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_9
            (
                .in_data({
                             in_data[5],
                             in_data[10],
                             in_data[9],
                             in_data[7],
                             in_data[11],
                             in_data[1]
                        }),
                .out_data(lut_9_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_9
        reg   lut_9_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_9_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_9_ff <= lut_9_out;
            end
        end
        
        assign out_data[9] = lut_9_ff;
    end
    else begin : no_ff_9
        assign out_data[9] = lut_9_out;
    end
    endgenerate
    
    
    
    // LUT : 10
    
    wire lut_10_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1110110000000000110011000000000001101110001000101100111100001010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_10
            (
                .in_data({
                             in_data[5],
                             in_data[6],
                             in_data[12],
                             in_data[0],
                             in_data[2],
                             in_data[15]
                        }),
                .out_data(lut_10_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_10
        reg   lut_10_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_10_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_10_ff <= lut_10_out;
            end
        end
        
        assign out_data[10] = lut_10_ff;
    end
    else begin : no_ff_10
        assign out_data[10] = lut_10_out;
    end
    endgenerate
    
    
    
    // LUT : 11
    
    wire lut_11_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1110111111111100110000001100100011001100110001001000000010110000),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_11
            (
                .in_data({
                             in_data[3],
                             in_data[4],
                             in_data[1],
                             in_data[7],
                             in_data[14],
                             in_data[13]
                        }),
                .out_data(lut_11_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_11
        reg   lut_11_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_11_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_11_ff <= lut_11_out;
            end
        end
        
        assign out_data[11] = lut_11_ff;
    end
    else begin : no_ff_11
        assign out_data[11] = lut_11_out;
    end
    endgenerate
    
    
endmodule



module LutNet_sub1
        #(
            parameter USER_WIDTH = 0,
            parameter USE_REG    = 1,
            parameter INIT_REG   = 1'bx,
            parameter DEVICE     = "RTL",
            
            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [USER_BITS-1:0]  in_user,
            input  wire [         11:0]  in_data,
            input  wire                  in_valid,
            
            output wire [USER_BITS-1:0]  out_user,
            output wire [          5:0]  out_data,
            output wire                  out_valid
        );
    
    LutNet_sub1_base
            #(
                .USE_REG   (USE_REG),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_LutNet_sub1_base
            (
                .reset     (reset),
                .clk       (clk),
                .cke       (cke),
                
                .in_data   (in_data),
                .out_data  (out_data)
            );
    
    generate
    if ( USE_REG ) begin : ff
        reg   [USER_BITS-1:0]  reg_out_user;
        reg                    reg_out_valid;
        always @(posedge clk) begin
            if ( reset ) begin
                reg_out_user  <= {USER_BITS{1'bx}};
                reg_out_valid <= 1'b0;
            end
            else if ( cke ) begin
                reg_out_user  <= in_user;
                reg_out_valid <= in_valid;
            end
        end
        assign out_user  = reg_out_user;
        assign out_valid = reg_out_valid;
    end
    else begin : no_ff
        assign out_user  = in_user;
        assign out_valid = in_valid;
    end
    endgenerate
    
    
endmodule




module LutNet_sub1_base
        #(
            parameter USE_REG  = 1,
            parameter INIT_REG = 1'bx,
            parameter DEVICE   = "RTL"
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [11:0]  in_data,
            output wire [5:0]  out_data
        );
    
    
    // LUT : 0
    
    wire lut_0_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b0101010011010101),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_0
            (
                .in_data({
                             in_data[2],
                             in_data[1],
                             in_data[11],
                             in_data[8]
                        }),
                .out_data(lut_0_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_0
        reg   lut_0_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_0_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_0_ff <= lut_0_out;
            end
        end
        
        assign out_data[0] = lut_0_ff;
    end
    else begin : no_ff_0
        assign out_data[0] = lut_0_out;
    end
    endgenerate
    
    
    
    // LUT : 1
    
    wire lut_1_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b1111101010110010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_1
            (
                .in_data({
                             in_data[7],
                             in_data[0],
                             in_data[4],
                             in_data[6]
                        }),
                .out_data(lut_1_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_1
        reg   lut_1_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_1_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_1_ff <= lut_1_out;
            end
        end
        
        assign out_data[1] = lut_1_ff;
    end
    else begin : no_ff_1
        assign out_data[1] = lut_1_out;
    end
    endgenerate
    
    
    
    // LUT : 2
    
    wire lut_2_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b0010001100000011),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_2
            (
                .in_data({
                             in_data[5],
                             in_data[3],
                             in_data[10],
                             in_data[9]
                        }),
                .out_data(lut_2_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_2
        reg   lut_2_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_2_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_2_ff <= lut_2_out;
            end
        end
        
        assign out_data[2] = lut_2_ff;
    end
    else begin : no_ff_2
        assign out_data[2] = lut_2_out;
    end
    endgenerate
    
    
    
    // LUT : 3
    
    wire lut_3_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b1100111000110100),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_3
            (
                .in_data({
                             in_data[2],
                             in_data[0],
                             in_data[10],
                             in_data[8]
                        }),
                .out_data(lut_3_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_3
        reg   lut_3_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_3_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_3_ff <= lut_3_out;
            end
        end
        
        assign out_data[3] = lut_3_ff;
    end
    else begin : no_ff_3
        assign out_data[3] = lut_3_out;
    end
    endgenerate
    
    
    
    // LUT : 4
    
    wire lut_4_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b1011101010101010),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_4
            (
                .in_data({
                             in_data[5],
                             in_data[11],
                             in_data[9],
                             in_data[4]
                        }),
                .out_data(lut_4_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_4
        reg   lut_4_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_4_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_4_ff <= lut_4_out;
            end
        end
        
        assign out_data[4] = lut_4_ff;
    end
    else begin : no_ff_4
        assign out_data[4] = lut_4_out;
    end
    endgenerate
    
    
    
    // LUT : 5
    
    wire lut_5_out;
    
    bb_lut
            #(
                .N(4),
                .INIT(16'b1111100011010100),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_5
            (
                .in_data({
                             in_data[1],
                             in_data[7],
                             in_data[3],
                             in_data[6]
                        }),
                .out_data(lut_5_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_5
        reg   lut_5_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_5_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_5_ff <= lut_5_out;
            end
        end
        
        assign out_data[5] = lut_5_ff;
    end
    else begin : no_ff_5
        assign out_data[5] = lut_5_out;
    end
    endgenerate
    
    
endmodule



module LutNet_sub2
        #(
            parameter USER_WIDTH = 0,
            parameter USE_REG    = 1,
            parameter INIT_REG   = 1'bx,
            parameter DEVICE     = "RTL",
            
            parameter USER_BITS  = USER_WIDTH > 0 ? USER_WIDTH : 1
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [USER_BITS-1:0]  in_user,
            input  wire [          5:0]  in_data,
            input  wire                  in_valid,
            
            output wire [USER_BITS-1:0]  out_user,
            output wire [          1:0]  out_data,
            output wire                  out_valid
        );
    
    LutNet_sub2_base
            #(
                .USE_REG   (USE_REG),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_LutNet_sub2_base
            (
                .reset     (reset),
                .clk       (clk),
                .cke       (cke),
                
                .in_data   (in_data),
                .out_data  (out_data)
            );
    
    generate
    if ( USE_REG ) begin : ff
        reg   [USER_BITS-1:0]  reg_out_user;
        reg                    reg_out_valid;
        always @(posedge clk) begin
            if ( reset ) begin
                reg_out_user  <= {USER_BITS{1'bx}};
                reg_out_valid <= 1'b0;
            end
            else if ( cke ) begin
                reg_out_user  <= in_user;
                reg_out_valid <= in_valid;
            end
        end
        assign out_user  = reg_out_user;
        assign out_valid = reg_out_valid;
    end
    else begin : no_ff
        assign out_user  = in_user;
        assign out_valid = in_valid;
    end
    endgenerate
    
    
endmodule




module LutNet_sub2_base
        #(
            parameter USE_REG  = 1,
            parameter INIT_REG = 1'bx,
            parameter DEVICE   = "RTL"
        )
        (
            input  wire         reset,
            input  wire         clk,
            input  wire         cke,
            
            input  wire [5:0]  in_data,
            output wire [1:0]  out_data
        );
    
    
    // LUT : 0
    
    wire lut_0_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1100110011001101010111110101010111001010111011100100010011010100),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_0
            (
                .in_data({
                             in_data[4],
                             in_data[0],
                             in_data[2],
                             in_data[1],
                             in_data[5],
                             in_data[3]
                        }),
                .out_data(lut_0_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_0
        reg   lut_0_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_0_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_0_ff <= lut_0_out;
            end
        end
        
        assign out_data[0] = lut_0_ff;
    end
    else begin : no_ff_0
        assign out_data[0] = lut_0_out;
    end
    endgenerate
    
    
    
    // LUT : 1
    
    wire lut_1_out;
    
    bb_lut
            #(
                .N(6),
                .INIT(64'b1111111100110010111110010001000111010000101100000000100000001000),
                .INIT_REG  (INIT_REG),
                .DEVICE    (DEVICE)
            )
        i_lut_1
            (
                .in_data({
                             in_data[1],
                             in_data[0],
                             in_data[5],
                             in_data[3],
                             in_data[2],
                             in_data[4]
                        }),
                .out_data(lut_1_out)
            );
    
    
    generate
    if ( USE_REG ) begin : ff_1
        reg   lut_1_ff;
        always @(posedge clk) begin
            if ( reset ) begin
                lut_1_ff <= INIT_REG;
            end
            else if ( cke ) begin
                lut_1_ff <= lut_1_out;
            end
        end
        
        assign out_data[1] = lut_1_ff;
    end
    else begin : no_ff_1
        assign out_data[1] = lut_1_out;
    end
    endgenerate
    
    
endmodule

