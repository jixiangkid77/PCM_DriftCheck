// Mean input code of a tile: NP input codes per clock, 2^LOGR codes in all, rounded.
module input_sum #(
    parameter BX   = 8,
    parameter LOGR = 7,
    parameter NP   = 8
)(
    input  wire               clk,
    input  wire               en,
    input  wire               first,
    input  wire [NP*BX-1:0]   x,
    output wire [BX-1:0]      amp
);
    integer i;
    reg [BX+LOGR-1:0] s, acc;
    always @* begin
        s = {(BX+LOGR){1'b0}};
        for (i = 0; i < NP; i = i + 1) s = s + {{LOGR{1'b0}}, x[i*BX +: BX]};
    end
    always @(posedge clk) if (en) acc <= first ? s + (1 << (LOGR-1)) : acc + s;
    assign amp = acc[BX+LOGR-1:LOGR];
endmodule
