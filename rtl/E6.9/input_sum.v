// Mean input code of a tile with the signs of the probe: NP input codes per clock, 2^LOGR codes in all, rounded.
// Codes are in two's complement: 0 to 255 for inputs that are never negative, -127 to 127 for inputs with both signs.
module input_sum #(
    parameter BX   = 9,
    parameter LOGR = 7,
    parameter NP   = 8
)(
    input  wire                 clk,
    input  wire                 en,
    input  wire                 first,
    input  wire [NP*BX-1:0]     x,
    input  wire [NP-1:0]        neg,      // the probe is negative in this row
    output wire signed [BX-1:0] amp
);
    integer i;
    reg signed [BX+LOGR-1:0] s, acc;
    always @* begin
        s = {(BX+LOGR){1'b0}};
        for (i = 0; i < NP; i = i + 1)
            s = s + ({{LOGR{x[i*BX+BX-1]}}, x[i*BX +: BX]} ^ {(BX+LOGR){neg[i]}}) + {{(BX+LOGR-1){1'b0}}, neg[i]};
    end
    always @(posedge clk) if (en) acc <= first ? s + (1 << (LOGR-1)) : acc + s;
    assign amp = acc[BX+LOGR-1:LOGR];
endmodule
