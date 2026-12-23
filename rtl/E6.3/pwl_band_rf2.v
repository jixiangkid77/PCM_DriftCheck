// Piecewise-linear band evaluator that stores only the node values of the band:
// f = node[seg] + (((node[seg+1] - node[seg]) * u) >> UB). With node[k] = base[k] and
// node[k+1] = base[k] + dlt[k] it equals pwl_band_rf.v bit for bit and stores 2^NSL + 1
// words instead of 2 * 2^NSL.
module pwl_band_rf2 #(
    parameter WR   = 17,
    parameter NSL  = 5,   // log2 number of segments
    parameter UB   = 8    // intra-segment fraction bits
)(
    input  wire                 clk,
    input  wire                 we,
    input  wire [NSL:0]         waddr,
    input  wire [WR-1:0]        wnode,
    input  wire [NSL-1:0]       seg,
    input  wire [UB-1:0]        u,
    output wire [WR-1:0]        f_band
);
    reg [WR-1:0] node_m [0:(1<<NSL)];
    always @(posedge clk)
        if (we) node_m[waddr] <= wnode;
    wire [NSL:0]  seg1 = {1'b0, seg} + 1'b1;
    wire [WR-1:0] base = node_m[{1'b0, seg}];
    wire [WR-1:0] nxt  = node_m[seg1];
    wire signed [WR:0]      dlt  = $signed({1'b0, nxt}) - $signed({1'b0, base});
    wire signed [WR+UB+1:0] prod = dlt * $signed({1'b0, u});
    wire signed [WR+UB+1:0] fsum = $signed({2'b00, base, {UB{1'b0}}}) + prod;
    assign f_band = fsum[WR+UB-1:UB];
endmodule
