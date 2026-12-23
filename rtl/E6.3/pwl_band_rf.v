// Piecewise-linear band evaluator with a writable coefficient table:
// f = base[seg] + ((dlt[seg] * u) >> UB), the arithmetic of pwl_band.v. The table holds
// the band of one array (theta0 times the array's own rho(t)) and is written once after
// programming, one segment per write.
module pwl_band_rf #(
    parameter WR   = 17,
    parameter NSL  = 5,   // log2 number of segments
    parameter UB   = 8    // intra-segment fraction bits
)(
    input  wire                 clk,
    input  wire                 we,
    input  wire [NSL-1:0]       waddr,
    input  wire [WR-1:0]        wbase,
    input  wire signed [WR-1:0] wdlt,
    input  wire [NSL-1:0]       seg,
    input  wire [UB-1:0]        u,
    output wire [WR-1:0]        f_band
);
    reg [WR-1:0]        base_m [0:(1<<NSL)-1];
    reg signed [WR-1:0] dlt_m  [0:(1<<NSL)-1];
    always @(posedge clk)
        if (we) begin
            base_m[waddr] <= wbase;
            dlt_m[waddr]  <= wdlt;
        end
    wire [WR-1:0]        base = base_m[seg];
    wire signed [WR-1:0] dlt  = dlt_m[seg];
    wire signed [WR+UB:0] prod = dlt * $signed({1'b0, u});
    wire signed [WR+UB:0] fsum = $signed({1'b0, base, {UB{1'b0}}}) + prod;
    assign f_band = fsum[WR+UB-1:UB];
endmodule
