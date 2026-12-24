// Monitor of the bits BD-1 ... BD-NB of M data converters, one group of M columns per clock, the K groups
// in turn: the flags of the groups circulate, so none of them has to be selected. clk is the gated clock
// of the tile, with one edge per group.
// Within a window every bit has to take both values, unless watch marks it as one that need not.
// stuck[g]: some watched bit of a converter of group g kept one value over the last window; valid three
// edges after the last codes of the window.
module bit_monitor #(
    parameter BD   = 8,
    parameter NB   = 4,
    parameter LOGM = 4,
    parameter LOGK = 3
)(
    input  wire                     clk,
    input  wire                     last,          // last inference of the window
    input  wire [(1<<LOGM)*BD-1:0]  y_flat,
    input  wire                     we,            // K clocks: watch of groups 0 ... K-1, each one clock after the codes of its group
    input  wire [(1<<LOGM)*NB-1:0]  w_watch,
    output reg  [(1<<LOGK)-1:0]     stuck
);
    localparam M = (1 << LOGM);
    localparam K = (1 << LOGK);
    localparam B = M * NB;
    reg [B-1:0] y1; reg last1, last2, bad;
    genvar j;
    generate for (j = 0; j < M; j = j + 1) begin : col
        always @(posedge clk) y1[j*NB +: NB] <= y_flat[j*BD+BD-NB +: NB];
    end endgenerate
    // flags of the K groups; the group at hand is at the end
    reg [K*B-1:0] one, zero, watch;
    wire [B-1:0] o = one[K*B-1 -: B] | y1, z = zero[K*B-1 -: B] | ~y1, w = watch[K*B-1 -: B];
    always @(posedge clk) begin
        last1 <= last;
        one   <= {one[(K-1)*B-1:0], o & {B{~last1}}};
        zero  <= {zero[(K-1)*B-1:0], z & {B{~last1}}};
        watch <= {watch[(K-1)*B-1:0], we ? w_watch : w};
        bad   <= |(w & ~(o & z));
        last2 <= last1;
        if (last2) stuck <= {bad, stuck[K-1:1]};
    end
endmodule
