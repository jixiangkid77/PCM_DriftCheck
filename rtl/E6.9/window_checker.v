// Checker of one tile with K = 2^LOGK groups, one group per clock.
//   r = (y_ck << (LOGM - (BC - BD))) - sum(y_j)            units: data code step / 2^LOGM
//   z = (r * a[g] - amp * b[g]) / 2^FA, rounded, saturated   units: width of group g / 2^FZ
//   a[g] = 2^(FA+FZ) / width, b[g] = a[g] * probe residual / mean magnitude of the input codes of the probe
//   amp is negative where the inputs, taken with the signs of the probe, have a negative sum
//   S[g] = running sum of z, Q[g] = running sum of z^2 over a window of WIN inferences, saturated
//   report[g]: |S| > lim_s, Q > lim_q or |z| > lim_z at some inference of the present window
// a and b are written when the probe is read, the three limits once for the tile (its stage of the network).
// Stage 1: adder tree; stage 2: products; stage 3: z; stage 4: accumulators; stage 5: comparison with the limits.
module window_checker #(
    parameter BD   = 8,    // data code width
    parameter BC   = 10,   // checksum code width
    parameter LOGM = 4,
    parameter LOGK = 3,
    parameter WA   = 9,    // mean input code, signed
    parameter WP   = 8,    // a, unsigned
    parameter WB   = 11,   // b, signed
    parameter FA   = 8,    // fraction bits of a (and of b)
    parameter WZ   = 8,    // z, signed
    parameter WS   = 12,   // running sum, signed
    parameter WQ   = 15,   // sum of squares, unsigned
    parameter WIN  = 100
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        en,
    input  wire                        clr,          // starts a window
    input  wire                        test,         // self-test: r is replaced by r_test
    input  wire signed [BD+LOGM:0]     r_test,
    input  wire [LOGK-1:0]             g,
    input  wire signed [BC-1:0]        y_ck,
    input  wire [(1<<LOGM)*BD-1:0]     y_flat,
    input  wire signed [WA-1:0]        amp,
    input  wire                        we,
    input  wire [LOGK-1:0]             waddr,
    input  wire [WP-1:0]               wa,
    input  wire signed [WB-1:0]        wb,
    input  wire                        we_lim,
    input  wire [WS-2:0]               w_lim_s,
    input  wire [WQ-1:0]               w_lim_q,
    input  wire [WZ-2:0]               w_lim_z,      // all ones: no limit on a single inference
    output reg                         valid,
    output reg                         hit,          // group g_out passed a limit at this inference
    output reg  [LOGK-1:0]             g_out,
    output reg  [(1<<LOGK)-1:0]        report
);
    localparam M  = (1 << LOGM);
    localparam K  = (1 << LOGK);
    localparam SH = LOGM - (BC - BD);
    localparam WR = BD + LOGM + 1;
    localparam W1 = WR + WP + 1;
    localparam W2 = WA + WB;
    localparam WD = (W1 > W2 ? W1 : W2) + 1;
    localparam signed [WZ-1:0] ZMAX = {1'b0, {(WZ-1){1'b1}}};

    // stage 1
    integer i;
    reg signed [WR-1:0] s_acc;
    always @* begin
        s_acc = {WR{1'b0}};
        for (i = 0; i < M; i = i + 1)
            s_acc = s_acc + {{(WR-BD){y_flat[i*BD+BD-1]}}, y_flat[i*BD +: BD]};
    end
    wire signed [WR-1:0] ck_ext = {{(WR-BC-SH){y_ck[BC-1]}}, y_ck, {SH{1'b0}}};
    reg signed [WR-1:0] r1;
    reg [LOGK-1:0]      g1, g2, g3;
    reg signed [WA-1:0] amp1;
    reg                 v1, v2, v3;
    always @(posedge clk) if (en) begin r1 <= test ? r_test : ck_ext - s_acc; g1 <= g; amp1 <= amp; end

    // stage 2
    reg [WP-1:0]        a [0:K-1];
    reg signed [WB-1:0] b [0:K-1];
    always @(posedge clk) if (we) begin a[waddr] <= wa; b[waddr] <= wb; end
    reg signed [W1-1:0] p1;
    reg signed [W2-1:0] p2;
    always @(posedge clk) if (v1) begin
        p1 <= r1 * $signed({1'b0, a[g1]});
        p2 <= amp1 * b[g1];
        g2 <= g1;
    end

    // stage 3
    wire signed [WD-1:0] d  = {{(WD-W1){p1[W1-1]}}, p1} - {{(WD-W2){p2[W2-1]}}, p2} + $signed({{(WD-FA){1'b0}}, 1'b1, {(FA-1){1'b0}}});
    wire signed [WD-1:0] ds = d >>> FA;
    reg signed [WZ-1:0] z;
    always @(posedge clk) if (v2) begin
        z  <= ds > $signed({{(WD-WZ){1'b0}}, ZMAX}) ? ZMAX : ds < -$signed({{(WD-WZ){1'b0}}, ZMAX}) ? -ZMAX : ds[WZ-1:0];
        g3 <= g2;
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; end
        else begin v1 <= en; v2 <= v1; v3 <= v2; end

    // stage 4
    localparam WN = $clog2(WIN);
    localparam WE = 2 * WZ - 2;                       // the square of z
    localparam WT = (WQ > WE ? WQ : WE) + 1;
    reg [WS-2:0] lim_s;
    reg [WQ-1:0] lim_q;
    reg [WZ-2:0] lim_z;
    always @(posedge clk) if (we_lim) begin lim_s <= w_lim_s; lim_q <= w_lim_q; lim_z <= w_lim_z; end
    reg signed [WS-1:0] S [0:K-1];
    reg [WQ-1:0]        Q [0:K-1];
    reg [WN-1:0]        n;
    localparam signed [WS:0] SMAX = {2'b00, {(WS-1){1'b1}}};
    wire signed [WS:0]     s_n = (n == 0 ? {(WS+1){1'b0}} : {S[g3][WS-1], S[g3]}) + {{(WS+1-WZ){z[WZ-1]}}, z};
    wire signed [WS-1:0]   s_c = s_n > SMAX ? SMAX[WS-1:0] : s_n < -SMAX ? -SMAX[WS-1:0] : s_n[WS-1:0];
    wire [WZ-2:0]          m   = z[WZ-1] ? -z[WZ-2:0] : z[WZ-2:0];
    wire [WE-1:0]          sq  = m * m;
    wire [WT-1:0]          q_n = (n == 0 ? {WT{1'b0}} : {{(WT-WQ){1'b0}}, Q[g3]}) + {{(WT-WE){1'b0}}, sq};
    wire [WQ-1:0]          q_c = |q_n[WT-1:WQ] ? {WQ{1'b1}} : q_n[WQ-1:0];
    always @(posedge clk) if (v3) begin S[g3] <= s_c; Q[g3] <= q_c; end

    // stage 5: the sums just written; a group comes back after K clocks
    reg [LOGK-1:0]      g4;
    reg                 v4, first, big;
    always @(posedge clk) if (v3) begin g4 <= g3; first <= (n == 0); big <= (m > lim_z); end
    wire [WS-2:0]       s_a = S[g4][WS-1] ? -S[g4][WS-2:0] : S[g4][WS-2:0];
    wire over = (s_a > lim_s) | (Q[g4] > lim_q) | big;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin n <= {WN{1'b0}}; v4 <= 1'b0; valid <= 1'b0; hit <= 1'b0; g_out <= {LOGK{1'b0}}; report <= {K{1'b0}}; end
        else begin
            v4 <= v3; valid <= v4;
            if (clr) begin n <= {WN{1'b0}}; report <= {K{1'b0}}; end
            else begin
                if (v3 & (g3 == K - 1)) n <= (n == WIN - 1) ? {WN{1'b0}} : n + 1'b1;
                if (v4) begin hit <= over; g_out <= g4; report[g4] <= (~first & report[g4]) | over; end
            end
        end
endmodule
