// Checker of one tile with K = 2^LOGK groups, one group per clock, probe-corrected.
//   r = (y_ck << (LOGM - (BC - BD))) - sum(y_j)           units: data code step / 2^LOGM
//   u = r - amp * coef[g], with FU fraction bits          coef: probe residual of group g over the
//                                                         mean input code of the probe
//   alarm: |u| > t_band, or a two-sided CUSUM of u with reference t_ref above t_cus
// coef, t_band, t_ref and t_cus are written when the probe is read; clr empties the CUSUM and
// starts a new decision window.
// Stage 1: adder tree and multiplier; stage 2: correction; stage 3: comparison and CUSUM update.
// PRB = 0 drops the correction, CUS = 0 the CUSUM, DEC = 0 the decision on WIN inferences.
module probe_checker #(
    parameter BD   = 8,    // data code width
    parameter BC   = 10,   // checksum code width
    parameter LOGM = 4,
    parameter LOGK = 3,
    parameter WA   = 8,    // mean input code
    parameter WQ   = 12,   // coefficient, signed
    parameter FQ   = 7,    // fraction bits of the coefficient
    parameter FU   = 1,    // fraction bits of u and of the limits
    parameter WT   = 10,   // limits and CUSUM state, unsigned
    parameter PRB  = 1,
    parameter CUS  = 1,
    parameter DEC  = 1,
    parameter WIN  = 100,  // inferences per decision
    parameter KDEC = 7     // alarms of a group that report it
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        en,
    input  wire                        clr,
    input  wire [LOGK-1:0]             g,
    input  wire signed [BC-1:0]        y_ck,
    input  wire [(1<<LOGM)*BD-1:0]     y_flat,
    input  wire [WA-1:0]               amp,
    input  wire                        we_coef,
    input  wire [LOGK-1:0]             waddr,
    input  wire signed [WQ-1:0]        wcoef,
    input  wire                        we_lim,
    input  wire [WT-1:0]               w_band,
    input  wire [WT-1:0]               w_ref,
    input  wire [WT-1:0]               w_cus,
    output reg                         valid,
    output reg                         alarm,
    output reg  [LOGK-1:0]             g_out,
    output reg  [(1<<LOGK)-1:0]        report
);
    localparam M  = (1 << LOGM);
    localparam K  = (1 << LOGK);
    localparam SH = LOGM - (BC - BD);
    localparam WR = BD + LOGM + 1;
    localparam WP = WA + 1 + WQ;
    localparam WU = ((WR + FU) > (WP - FQ + FU) ? (WR + FU) : (WP - FQ + FU)) + 1;
    localparam WX = (WU > WT ? WU : WT) + 2;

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
    reg [LOGK-1:0]      g1;
    reg                 v1;
    always @(posedge clk) if (en) begin r1 <= ck_ext - s_acc; g1 <= g; end
    always @(posedge clk or negedge rst_n) if (!rst_n) v1 <= 1'b0; else v1 <= en;

    wire signed [WU-1:0] corr;
    generate if (PRB) begin : probe
        reg signed [WQ-1:0] coef [0:K-1];
        reg signed [WP-1:0] p1;
        wire signed [WQ-1:0] cg = coef[g];
        always @(posedge clk) begin
            if (we_coef) coef[waddr] <= wcoef;
            if (en) p1 <= $signed({1'b0, amp}) * cg;
        end
        wire signed [WP:0] pr = p1 + $signed({{(WP-FQ+FU+1){1'b0}}, 1'b1, {(FQ-FU-1){1'b0}}});
        assign corr = pr >>> (FQ - FU);
    end else begin : plain
        assign corr = {WU{1'b0}};
    end endgenerate

    // stage 2
    wire signed [WX-1:0] r_x = {{(WX-WR){r1[WR-1]}}, r1};
    reg signed [WX-1:0] u;
    reg [LOGK-1:0]      g2;
    reg                 v2;
    always @(posedge clk) if (v1) begin u <= (r_x <<< FU) - $signed({{(WX-WU){corr[WU-1]}}, corr}); g2 <= g1; end
    always @(posedge clk or negedge rst_n) if (!rst_n) v2 <= 1'b0; else v2 <= v1;

    // stage 3
    reg [WT-1:0] t_band;
    always @(posedge clk) if (we_lim) t_band <= w_band;
    wire signed [WX-1:0] ua = u[WX-1] ? -u : u;
    wire over = ua > $signed({{(WX-WT){1'b0}}, t_band});
    wire hit;
    generate if (CUS) begin : cus
        reg [WT-1:0] t_ref, t_cus;
        reg [WT-1:0] sp [0:K-1];
        reg [WT-1:0] sn [0:K-1];
        always @(posedge clk) if (we_lim) begin t_ref <= w_ref; t_cus <= w_cus; end
        wire signed [WX-1:0] ref_x = $signed({{(WX-WT){1'b0}}, t_ref});
        wire signed [WX-1:0] ap = $signed({{(WX-WT){1'b0}}, sp[g2]}) + u - ref_x;
        wire signed [WX-1:0] an = $signed({{(WX-WT){1'b0}}, sn[g2]}) - u - ref_x;
        wire up = ap > $signed({{(WX-WT){1'b0}}, t_cus});
        wire dn = an > $signed({{(WX-WT){1'b0}}, t_cus});
        assign hit = over | up | dn;
        integer k;
        always @(posedge clk or negedge rst_n)
            if (!rst_n) for (k = 0; k < K; k = k + 1) begin sp[k] <= {WT{1'b0}}; sn[k] <= {WT{1'b0}}; end
            else if (clr) for (k = 0; k < K; k = k + 1) begin sp[k] <= {WT{1'b0}}; sn[k] <= {WT{1'b0}}; end
            else if (v2) begin
                sp[g2] <= (hit | ap[WX-1]) ? {WT{1'b0}} : ap[WT-1:0];
                sn[g2] <= (hit | an[WX-1]) ? {WT{1'b0}} : an[WT-1:0];
            end
    end else begin : nocus
        assign hit = over;
    end endgenerate
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin valid <= 1'b0; alarm <= 1'b0; g_out <= {LOGK{1'b0}}; end
        else begin valid <= v2; if (v2) begin alarm <= hit; g_out <= g2; end end

    // decision: at least KDEC alarms of a group in WIN inferences
    generate if (DEC) begin : dec
        localparam WC = $clog2(KDEC + 1);
        localparam WN = $clog2(WIN);
        reg [WC-1:0] cnt [0:K-1];
        reg [WN-1:0] n;
        wire last = (n == WIN - 1);
        wire [WC-1:0] c0 = cnt[g2];
        wire full = (c0 == KDEC);
        wire [WC-1:0] c1 = (hit & ~full) ? c0 + 1'b1 : c0;
        integer q;
        always @(posedge clk or negedge rst_n)
            if (!rst_n) begin
                n <= {WN{1'b0}}; report <= {K{1'b0}};
                for (q = 0; q < K; q = q + 1) cnt[q] <= {WC{1'b0}};
            end else if (clr) begin
                n <= {WN{1'b0}}; report <= {K{1'b0}};
                for (q = 0; q < K; q = q + 1) cnt[q] <= {WC{1'b0}};
            end else if (v2) begin
                cnt[g2] <= last ? {WC{1'b0}} : c1;
                if (last) report[g2] <= (c1 == KDEC);
                if (g2 == K - 1) n <= last ? {WN{1'b0}} : n + 1'b1;
            end
    end else begin : nodec
        always @* report = {K{1'b0}};
    end endgenerate
endmodule
