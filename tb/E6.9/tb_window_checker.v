`timescale 1ns/1ps
// Bit-true testbench of window_checker and input_sum against vectors of the integer model.
// coef.hex: per case K words {a, b}, then {lim_z, lim_s, lim_q}; neg.hex: per case the signs of the probe, NP rows per word;
// x.hex: input codes, NP per word, 2^LOGR per inference;
// vec.hex: per inference and group {expected report of the group, expected hit, y_ck, y_flat}.
module tb_window_checker;
    parameter BD = 8; parameter BC = 10; parameter LOGM = 4; parameter LOGK = 3; parameter WA = 9;
    parameter WP = 8; parameter WB = 11; parameter WS = 12; parameter WQ = 15; parameter WZ = 8;
    localparam M = (1<<LOGM); localparam K = (1<<LOGK); localparam R = 128; localparam NP = 8;
    localparam WV = 2 + BC + M*BD;
    reg [39:0] cf [0:`NCASE*(K+1)-1];
    reg [NP*WA-1:0] xs [0:`NCASE*`NINF*(R/NP)-1];
    reg [NP-1:0] ng [0:`NCASE*(R/NP)-1];
    reg [WV-1:0] tv [0:`NCASE*`NINF*K-1];
    reg clk = 0, rst_n = 0, en = 0, clr = 0, we = 0, we_lim = 0, xen = 0, first = 0;
    reg [LOGK-1:0] g = 0, waddr = 0; reg signed [BC-1:0] y_ck = 0; reg [M*BD-1:0] y_flat = 0;
    reg [WP-1:0] wa = 0; reg signed [WB-1:0] wb = 0; reg [WS-2:0] ls = 0; reg [WQ-1:0] lq = 0; reg [WZ-2:0] lz = 0; reg [NP*WA-1:0] x = {(NP*WA){1'b1}}; reg [NP-1:0] neg = {NP{1'b0}};
    wire valid, hit; wire [LOGK-1:0] g_out; wire [K-1:0] report; wire signed [WA-1:0] amp;
    input_sum #(.NP(NP)) u_sum (.clk(clk), .en(xen), .first(first), .x(x), .neg(neg), .amp(amp));
    window_checker dut (.clk(clk), .rst_n(rst_n), .en(en), .clr(clr), .test(1'b0), .r_test(13'd0), .g(g), .y_ck(y_ck), .y_flat(y_flat),
        .amp(amp), .we(we), .waddr(waddr), .wa(wa), .wb(wb), .we_lim(we_lim), .w_lim_s(ls), .w_lim_q(lq), .w_lim_z(lz),
        .valid(valid), .hit(hit), .g_out(g_out), .report(report));
    integer c, n, k, i, bad, seen; reg [WV-1:0] v; reg ea [0:K-1]; reg er [0:K-1];
    task tick; begin #1 clk = 1; #1 clk = 0; end endtask
    initial begin
        $readmemh("coef.hex", cf); $readmemh("x.hex", xs); $readmemh("neg.hex", ng); $readmemh("vec.hex", tv);
        bad = 0; seen = 0; tick; rst_n = 1;
        for (c = 0; c < `NCASE; c = c + 1) begin
            for (k = 0; k < K; k = k + 1) begin waddr = k; {wa, wb} = cf[c*(K+1)+k][WP+WB-1:0]; we = 1; tick; end
            we = 0; {lz, ls, lq} = cf[c*(K+1)+K][WZ-1+WS-2+WQ:0]; we_lim = 1; clr = 1; tick; we_lim = 0; clr = 0;
            for (n = 0; n < `NINF; n = n + 1) begin
                for (i = 0; i < R/NP; i = i + 1) begin x = xs[(c*`NINF+n)*(R/NP)+i]; neg = ng[c*(R/NP)+i]; xen = 1; first = (i == 0); tick; end
                xen = 0; first = 0;
                for (k = 0; k < K + 5; k = k + 1) begin
                    if (k < K) begin
                        v = tv[(c*`NINF+n)*K+k]; {er[k], ea[k], y_ck, y_flat} = v; g = k; en = 1;
                    end else en = 0;
                    tick;
                    if (valid) begin
                        seen = seen + 1;
                        if (hit !== ea[g_out]) begin bad = bad + 1; if (bad < 5) $display("MISMATCH case %0d inference %0d group %0d", c, n, g_out); end
                    end
                end
                for (k = 0; k < K; k = k + 1) if (report[k] !== er[k]) bad = bad + 1;
            end
        end
        $display("RESULT %0d mismatches of %0d vectors", bad, seen);
        $finish;
    end
endmodule
