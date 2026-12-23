`timescale 1ns/1ps
// Bit-true testbench of probe_checker and input_sum against vectors of the integer model.
// coef.hex: per case K coefficients, then {t_band, t_ref, t_cus}; x.hex: input codes, 2^LOGR per
// inference; vec.hex: per inference and group {expected report of the group, expected alarm, y_ck, y_flat}.
module tb_probe_checker;
    parameter BD = 8; parameter BC = 10; parameter LOGM = 4; parameter LOGK = 3; parameter WA = 8;
    parameter WQ = 12; parameter FQ = 7; parameter FU = 1; parameter WT = 10; parameter KDEC = 7; parameter WIN = 100;
    localparam M = (1<<LOGM); localparam K = (1<<LOGK); localparam R = 128; localparam NP = 8;
    localparam WV = 2 + BC + M*BD;
    reg [3*WT-1:0] cf [0:`NCASE*(K+1)-1];
    reg [NP*8-1:0] xs [0:`NCASE*`NINF*(R/NP)-1];
    reg [WV-1:0] tv [0:`NCASE*`NINF*K-1];
    reg clk = 0, rst_n = 0, en = 0, clr = 0, we_coef = 0, we_lim = 0, xen = 0, first = 0;
    reg [LOGK-1:0] g = 0, waddr = 0; reg signed [BC-1:0] y_ck = 0; reg [M*BD-1:0] y_flat = 0;
    reg signed [WQ-1:0] wcoef = 0; reg [WT-1:0] w_band = 0, w_ref = 0, w_cus = 0; reg [NP*8-1:0] x = {NP{8'hff}};
    wire valid, alarm; wire [LOGK-1:0] g_out; wire [K-1:0] report; wire [WA-1:0] amp;
    input_sum #(.NP(NP)) u_sum (.clk(clk), .en(xen), .first(first), .x(x), .amp(amp));
    probe_checker #(.BD(BD), .BC(BC), .LOGM(LOGM), .LOGK(LOGK), .WA(WA), .WQ(WQ), .FQ(FQ), .FU(FU), .WT(WT), .WIN(WIN), .KDEC(KDEC)) dut (
        .clk(clk), .rst_n(rst_n), .en(en), .clr(clr), .g(g), .y_ck(y_ck), .y_flat(y_flat), .amp(amp),
        .we_coef(we_coef), .waddr(waddr), .wcoef(wcoef), .we_lim(we_lim), .w_band(w_band), .w_ref(w_ref), .w_cus(w_cus),
        .valid(valid), .alarm(alarm), .g_out(g_out), .report(report));
    integer c, n, k, i, bad, seen; reg [WV-1:0] v; reg ea [0:K-1]; reg er [0:K-1];
    task tick; begin #1 clk = 1; #1 clk = 0; end endtask
    initial begin
        $readmemh("coef.hex", cf); $readmemh("x.hex", xs); $readmemh("vec.hex", tv);
        bad = 0; seen = 0; tick; rst_n = 1;
        for (c = 0; c < `NCASE; c = c + 1) begin
            for (k = 0; k < K; k = k + 1) begin waddr = k; wcoef = cf[c*(K+1)+k][WQ-1:0]; we_coef = 1; tick; end
            we_coef = 0; {w_band, w_ref, w_cus} = cf[c*(K+1)+K]; we_lim = 1; clr = 1; tick; we_lim = 0; clr = 0;
            for (n = 0; n < `NINF; n = n + 1) begin
                for (i = 0; i < R/NP; i = i + 1) begin x = xs[(c*`NINF+n)*(R/NP)+i]; xen = 1; first = (i == 0); tick; end
                xen = 0; first = 0;
                for (k = 0; k < K + 3; k = k + 1) begin
                    if (k < K) begin
                        v = tv[(c*`NINF+n)*K+k]; {er[k], ea[k], y_ck, y_flat} = v; g = k; en = 1;
                    end else en = 0;
                    tick;
                    if (valid) begin
                        seen = seen + 1;
                        if (alarm !== ea[g_out]) begin bad = bad + 1; if (bad < 5) $display("MISMATCH case %0d inference %0d group %0d", c, n, g_out); end
                    end
                end
                for (k = 0; k < K; k = k + 1) if (report[k] !== er[k]) bad = bad + 1;
            end
        end
        $display("RESULT %0d mismatches of %0d vectors", bad, seen);
        $finish;
    end
endmodule
