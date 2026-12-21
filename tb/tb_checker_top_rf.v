`timescale 1ns/1ps
// Bit-true testbench of the checker with the writable band table.
// File coef_rf.hex: per table, (1<<NSL) words {base, dlt}; file vectors_rf.hex: per vector
// {table, exp_alarm, exp_rabs, exp_f, seg, u, y_ck, y_flat}. Every table is written, then its
// vectors are applied; NTAB tables, NVEC vectors in table order. With RF2 defined the node-only
// table (checker_top_rf2) is tested: node k = base k for k < 2^NSL, node 2^NSL = base + dlt of the last segment.
module tb_checker_top_rf;
    parameter BY = 8; parameter LOGM = 4; parameter NSL = 5; parameter UB = 8; parameter FB = 3;
    localparam M = (1<<LOGM); localparam WR = BY+LOGM+2; localparam WF = WR+FB;
    localparam NS = (1<<NSL);
    localparam TW = 16;
    localparam TOTW = TW + 1 + WR + WF + NSL + UB + BY + M*BY;
    reg [2*WF-1:0] cf [0:`NTAB*NS-1];
    reg [TOTW-1:0] tv [0:`NVEC-1];
    reg clk = 0, rst_n = 0, en = 1, we = 0;
`ifdef RF2
    reg [NSL:0] waddr; reg [WF-1:0] wbase, wdlt;
`else
    reg [NSL-1:0] waddr; reg [WF-1:0] wbase, wdlt;
`endif
    reg signed [BY-1:0] y_ck; reg [M*BY-1:0] y_flat;
    reg [NSL-1:0] seg; reg [UB-1:0] u;
    wire alarm; wire [WR-1:0] r_abs; wire [WF-1:0] f_dbg;
`ifdef RF2
    checker_top_rf2 #(.BY(BY), .LOGM(LOGM), .NSL(NSL), .UB(UB), .FB(FB)) dut (
        .clk(clk), .rst_n(rst_n), .en(en), .we(we), .waddr(waddr), .wnode(wbase),
        .y_ck(y_ck), .y_flat(y_flat), .seg(seg), .u(u), .alarm(alarm), .r_abs(r_abs));
`else
    checker_top_rf #(.BY(BY), .LOGM(LOGM), .NSL(NSL), .UB(UB), .FB(FB)) dut (
        .clk(clk), .rst_n(rst_n), .en(en), .we(we), .waddr(waddr), .wbase(wbase), .wdlt(wdlt),
        .y_ck(y_ck), .y_flat(y_flat), .seg(seg), .u(u), .alarm(alarm), .r_abs(r_abs));
`endif
    assign f_dbg = dut.f_band;
    integer i, k, cur, bad; reg [TW-1:0] tab; reg exp_a; reg [WR-1:0] exp_r; reg [WF-1:0] exp_f;
    task load(input integer t);
        begin
            en = 0;
            for (k = 0; k < NS; k = k + 1) begin
                waddr = k; {wbase, wdlt} = cf[t*NS + k]; we = 1;
                #1 clk = 1; #1 clk = 0;
            end
`ifdef RF2
            waddr = NS; {wbase, wdlt} = cf[t*NS + NS - 1]; wbase = wbase + wdlt; we = 1;
            #1 clk = 1; #1 clk = 0;
`endif
            we = 0; en = 1;
        end
    endtask
    initial begin
        $readmemh("coef_rf.hex", cf);
        $readmemh("vectors_rf.hex", tv);
        bad = 0; cur = -1; #2 rst_n = 1;
        for (i = 0; i < `NVEC; i = i + 1) begin
            {tab, exp_a, exp_r, exp_f, seg, u, y_ck, y_flat} = tv[i];
            if (tab != cur) begin load(tab); cur = tab; end
            #1;
            if (r_abs !== exp_r) bad = bad + 1;
            if (f_dbg !== exp_f) begin bad = bad + 1;
                if (bad < 5) $display("MISMATCH f i=%0d table=%0d got=%0d exp=%0d seg=%0d u=%0d", i, tab, f_dbg, exp_f, seg, u); end
            clk = 1; #1; clk = 0;
            if (alarm !== exp_a) bad = bad + 1;
        end
        $display("RESULT %0d mismatches of %0d vectors", bad, `NVEC);
        $finish;
    end
endmodule
