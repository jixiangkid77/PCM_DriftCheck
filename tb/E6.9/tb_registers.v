`timescale 1ns/1ps
// Every register bit of the window_checker of E6.9 stuck at 0 and at 1: two self-tests, whose windows follow one another
// without a clear in between, and the reports of every window of a stream.
// coef.hex: K words {a, b}, then {lim_z, lim_s, lim_q}; selftest.hex: per test, window and inference K residuals; expect.hex:
// the expected reports of every window; amp.hex: mean input code of every window of the tests, then of every inference of
// the stream; stream.hex: residuals of the stream, NSTR inferences of K groups.
// registers.txt: register, group, bit, value, pass of each test, reports of the windows of the stream (first window first).
module tb_registers;
    parameter WP = 8; parameter WB = 11; parameter WS = 12; parameter WQ = 15; parameter WZ = 8; parameter WA = 9;
    localparam K = 8; localparam WIN = 100; localparam WR = 13; localparam W1 = WR + WP + 1; localparam W2 = WA + WB; localparam NW = `NSTR / WIN;
    reg [39:0] cf [0:K]; reg [15:0] st [0:`NSET*`NTEST*WIN*K-1]; reg [7:0] ex [0:`NSET*`NTEST-1]; reg [WA-1:0] am [0:`NSET*`NTEST+`NSTR-1];
    reg [15:0] rs [0:`NSTR*K-1];
    reg clk = 0, rst_n = 0, en = 0, clr = 0, we = 0, we_lim = 0;
    reg signed [WR-1:0] rt = 0; reg [2:0] g = 0, waddr = 0; reg signed [WA-1:0] amp = 0;
    reg [WP-1:0] wa = 0; reg signed [WB-1:0] wb = 0; reg [WS-2:0] ls = 0; reg [WQ-1:0] lq = 0; reg [WZ-2:0] lz = 0;
    wire valid, hit; wire [2:0] g_out; wire [K-1:0] report;
    window_checker dut (.clk(clk), .rst_n(rst_n), .en(en), .clr(clr), .test(1'b1), .r_test(rt), .g(g), .y_ck(10'd0), .y_flat(128'd0),
        .amp(amp), .we(we), .waddr(waddr), .wa(wa), .wb(wb), .we_lim(we_lim), .w_lim_s(ls), .w_lim_q(lq), .w_lim_z(lz),
        .valid(valid), .hit(hit), .g_out(g_out), .report(report));
    integer id, ix, bt, vl, n, k, w, s, fd; reg on; reg [`NSET-1:0] pass; reg [NW*K-1:0] rep;
    // registers: 0 a, 1 b, 2 S, 3 Q (one per group); 4 lim_s 5 lim_q 6 n 7 report 8 r1 9 amp1 10 p1 11 p2 12 z 13 g1 14 g2 15 g3
    // 16 v1 17 v2 18 v3 19 hit 20 valid 21 g_out 22 lim_z 23 g4 24 v4 25 first 26 big
    function integer width(input integer i); case (i) 0: width = WP; 1: width = WB; 2: width = WS; 3: width = WQ; 4: width = WS-1; 5: width = WQ;
        6: width = 7; 7: width = K; 8: width = WR; 9: width = WA; 10: width = W1; 11: width = W2; 12: width = WZ; 22: width = WZ-1; 13, 14, 15, 21, 23: width = 3;
        default: width = 1; endcase endfunction
    task poke; if (on) case (id)
        0: dut.a[ix][bt] = vl; 1: dut.b[ix][bt] = vl; 2: dut.S[ix][bt] = vl; 3: dut.Q[ix][bt] = vl; 4: dut.lim_s[bt] = vl; 5: dut.lim_q[bt] = vl;
        6: dut.n[bt] = vl; 7: dut.report[bt] = vl; 8: dut.r1[bt] = vl; 9: dut.amp1[bt] = vl; 10: dut.p1[bt] = vl; 11: dut.p2[bt] = vl;
        12: dut.z[bt] = vl; 13: dut.g1[bt] = vl; 14: dut.g2[bt] = vl; 15: dut.g3[bt] = vl; 16: dut.v1 = vl; 17: dut.v2 = vl; 18: dut.v3 = vl;
        19: dut.hit = vl; 20: dut.valid = vl; 21: dut.g_out[bt] = vl; 22: dut.lim_z[bt] = vl;
        23: dut.g4[bt] = vl; 24: dut.v4 = vl; 25: dut.first = vl; 26: dut.big = vl; endcase endtask
    task tick; begin #1 clk = 1; #1 poke; clk = 0; end endtask
    task load; begin
        rst_n = 0; tick; rst_n = 1; tick;
        for (k = 0; k < K; k = k + 1) begin waddr = k; {wa, wb} = cf[k][WP+WB-1:0]; we = 1; tick; end
        we = 0; {lz, ls, lq} = cf[K][WZ-1+WS-2+WQ:0]; we_lim = 1; tick; we_lim = 0; end endtask
    task start; begin clr = 1; tick; clr = 0; end endtask
    task flush; begin en = 0; for (k = 0; k < 5; k = k + 1) tick; end endtask
    task run; begin
        load; pass = {`NSET{1'b1}};
        for (s = 0; s < `NSET; s = s + 1) begin
            start;
            for (w = 0; w < `NTEST; w = w + 1) begin
                amp = am[s*`NTEST+w];
                for (n = 0; n < WIN; n = n + 1) for (k = 0; k < K; k = k + 1) begin rt = st[((s*`NTEST+w)*WIN+n)*K+k][WR-1:0]; g = k; en = 1; tick; end
                flush;
                if (report !== ex[s*`NTEST+w]) pass[s] = 0;
            end
        end
        start;
        for (n = 0; n < `NSTR; n = n + 1) begin
            amp = am[`NSET*`NTEST+n];
            for (k = 0; k < K; k = k + 1) begin rt = rs[n*K+k][WR-1:0]; g = k; en = 1; tick; end
            if (n % WIN == WIN - 1) begin flush; rep = {rep[NW*K-K-1:0], report}; end
        end end endtask
    initial begin
        $readmemh("coef.hex", cf); $readmemh("selftest.hex", st); $readmemh("expect.hex", ex); $readmemh("amp.hex", am); $readmemh("stream.hex", rs);
        fd = $fopen("registers.txt", "w");
        id = 0; ix = 0; bt = 0; vl = 0; on = 0; run;
        $fdisplay(fd, "none 0 0 0 %b %b", pass, rep);
        on = 1;
        for (id = 0; id < 27; id = id + 1) for (ix = 0; ix < (id < 4 ? K : 1); ix = ix + 1)
            for (bt = 0; bt < width(id); bt = bt + 1) for (vl = 0; vl < 2; vl = vl + 1) begin
                run; $fdisplay(fd, "%0d %0d %0d %0d %b %b", id, ix, bt, vl, pass, rep); end
        $fclose(fd); $display("DONE"); $finish;
    end
endmodule
