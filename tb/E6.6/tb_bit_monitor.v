`timescale 1ns/1ps
// bit_monitor against a behavioural model: random codes with some bits held at one value for a window,
// two of every 64 bits not watched. The first window after the start clears the flags.
module tb_bit_monitor;
    localparam M = 16; localparam K = 8; localparam NB = 4; localparam B = M*NB;
    reg clk = 0, last = 0, we = 0; reg [M*8-1:0] y = 0; reg [B-1:0] w_watch = 0; wire [K-1:0] stuck;
    bit_monitor dut (.clk(clk), .last(last), .y_flat(y), .we(we), .w_watch(w_watch), .stuck(stuck));
    reg [B-1:0] w [0:K-1], one [0:K-1], zero [0:K-1], held [0:K-1], val [0:K-1]; reg [K-1:0] want, prev;
    integer win, i, g, j, b, len, bad, seen, late, some; integer seed = 11;
    initial begin
        bad = 0; seen = 0; some = 0; late = 0; prev = 0;
        for (win = 0; win < 200; win = win + 1) begin
            len = 40 + $urandom(seed) % 60;
            for (g = 0; g < K; g = g + 1) begin
                one[g] = 0; zero[g] = 0; held[g] = 0;
                if (win == 0) begin w[g] = {B{1'b1}}; w[g][$urandom(seed) % B] = 0; w[g][$urandom(seed) % B] = 0; end
                if ($urandom(seed) % 3 == 0) held[g][$urandom(seed) % B] = 1;
                if ($urandom(seed) % 3 == 0) held[g] = held[g] | ~w[g];
                val[g] = {$urandom(seed), $urandom(seed)};
            end
            for (i = 0; i < len; i = i + 1) for (g = 0; g < K; g = g + 1) begin
                for (j = 0; j < M; j = j + 1) begin
                    y[j*8 +: 8] = $urandom(seed);
                    for (b = 0; b < NB; b = b + 1) if (held[g][j*NB+b]) y[j*8+8-NB+b] = val[g][j*NB+b];
                    one[g][j*NB +: NB] = one[g][j*NB +: NB] | y[j*8+8-NB +: NB]; zero[g][j*NB +: NB] = zero[g][j*NB +: NB] | ~y[j*8+8-NB +: NB];
                end
                last = i == len - 1;
                we = win == 0 && (i * K + g >= 1) && (i * K + g <= K); w_watch = w[(g + K - 1) % K];
                #1 clk = 1; #1 clk = 0;
                late = late + 1;
                if (win > 1 && late == 3) begin seen = seen + 1; if (stuck !== prev) bad = bad + 1; if (|prev) some = some + 1; end
            end
            late = 0;
            for (g = 0; g < K; g = g + 1) want[g] = |(w[g] & ~(one[g] & zero[g]));
            prev = want;
        end
        $display("RESULT %0d mismatches of %0d windows, %0d with a bit that kept one value", bad, seen, some);
        $finish;
    end
endmodule
