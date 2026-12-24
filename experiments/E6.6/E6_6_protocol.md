# E6.6 protocol: the rule of E15.1 in hardware, and faults of the checker itself

Plan: `experiments/E6.6/E6_6_config.py`; code: `experiments/E6.6/E6_6_window_checker.py`; RTL: `rtl/E6.6/window_checker.v`, `rtl/E6.6/bit_monitor.v`, `rtl/E6.5/input_sum.v`; testbenches: `tb/E6.6/`; independent check: `experiments/E6.6/independent/e66_check.py`. Arrays, probes, spreads and limits are those of E15.1 (`p1_shrunk`, one read state per occasion, set `fresh`, the first 4 device draws); the synthesis flow and the control are those of E6.1.

## Why
- E6.5 built the band with the CUSUM and a count of alarms. E15 and E15.1 decide on two sums of a window with a spread per group. This step gives that rule a datapath, checks its finite widths against the float rule, and measures area, timing and power.
- A checker with a faulty register can stop reporting without a sign. Every register bit is therefore stuck at 0 and at 1, and a self-test that runs at every renewal is measured on these faults.

## Definitions
- **Checker** of one tile, one group per clock, K = 8 groups; r in units of the data step over 16, A the mean input code of the inference (E6.5):
  - z = (r a - A b) / 2^7, rounded, saturated at 127, in quarters of the spread s of the group; a = 2^9 / s (8 bits) and b = a P / (mean input code of the probe) (9 bits, signed) are written at the renewal;
  - S, the running sum of z in the window of 100 inferences (11 bits, signed), and Q, the sum of z^2 (13 bits), both saturated; the group is reported at the first inference at which |S| or Q passes its limit; the two limits are the same for every group, age and array.
- **B**: integer model on the arrays at 1, 10^2 and 10^4 t0, 8000 inferences: share of the windows reported without a fault and with a data line open, bit 7 of a data converter stuck at 0, bits 6 and 5 stuck at 1, a checksum device stuck; difference to the float rule on the same codes, BCa over the blocks (2000 replicates).
- **Self-test**: six windows of residuals computed from the values written to a and b of each group, so that z is constant at 0.85 and 1.15 times the limit of the running sum, of both signs, with the mean input code of the probe, and alternates at 0.85 and 1.15 times the root of the limit of the sum of squares, with every bit of that code inverted; every group has to be silent at 0.85 and to report at 1.15. 4800 clocks.
- **R**: RTL of one array at 10^4 t0; every bit of every register stuck at 0 and at 1; the self-test; 200 inferences without an array fault and 200 with bit 6 of a converter stuck at 1 in every group. A register fault is harmful when it suppresses a report that the good checker gives in the second stream (`miss`) or adds one in the first (`false`).
- **F**: RTL simulation of 6 arrays with 8 groups at 10^4 t0, 600 inferences, every second array with bit 5 of a converter stuck at 1, against the integer model; the monitor of the converter bits against a behavioural model in its testbench.
- **S**: yosys and OpenSTA with sky130_fd_sc_hd as in E6.5: E6.1's checker (control), the checker, `input_sum`, and `bit_monitor`, the monitor of bits 7 to 4 of the 128 data converters that E12.2 compares. Power for comparison only (0.2 transitions per clock at every input).

## Gates
- G1: RTL equals its model on every vector. G2: windows reported without a fault within 0.1 percentage points of the float rule at every age. G3: setup met at 10 ns by every block.

## Checks
- R0: (a) the float rule computed here equals E15.1's records; (b) the control equals E6.1; every code fits its width.
- R3: the independent check rebuilds registers, windows and self-test of a subset of arrays with a scalar model of its own, simulates the RTL on its own vectors, repeats the synthesis, and recomputes every table value. R4: every number in this Record traces to a table, a report or the log.

## Known before the run
- Trials on 18 development blocks x 2 draws at 1 and 10^4 t0. With z of 7 bits in eighths of the spread, bit 7 at 0 and a stuck checksum device lost 2 to 6 points of their windows, because their few large residuals were cut off. With 8 bits in quarters the windows of healthy groups differed from the float rule in 0.02 %, those with a fault in 0.6 %; 9 bits or one more fraction bit of a gave 0.15 to 0.5 % and need wider sums. Largest a 79, b 100; spread 6.5 to 32 units.
- Smoke run: with residuals of the self-test made from the unrounded probe offset, 3 % of the good groups failed it at the inverted input code; they are therefore made from the registers as written.

## Results
(after the run)
