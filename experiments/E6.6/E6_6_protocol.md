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

## Record
- Formal run `20261224_1559` (frozen at commit 0457f5a), 332 s in one segment. Outputs in `results/E6.6/20261224_1559/`, log `logs/E6.6/E6.6_20261224_1559.log`. The smoke run of the code and its check passed.
- R0: (a) 699 840 windows of the float rule equal E15.1's records; (b) the control equals E6.1; every code fits its width (largest a 83, b 145, r 320; limits 515 and 5087). R3 (`e66_check.py`): 22 items agree, PASS. R4 PASS.
- **B**: G2 PASS. Share of the windows reported, mean over the blocks with equal weight (no fault; data line open; bit 7 at 0; bit 6 at 1; bit 5 at 1; checksum device), integer model and float rule:

| age | checker | float rule |
|---|---|---|
| t0 | 0.0121, 0.387, 0.977, 0.618, 0.160, 0.403 | 0.0122, 0.386, 0.977, 0.620, 0.158, 0.402 |
| 10^2 t0 | 0.0107, 0.350, 0.982, 0.739, 0.234, 0.541 | 0.0107, 0.351, 0.982, 0.739, 0.233, 0.540 |
| 10^4 t0 | 0.0117, 0.267, 0.982, 0.808, 0.308, 0.605 | 0.0116, 0.267, 0.982, 0.807, 0.310, 0.605 |

  The largest difference is 0.012 points without a fault and 0.19 points with one. E15.1 pools the groups instead of the blocks and so has 0.8 % where this table has 1.1 to 1.2 %: the 16 blocks of the first stage have 4 groups and are at 3 to 4 %, the others, with 8 groups, at 0.2 to 0.3 % (E14.3 gives the rates per stage).
- **Self-test**: every one of the 5088 groups is silent at 0.85 and reports at 1.15 times the limits.
- **R** (`registers.csv`): 452 register bits, 904 stuck-at faults. 65 suppress a report, 177 cause a false one; the self-test finds all of these 242, and 567 faults in all. Faults of the combinational logic are not simulated.
- **F**: G1 PASS, 28 800 vectors without a mismatch (198 inferences past a limit); the monitor of the converter bits equals its model in 198 windows.
- **S**: G3 PASS at 10 ns (sky130, typical corner; power at 0.2 transitions per clock at every input, for comparison only):

| block | GE | flip-flops | slack (ns) | power (mW) |
|---|---|---|---|---|
| E6.1's checker, one constant band | 1954 | none | 3.03 | 0.65 |
| `window_checker`, 8 groups | 8167 | 458 | 0.88 | 4.32 |
| `input_sum`, one per tile | 718 | 15 | 4.42 | 0.29 |
| `bit_monitor`, bits 7 to 4 of 128 converters | 9296 | 1611 | 7.33 | 7.67 |

  Per tile the rule needs 8885 GE, 4.5 times the constant band (E6.5's band with CUSUM and a count: 7463 GE). The monitor of the converter bits is larger than the checker; with the flags of one group at a time it would need an eighth of its flags and eight times the time.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
