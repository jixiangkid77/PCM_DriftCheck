# E6.7 protocol: the rule of E17 in hardware

Plan: `experiments/E6.7/E6_7_config.py`; code: `experiments/E6.7/E6_7_stage_checker.py`; RTL: `rtl/E6.7/window_checker.v`, `rtl/E6.5/input_sum.v`; testbenches: `tb/E6.7/`; independent check: `experiments/E6.7/independent/e67_check.py`. Arrays, inputs, probes, spreads and limits per stage are those of E17 (arm `timed`, `p1_shrunk`, the first 4 chips); datapath, self-test, register faults and synthesis flow those of E6.6.

## Why
- E6.6 was built for one pair of limits. With limits per stage the sum of squares of the first stage has a limit of 9022 in the units of the checker, past the largest value of its 13-bit register (8191), so this test could never report there.
- The limit on a single inference of E17 needs a comparator and a register.

## Definitions
- **Checker** as in E6.6 with: the sum of squares on 14 bits; a third limit, on |z| of one inference (7 bits, all ones: off); the three limits written once per tile; the coefficients a = 2^10 / s (8 bits) and b (10 bits) with 8 fraction bits; the comparison with the limits in a stage of its own, one clock after the sums are written.
- **B**: integer model on E17's 61 tiles x 4 chips at 1, 10^2 and 10^4 t0, 8000 inferences, against the float rule on the same codes, with the two window sums and with the third limit: healthy groups over the network (stages weighted by their group checks per image) and per stage; data line open, bit 7 at 0, bits 6 and 5 at 1, checksum device stuck, bit 7 inverted in one inference, tiles weighted by the tiles of their layer.
- **Self-test**: E6.6's six windows, and two in which one inference gives 0.85 and 1.15 times the limit on |z| and the others 0. The sum of z over the window, the sum of its squares or the one value has the share 0.85 or 1.15 (0.85^2 and 1.15^2 for the squares) of the limit; z takes the two integers next to the mean value in turn, so that rounding does not add up over the window. Every group has to be silent at 0.85 and to report at 1.15.
- **R**: every bit of every register stuck at 0 and at 1, for an array of the first stage at 10^4 t0; self-test; 200 inferences without an array fault and 200 with bit 6 of a converter stuck at 1 in every group. Harmful: suppresses a report of the good checker (`miss`) or adds one (`false`).
- **F**: RTL of 8 arrays, two per stage, at 10^4 t0, 600 inferences, every second array with bit 5 of a converter at 1, against the integer model. The 4 groups of a tile of the first stage are driven twice, so that all 8 groups are busy.
- **S**: yosys and OpenSTA with sky130_fd_sc_hd as in E6.6: E6.1's checker (control), the checker with 8 and with 4 groups, `input_sum`.

## Gates
- G1: RTL equals its model on every vector. G2: healthy windows reported over the network within 0.1 percentage points of the float rule at every age. G3: setup met at 10 ns by every block. G4: every sound group passes the self-test.

## Checks
- R0: (a) the window values of the float rule equal E17's records within their rounding; (b) the control equals E6.1; every code and limit fits its width.
- R3: the independent check rebuilds registers, windows and self-test of some arrays with a scalar model of its own, simulates the RTL on its own vectors, repeats the register faults and the synthesis, and recomputes every table value. R4: every number in this Record traces to a table, a report or the log.

## Known before the run
- With 13 bits replaced by 14 and the third comparison in the stage of the sums, the path from the sums to the report missed 10 ns by 0.53 ns; hence the additional stage. On E17's smoke run (18 development tiles, 2 chips) 7 fraction bits of a changed 0.04 to 0.25 % of the healthy windows of the last three stages, 8 fraction bits at most 0.13 %. In the last smoke run the checker has 9120 GE, 492 flip-flops and 2.3 ns of slack.
- The first run, see the Record: the self-test took one constant residual per window and rejected sound groups of the last stage. The second run has the self-test described above and G4; checker, RTL and everything else are unchanged. On E17's smoke run every group passes.

## Record
- **First run** `20261225_0705` (frozen at commit 87d9449), 341 s. Outputs in `results/E6.7/20261225_0705/`, log `logs/E6.7/E6.7_20261225_0705.log`; its independent check PASS. G1 to G3 PASS (0 mismatches of 38 400 vectors; largest difference to the float rule without a fault 0.015 points). The self-test, with one constant residual for a whole window as in E6.6, passed in 4757 of the 5088 groups; the other 331, all in the last stage, were rejected without a fault. There 0.85 of the limit on the sum is 2.4 units of z per inference: a constant residual gives 2 or 3 in every inference, and 3 is past the limit.
- **Second run** `20261225_0725` (frozen at commit a2a501d), 345 s. Outputs in `results/E6.7/20261225_0725/`, log `logs/E6.7/E6.7_20261225_0725.log`. The smoke run of the code and its check passed.
- R0: (a) 2 275 200 values of the float rule equal E17's records; (b) the control equals E6.1; every code and limit fits its width (largest a 149, b 296, r 591; largest limits 847, 9023 and 28). R3 (`e67_check.py`): every item agrees, PASS. R4 PASS.
- **B**: G2 PASS. Share of the windows reported (no fault over the network; data line open; bit 7 at 0; bit 6 at 1; bit 5 at 1; checksum device), integer model and float rule, window sums alone:

| age | checker | float rule |
|---|---|---|
| t0 | 0.0092, 0.625, 0.993, 0.779, 0.329, 0.570 | 0.0091, 0.623, 0.993, 0.779, 0.329, 0.568 |
| 10^2 t0 | 0.0086, 0.498, 0.994, 0.875, 0.429, 0.685 | 0.0085, 0.498, 0.994, 0.874, 0.429, 0.683 |
| 10^4 t0 | 0.0078, 0.383, 0.994, 0.918, 0.471, 0.720 | 0.0077, 0.383, 0.994, 0.916, 0.471, 0.721 |

  With the limit on one inference bit 7 inverted once is reported in 0.215, 0.433 and 0.509 of the windows (0.219, 0.438 and 0.516 with the float rule), and the healthy windows rise to 0.99, 0.92 and 0.84 %. The largest difference in the table is 0.7 points, for that fault.
- **Self-test**: G4 PASS, every one of the 5088 groups is silent at 0.85 and reports at 1.15 times the limits.
- **R** (`registers.csv`): 483 register bits, 966 stuck-at faults. 43 suppress a report, 184 cause a false one, 226 one or both; the self-test finds 223 of these, among them every fault that suppresses a report, and 506 faults in all. The three others, two bits of a running sum and one of z, cause false reports, which the recomputation of the first check turns down. Faults of the combinational logic are not simulated. Harmful is judged with one strong fault in one array and the reports are cleared before every window of the self-test; E6.8 takes both up.
- **F**: G1 PASS, 38 400 vectors without a mismatch (688 inferences past a limit).
- **S**: G3 PASS at 10 ns (sky130, typical corner; power at 0.2 transitions per clock at every input, for comparison only):

| block | GE | flip-flops | slack (ns) | power (mW) |
|---|---|---|---|---|
| E6.1's checker, one constant band | 1954 | 1 | 3.03 | 0.65 |
| `window_checker`, 8 groups | 9120 | 492 | 2.31 | 4.76 |
| `window_checker_4`, 4 groups | 7018 | 308 | 3.42 | 3.49 |
| `input_sum`, one per tile | 718 | 15 | 4.42 | 0.29 |

  Per tile of 8 groups the rule needs 9838 GE with one datapath for the groups in turn; E6.1's checker, the datapath of one group with a constant band and no window, has 1954 GE. Not included: the storage of the test inferences and the arithmetic of the renewal.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
