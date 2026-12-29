# E6.9 protocol: the checker for limits at a quarter of the share and inputs with both signs

Plan: `experiments/E6.9/E6_9_config.py`; code: `experiments/E6.9/E6_9_quarter_checker.py`; RTL: `rtl/E6.9/window_checker.v`, `rtl/E6.9/input_sum.v`; testbenches: `tb/E6.9/`; independent check: `experiments/E6.9/independent/e69_check.py`. Arrays, input codes, probes and read states are those of E17.2 and E17.6 (ResNet-18, chips 8 to 16, 549 arrays) and of E18 (transformer, chips 0 to 7, 672 arrays).

## Why
- E6.7 built the checker for the limits of E17, with 0.5 % of the healthy windows of t0 above each of the two sums, and for a width measured at every renewal. E16.5, E17.11 and E18 keep 1 % at every age only with a quarter of that share. The quarter limit of the running sum in the first stage is 2.706, code 1082. The running sum of E6.7 ends at 1023, so this test could never report there. The sum of squares of that stage, code 13680, lies near the end of its register (16383).
- The mean input code of E6.7 has no sign. In the transformer the factor of the probe is sum_i sign(p_i) x_i / sum_i |p_i|, which can be negative.
- The width of the band now comes from the variance law, and the ages end at 10^6 t0.

## Definitions
- **Checker**: that of E6.7 with a running sum of 12 bits, a sum of squares of 15 bits, b of 11 bits and a mean input code of 9 bits with sign. `input_sum` takes codes in two's complement (0 to 255 in the ResNet-18, -127 to 127 in the transformer) and one sign bit per row, set where the probe is negative, and gives amp = floor((sum_i +-x_i + 64) / 128). A row with p_i = 0 counts with a plus. a = 2^10 / s and b = a (unrounded) times the residual of the probe over the mean magnitude of its codes, s and the residual in units of 1/16 step. Coefficients, z (8 bits, 2 fraction bits), windows and pipeline as in E6.7.
- **Limits**: a quarter of the share: ResNet-18 per stage from E12.9 (`limits.csv`; the third limit, on one inference, as well), transformer per kind of matrix from E18 (`limits.csv`, centre at the probe; no third limit, code 127, which |z| never passes). Codes: floor of 400, 1600 and 4 times the limit.
- **Width**: width of t0 times the factor of the law at the last renewal, both from the records of E17.2, E17.6 and E18.
- **B**: integer model against the float rule on the same codes, 8000 inferences per array and age, ages 1, 10^2, 10^4 and 10^6 t0. Healthy groups, over the network: tiles alike within a stage or kind of matrix, these by their group checks per image. The 13 faults of E15, and in the ResNet-18 bit 7 inverted in one inference of every window: tiles weighted by the tiles of their layer. `window sums`: the two sums; `with one inference`: the third limit as well.
- **Self-tests** at a renewal: the eight windows of E6.7 (six without a third limit) with shares 0.85 and 1.15 and with 0.95 and 1.05 of the limits, on every array and age. In the windows of the sum of squares the mean input code is -1 minus that of the probe, so that each of its bits is 0 in one window and 1 in another.
- **F**: RTL of one array per stage and per kind of matrix, 10^4 t0, 600 inferences, in every second array bit 6 of a converter at 1, against the integer model. The 4 groups of a tile of the first stage are driven twice.
- **R**: every register bit stuck at 0 and at 1, on the same eight arrays, judged as in E6.8 by six windows after one another (no fault twice, bit 6, bit 5 at 1, bit 7 inverted once, no fault). Harmful: a report is lost (`miss`) or added (`false`) in some window and group.
- **S**: yosys and OpenSTA with sky130_fd_sc_hd at 10 ns as in E6.7: the checker with 8 and with 4 groups and `input_sum`; controls: those of E6.7.
- **Intervals**: 95 %, 1000 resamples of the tiles within a stage or kind.

## Gates
- G1: the RTL equals the integer model on every vector, and without a fault of a register the reports of R equal it. G2: healthy windows reported over the network within 0.1 percentage points of the float rule at every age in both networks. G3: setup met at 10 ns by every block. G4: every sound group passes both self-tests. G5: every code and limit fits its register.

## Checks
- R0: the window values of the float rule equal the records of E17.2, E17.6 and E18; the controls equal E6.7. R3: the independent check rebuilds registers, windows and self-tests of some arrays of both networks with a scalar model of its own, simulates the RTL on random codes, coefficients, signs and limits, repeats the register faults of two arrays and the synthesis, and recomputes every table. R4: the input files are unchanged at the end of the run.

## Known before the run
- On one chip of 21 tiles of the ResNet-18 and all 84 of the transformer (four ages) 0.05 and 0.02 % of the healthy windows and 0.25 and 0.36 % of those with a fault differ between the integer model and the float rule; the shares differ by at most 0.01 and 0.04 points. The largest |b| was 596 in the transformer, past the 10 bits of E6.7. Two or four more fraction bits of the mean input code changed nothing.
- Pipeline check (one tile per stage and kind, one chip, two ages): no mismatch of the RTL, every group passes the self-tests. On its four arrays of the ResNet-18 the rate of the healthy windows differs by up to 0.19 points from the float rule, more than G2 allows on 549.

## Record
