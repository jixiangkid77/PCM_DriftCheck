# E6.5 protocol: the probe-corrected band and CUSUM in hardware

Plan: `experiments/E6.5/E6_5_config.py`; code: `experiments/E6.5/E6_5_probe_checker.py`; RTL: `rtl/E6.5/probe_checker.v`, `rtl/E6.5/input_sum.v`; testbench: `tb/E6.5/tb_probe_checker.v`; independent check: `experiments/E6.5/independent/e65_check.py`. The arrays, limits, laws and probes are those of E14.1 run 20261224_0223 (rule `comb_pm`, direct readout, one read state per age); the synthesis flow and the control are those of E6.1.

## Why
- E14.1 evaluates the rule in floating point on the codes of the converters. This step gives it a datapath, checks that the finite widths leave its false-alarm rate and its detection unchanged at the design point of the trained network, and measures its area, timing and power against the checker without a probe (E6.1). E6.3 had taken its threshold code from another design point.

## Definitions
- **Checker** of one tile, one group per clock, K = 8 groups. All quantities in units of the data code step over 16:
  - r = 4 y_ck - sum_j y_j (10-bit checksum code, sixteen 8-bit data codes);
  - A, the mean input code of the inference, 8 bits: the sum of the 128 input codes, rounded, from `input_sum` (8 codes per clock), one per tile;
  - coefficient of group k: P_k divided by the mean input code of the probe, 12 bits with 7 fraction bits; u = r - A coef_k, with 1 fraction bit;
  - alarm: |u| > band, or S+ = max(0, S+ + u - ref) or S- = max(0, S- - u - ref) above the CUSUM limit; an alarm clears both; band, ref and limit are 10-bit registers, c s, 0.35 s and h s with s = s0 rho(t) and c, h the limits of `comb_pm`;
  - decision: a group is reported when it alarms at least k times in 100 inferences, k from E14.1's calibration runs at t0.
  - Coefficients and registers are written when the probe is read; the tile needs no evaluator of rho(t).
- **B**: the integer model on the 560 arrays, 8000 inferences, t/t0 = 1, 10^2, 10^4, 10^6: false-alarm rate, reports, and window power (matched k, n = 100) for the data line open, bit 7 of a data ADC stuck at 0, bits 6 and 5 stuck at 1, and a checksum device stuck, each against the float rule on the same codes, with BCa intervals over the 70 blocks (2000 replicates, `SeedSequence([20261244, 11])`).
- **F**: RTL simulation of 6 arrays with 8 groups at 10^4 t0, 600 consecutive inferences, every second array with the data line open; alarms and reports against the integer model; the mean input code comes from the RTL of `input_sum`.
- **S**: yosys and OpenSTA with sky130_fd_sc_hd (typical corner, 10 ns, ideal clock, no parasitics) for E6.1's checker (control), the checker with band register only, with the probe, with probe and CUSUM, with the decision as well, and `input_sum`. Power: OpenSTA estimate with 0.2 transitions per clock at every input, propagated; for comparison between the variants.

## Gates
- G1: RTL equals the integer model on every vector. G2: false-alarm rate within 0.1 percentage points of the float rule at every age. G3: setup met at 10 ns by every block.

## Checks
- R0: (a) every code fits its width; (b) the control equals E6.1 (790 cells, 7333.2832 um2, slack 3.028 ns).
- R3: the independent check recomputes the counts of a subset of arrays with a scalar integer model of its own, simulates the RTL on random vectors with the expected values of that model, repeats the synthesis of every variant, and recomputes every table value.
- R4: every number in this Record traces to a table, a report or the log.

## Known before the run
- Trials on 16 arrays with another seed: with 0, 1 and 2 fraction bits of u the false-alarm rate was within 0.10, 0.03 and 0.02 percentage points of the float rule; with two bits fewer than 0 it was off by 0.24. One fraction bit was chosen. The largest limit code was 281 of 1023. The RTL agreed with the integer model on 3200 vectors; area 6.4 thousand gate equivalents with probe and CUSUM against 2.0 for the control.

## Record
- Formal run `20261224_0617` (frozen at commit 1470710), 99 s. Outputs in `results/E6.5/20261224_0617/`, log `logs/E6.5/E6.5_20261224_0617.log`. The smoke run of the frozen code (`20261224_0539_smoke`) and its check passed.
- G1 PASS: 0 mismatches on 28 800 vectors (320 alarms). G2 PASS: false-alarm rate within 0.014 percentage points of the float rule at every age. G3 PASS: smallest setup slack 1.730 ns at 10 ns.
- R0: (a) every code fits its width: coefficient at most 497 of 2047, band 177, limit 911 and reference 19 of 1023, mean input code 63 of 255; (b) the control equals E6.1. R3 (`e65_check.py`): 15 items agree, PASS. R4 PASS.
- **B**: false-alarm rate at t0, 10^2, 10^4, 10^6 t0: 1.003, 1.054, 1.139, 1.212 % (float rule 1.012, 1.067, 1.152, 1.224 %). Groups reported in fault-free windows with k = 7: 0.84, 1.12, 1.39, 1.76 % (0.87, 1.15, 1.43, 1.82 %). Window power below the float rule by at most 0.0046: at 10^4 t0 data line open 0.395 (0.397), bit 7 stuck at 0 0.952 (0.952), bit 6 stuck at 1 0.908 (0.909), bit 5 stuck at 1 0.622 (0.627), checksum device stuck 0.550 (0.553).
- **S**, sky130, typical corner, 10 ns:

| block | cells | area (um2) | gate equivalents | flip-flops | slack (ns) | power (mW, estimate) |
|---|---|---|---|---|---|---|
| E6.1's checker (control) | 790 | 7333 | 1954 | 1 | 3.028 | 0.65 |
| band register | 667 | 6633 | 1767 | 48 | 4.139 | 0.78 |
| with the probe | 1478 | 14943 | 3981 | 165 | 4.373 | 1.87 |
| with probe and CUSUM | 2193 | 23905 | 6369 | 345 | 1.821 | 2.87 |
| with the window decision | 2553 | 25317 | 6745 | 384 | 1.730 | 3.06 |
| `input_sum`, one per tile | 290 | 2694 | 718 | 15 | 4.421 | 0.29 |

- The checker with probe and CUSUM is 3.3 times the area of E6.1's checker; it needs no evaluator of rho(t), since the registers are written when the probe is read. The figures include the coefficients and the CUSUM state of the 8 groups and the three limits.
- The power figures rest on an assumed activity (0.2 transitions per clock at every input) and serve only to compare the blocks.
- Records (`records/counts.npz`) are not in the history; they are attached to the releases of this repository.
