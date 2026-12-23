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

## Results
(after the run)
