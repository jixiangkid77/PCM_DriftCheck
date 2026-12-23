# E9.3 protocol: the nominal rate of a check that is judged by its alarms in a window

Plan: `experiments/E9.3/E9_3_config.py`; code: `experiments/E9.3/E9_3_operating_point.py`; independent check: `experiments/E9.3/independent/e93_check.py`. The measured model `hermes1` (g_min 0.05), E9's array builder and E11's laws (`build_laws`) are unchanged.

## Why
- E9.2 set every rule to 1 % per inference and group and judged a group by the number of alarms in a window. At 10^6 t0, with the direct readout, a constant tolerance then found an open checksum column in more windows than the band. The direct residual shrinks with age, so the constant tolerance had moved to a lower rate by itself, and at a fixed window false-alarm rate a lower rate with fewer alarms required can be the better choice. The nominal rate has to be part of the comparison.

## Definitions
- **Arrays**: R = C = 128, m = 16, c = 1, uniform inputs, one read state per age, t/t0 = 1, 10, ..., 10^6, 2000 inferences per age. Calibration: E9's branch 31, arrays 0 to 499; evaluation: branch 45 (new), arrays 0 to 999. Both readouts (ratio with one reference cell).
- **Statistics**: `r`, the residual; `u` = r - a P, P the residual of a constant input (all ones) read at the same age, a the mean of the input; `uh`, as `u` with P read at half the age (own read noise, `SeedSequence([20261241, branch, array])`; at t0: the same read).
- **Rules** at each nominal rate p of 3 %, 1 %, 0.3 %, 0.1 %, 0.03 % and 0.01 %, limits from all calibration arrays together at t0, z in units of its root mean square s0 there:
  - `const_*`: |z| > the (1 - p) quantile; `band_*`: the same limit times rho(t), E11's law of the readout; for `uh` rho^2(t) gains mean a^2 times the variance of P(t) - P(t/2) over the calibration arrays, in units of s0^2;
  - `cusum_u`: two-sided CUSUM of z / rho(t), reference value 0.35, restarted after an alarm, limit at the rate p; `comb_*`: the band at p / 2 together with the CUSUM, its limit set so that both together keep p.
- **Faults** of group 0: checksum column open (both bit lines), a checksum device stuck at the farther of g_min and 1, one bit line of a data column open (its polarity by the parity of the array), the data column open.
- **Window decisions** of n = 100 and 1000 inferences at a window false-alarm rate of exactly 1 %: faulty when at least k inferences raise an alarm, and with probability g when k - 1 do; k and g from the fault-free evaluation windows of the same age (`power`), or from those at t0 and held (`window_rate_held`, `power_held`).
- **Best rate** of a rule: the nominal rate with the largest mean power over the four faults at t0, for each readout and n; it is then kept at every age.
- **Intervals**: BCa over the evaluation arrays (2000 replicates, `SeedSequence([20261241, 91])`), limits, k and g fixed.

## Primary claims (direct readout, n = 100, t/t0 = 10^6; Holm over the six)
- P1: power of `band_r` minus `const_r` at a nominal rate of 1 %, checksum column open; P2: the same at 0.1 %; P3: the same with each rule at its best rate.
- P4: `band_u` minus `const_u`, P5: `comb_u` minus `band_u`, P6: `comb_u` minus `band_r`, each at its best rate, data column open.

## Checks
- R0: E9's builder and streams are imported unchanged; the alarm rate of every rule at t0 is near its nominal rate.
- R2: the first 25 evaluation arrays computed again inside the run, counts equal.
- R3: the independent check rebuilds the limits from the calibration arrays, the counts of a subset of evaluation arrays, and every table value.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- E9.2 at 1 % (hermes1_new, 10^6 t0, direct, n = 100): checksum column open 0.385 with the constant tolerance and 0.191 with the band.
- Smoke run (branch 46, 40 calibration and 40 evaluation arrays): at 10^6 t0 the band had the lower power at 1 % and the higher at 0.03 % and below. With a probe read at half the age the window rate of the CUSUM, k held from t0, rose to 35 to 50 % on these inputs, whose mean is nearly the same in every inference; with a probe of the same age it stayed at 1 %.

## Results
(after the run)
