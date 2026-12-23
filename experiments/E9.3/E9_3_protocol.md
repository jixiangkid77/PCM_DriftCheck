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

## Record
- Formal run `20261224_0231` (frozen at commit 803e932), 242 s. Outputs in `results/E9.3/20261224_0231/`, log `logs/E9.3/E9.3_20261224_0231.log`. The smoke run of the frozen code (`20261224_0230_smoke`) and its check passed.
- R0: alarm rate of every rule at t0 1.00 to 1.02 % at a nominal rate of 1 %. R2 PASS. R3 (`e93_check.py`): 15 items agree, PASS. R4 PASS.
- Alarm rate at a nominal 1 % (direct, t/t0 = 1, 10^2, 10^4, 10^6): `const_r` 1.02, 0.10, 0.06, 0.04 %; `band_r` 1.02, 0.93, 1.08, 1.06 %; `const_u` 1.02 to 0.04 %; `band_u`, `cusum_u` and `comb_u` 1.00 to 1.02 % at every age; `comb_uh` 1.01, 4.94, 4.64, 4.09 %. With the ratio readout the constant tolerances rise to 11.8 and 11.3 % at 10^6 t0, `band_r` to 1.62, `band_u` to 1.53, `comb_u` to 1.43, `cusum_u` to 1.19 %.
- P1: at a nominal 1 % the band is behind the constant tolerance for the open checksum column at 10^6 t0 (0.221 against 0.411; -0.190, -0.208 to -0.174), as in E9.2. P2: at 0.1 % it is ahead (0.353 against 0.176; +0.176, +0.160 to +0.194). P3: each at its best rate of t0, 0.03 % for both, 0.414 against 0.109 (+0.305, +0.285 to +0.327). Holm 0.003 for each of the six claims. The order at 1 % came from the operating point: the constant tolerance had fallen to a rate of 0.04 % by itself. At its best rate of t0 its power for the open checksum column falls from 0.566 at t0 to 0.109 at 10^6 t0, that of the band from 0.566 to 0.414; for the stuck checksum device from 0.337 to 0.230 against 0.337 to 0.775.
- With a probe of the same age, direct readout, n = 100, best rates of t0 (`const_u`, `band_u` 3 %; `cusum_u`, `comb_u` 0.01 %): the open checksum column, the stuck checksum device and the open data line are found in 0.97 to 1.00 of the windows at every age by all four rules. The data column open: 0.511, 0.511, 0.727, 0.717 at t0 and 0.238, 0.346, 0.680, 0.664 at 10^6 t0 (P4 +0.107, +0.098 to +0.117; P5 +0.318, +0.298 to +0.339; P6, against `band_r` with 0.014, +0.650, +0.625 to +0.674).
- With 1000 inferences the open data column reaches 0.798 (`cusum_u`), 0.766 (`comb_u`), 0.480 (`band_u`) and 0.414 (`const_u`) at 10^6 t0.
- The limits held from t0 (k and g fixed): the window rate stays at 0.94 to 1.07 % for `band_u`, `cusum_u` and `comb_u` at every age with the direct readout; with the ratio readout it is between 1.9 and 10.6 % after t0, for `const_u` up to 77 %.
- A probe of half the age is not enough on these inputs: `comb_uh` alarms in 4 to 5 % of the inferences at a nominal 1 % and, over the six rates and with the limits of t0, in 29 to 55 % of the fault-free windows; at matched windows it finds the open data column in 0.07. The mean of a uniform input is nearly the same in every inference, so the change of the probe residual since the last read acts as a constant offset, which a CUSUM collects. The probe has to be read again before the residual of the array has moved by a fraction of its spread.
- Records (`records/counts.npz`) are not in the history; they are attached to the releases of this repository.
