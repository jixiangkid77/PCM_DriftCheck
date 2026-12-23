# E13.1 protocol: the probe-corrected rules when a row, a column or the array shares part of the device deviations

Plan: `experiments/E13.1/E13_1_config.py`; code: `experiments/E13.1/E13_1_probe_correlated.py`; independent check: `experiments/E13.1/independent/e131_check.py`. The arrays are the evaluation arrays of E13 for the measured model (`E13_correlated_deviations.build_meas`: E9's branch 41, arrays 0 to 499, with E13's shared draws), read in E9's order; E11's laws are unchanged.

## Why
- With shared deviations the law for independent devices is wrong, and E13 kept the band inside its budget only by adding a covariance term that needs the shared fraction f. The probe removes from the residual what all inputs have in common, which is where a deviation shared along a column goes; what is left may still change its spread with age in a way the law does not know. The spread can also be measured.

## Definitions
- **Configurations**: the baseline and the 3 structures (row, column, array) x 2 quantities (drift exponent `nu`, programming deviation `prog`) x f in {0.1, 0.2, 0.3, 0.5} of E13; t/t0 = 1, 10, ..., 10^6; one read state per age; 2000 inferences per age, uniform inputs; both readouts.
- **Statistics**: `r`, the residual; `u` = r - a P, P the residual of the constant input of ones at the same age, a the mean of the input.
- **Limits** per array at t0 on 2000 inferences of its own (`SeedSequence([20261243, array])`, first of two streams), at 1 % per inference and group, z in units of its root mean square s0 there.
- **Rules**: `band_r`, `band_u`: |z| > theta0 times the scale of the age; `comb_u`: the band at 0.5 % and a two-sided CUSUM (reference value 0.35) of z over the scale, together 1 %, as in E14.1. Scale: E11's law rho(t) of the readout, which knows nothing of f; in `band_um` and `comb_um` measured: the root mean square of u over the 8 groups and 256 test inputs of the age (second stream), divided by that at t0, times the ratio scale for the ratio readout.
- **Faults** of group 0: one bit line of data column 0 open (polarity by the parity of the array); the checksum column open. Window power: windows of 100 inferences, k from the fault-free windows of the same configuration, rule and age (at most 1 %).
- **Metrics**: pooled false-alarm rate with BCa intervals over the arrays (2000 replicates, `SeedSequence([20261243, 91])`), its 90th percentile and largest value over the arrays, the share of arrays above 1.5 %; window power with intervals.

## Primary claims (f = 0.3, direct readout, t/t0 = 10^4; Holm over the four)
- P1: false-alarm rate, exponent shared per column: `comb_u` minus `band_r`.
- P2: false-alarm rate, programming deviation shared per row: `comb_um` minus `comb_u`.
- P3: window power for the open data line, programming deviation shared per column: `comb_um` minus `band_r`.
- P4: window power of `comb_um` for the open data line: programming deviation shared per column minus the baseline.

## Checks
- R0: the sums of squares of the residuals per array, age and readout equal those of E13 run 20261220_1907 (records not in the repository).
- R2: three arrays of the last configuration computed again inside the run, counts equal.
- R3: the independent check rebuilds a subset of arrays of five configurations (limits, scales, counts) and every table value from the records.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- Trials with other arrays: exponent shared per column at f = 0.1, false-alarm rate 11.5 % with the band and 0.91 % with the probe; programming deviation shared at f = 0.3, 1.97 % with the probe and the law.
- Smoke run (12 arrays, f = 0.3): largest rate over the ages after t0, over the six structures: `band_r` up to 39 %, `band_u` and `comb_u` 1.0 to 2.2 %, `band_um` and `comb_um` 0.96 to 1.02 %.

## Record
- Formal run `20261224_0303` (frozen at commit 2bda559), 2511 s. Outputs in `results/E13.1/20261224_0303/`, log `logs/E13.1/E13.1_20261224_0303.log`. The smoke run of the frozen code (`20261224_0301_smoke`) and its check passed.
- R0: 175 000 sums of squares equal E13's records, PASS. R2 PASS. R3 (`e131_check.py`): 23 items agree, PASS. R4 PASS.
- Largest false-alarm rate over the ages after t0, direct readout, f = 0.1, 0.2, 0.3, 0.5 (baseline: `band_r` 2.60 %, `band_u` and `comb_u` 1.04 %, `band_um` and `comb_um` 1.02 %):
  - exponent shared per column: `band_r` 15.4, 25.4, 32.8, 42.9 %; `band_u` and `comb_u` 1.00 to 1.03 %;
  - exponent shared per row or by the array: `band_r` 1.82 to 2.45 %; `band_u` and `comb_u` 1.00 to 1.03 %;
  - programming deviation shared per row, per column or by the array: `comb_u` 1.27 to 1.28, 1.57 to 1.61, 1.97 to 2.05, 3.19 to 3.51 %: the law for independent devices has the wrong shape there, and the probe does not repair it;
  - with the measured scale 1.00 to 1.03 % in every one of the 25 configurations, at every age after t0 and with both readouts (`band_um`, `comb_um`; largest rate of one array 1.92 % for `comb_um`; at most 1.8 % of the arrays above 1.5 %).
- With the ratio readout `band_r` reaches 40.6 % and `comb_u` 4.14 %; the baseline of `comb_u` is 1.66 %, with the measured scale 1.02 %.
- `band_r` is at 2.60 % in the baseline because each array sets its own limit here: the residual of an array depends on the offsets of its 8 groups, which change with age. With one limit for all arrays (E11, E9.3) its pooled rate is near 1 %.
- P1: -0.283 (-0.298 to -0.270), Holm 0.002. P2: -0.0068 (-0.0071 to -0.0066), Holm 0.002. P3: window power for the open data line 1.000 against 0.069 (+0.931, +0.909 to +0.950), Holm 0.003. P4: 0, both 1.000.
- The open data line and the open checksum column are found in at least 0.996 of the windows of 100 inferences by every rule on `u`, in every configuration and at every age shown in power.csv for the direct readout; `band_r` finds the open data line in 0.000 of them with an exponent shared per column (f = 0.3 and 0.5, from 10^4 t0).
- What the measured scale needs: 256 test inputs whenever the limits are renewed. A fault that is already present then enters the measured spread; its effect was not evaluated here.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
