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

## Results
(after the run)
