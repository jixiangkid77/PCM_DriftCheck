# E3.3 protocol: an error of the clock that gives the age of the array

Plan: `experiments/E3.3/E3_3_config.py`; code: `experiments/E3.3/E3_3_clock_error.py`; independent check: `experiments/E3.3/independent/e33_check.py`. The arrays are read with E9.3's functions (measured model `hermes1`, g_min 0.05, one read state per age, uniform inputs); the law is E9's `MeasuredLaw` with read noise.

## Why
- rho(t) is a function of the age since programming. The checker takes the age from a clock; a clock that was reset, a power-down that was not counted or a programming time that was not stored gives another age. How large may that error be before the false-alarm rate leaves its budget?

## Definitions
- **Arrays**: calibration, E9's branch 31, arrays 0 to 499 at t0; evaluation, branch 47 (new), arrays 0 to 999, 2000 inferences at t/t0 = 1, 10, ..., 10^6. Both readouts.
- **Rules** of E9.3 at a nominal 1 % per inference and group: `band_r` on the residual, `band_u` and `comb_u` (band at 0.5 % and CUSUM) on the residual corrected by a constant probe of the same age. Limits from all calibration arrays together.
- **Clock error**: rho is taken at f times the true age, f = 0.1, 0.25, 0.5, 0.8, 1, 1.25, 2, 4, 10, an assumed age below t0 as t0. The probe is read, not computed, so the error does not reach it.
- **Metrics**: pooled false-alarm rate with BCa intervals over the arrays (2000 replicates, `SeedSequence([20261245, 91])`); per rule, readout and f the smallest and largest rate over the ages (all, and from 10^2 t0), and whether the largest is at most 1.5 %.

## Primary claims (direct readout, `comb_u`, t/t0 = 10^4; Holm over the four)
- P1 to P4: false-alarm rate with an assumed age of 0.5, 2, 0.1 and 10 times the true one minus the rate with the true age.

## Checks
- R2: the first 25 evaluation arrays computed again inside the run, counts equal.
- R3: the independent check rebuilds the limits, the law, the counts of a subset of arrays and every table value.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- With a normal residual and the law of the direct readout, an error of a factor of 2 would move the rate between 0.73 and 1.34 %, a factor of 10 between 0.66 and 1.46 %, with the ratio readout up to 2.46 %.

## Record
- Formal run `20261224_0328` (frozen at commit 6583c83), 303 s. Outputs in `results/E3.3/20261224_0328/`, log `logs/E3.3/E3.3_20261224_0328.log`. The smoke run of the frozen code (`20261224_0327_smoke`) and its check passed.
- R2 PASS. R3 (`e33_check.py`): 12 items agree, PASS. R4 PASS.
- Smallest and largest false-alarm rate over the ages, direct readout, `comb_u`, assumed age 0.1, 0.25, 0.5, 0.8, 1, 1.25, 2, 4 and 10 times the true one: 0.34 to 1.01, 0.56 to 1.01, 0.77 to 1.01, 0.93 to 1.01, 1.00 to 1.01, 1.01 to 1.12, 1.02 to 1.37, 1.03 to 1.78, 1.04 to 2.35 %. From 10^2 t0 on, a factor of 10 either way keeps it between 0.50 and 1.42 %. `band_u` and `band_r` behave alike (at most 2.50 and 2.54 %).
- Ratio readout, whose rate is already 1.52 % (`comb_u`), 1.64 % (`band_u`) and 1.70 % (`band_r`) at the true age: too young an age raises it, up to 2.81 % at a tenth of the age, too old an age lowers it.
- P1 to P4 (`comb_u`, direct, 10^4 t0): -0.043, +0.035, -0.175 and +0.093 percentage points for 0.5, 2, 0.1 and 10 times the age; Holm 0.002 each.
- The error matters most in the first two decades, where rho(t) of the direct readout falls fastest; an age that is known within a factor of 2 keeps the direct readout within 1.5 % at every age.
- Records (`records/counts.npz`) are not in the history; they are attached to the releases of this repository.
