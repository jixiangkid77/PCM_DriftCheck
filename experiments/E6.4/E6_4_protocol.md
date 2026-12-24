# E6.4 protocol: the digitized checker with 10-bit checksum columns and 8-bit data columns, and with every column at 10 bits, through the PWL band evaluator, on the arrays of E3.1

Plan: `experiments/E6.4/E6_4_config.py`; code: `experiments/E6.4/E6_4_mixed_width.py`; independent check: `experiments/E6.4/independent/e64_check.py`. The slice, the evaluator's widths and the gate (`E6Config`), E6.2's arrays, calibration ensemble, full scale and bootstrap weights (`E62Config`), the RTL helpers of E6 (`alarm_of`, `pwl_eval_int`, `seg_u_of_L`, `LMAX`), the physics (`E1Config`) and the law (`model.r_moments`) are unchanged.

## Why
- E6.2 found that the 8-bit checker of E6's design procedure exceeds the float band by 1.1 to 1.4 percentage points at every t >= 10 t0 (bit-true 2.3 to 3.0 % against 1.1 to 1.9 %): the rounding variance (1 + c^2/m) q^2 / 12 is 2.2 times the variance of the float residual at t0, the t0 statistic is dominated by rounding, whose tail is lighter than that of the drifted residual, and the digitized law scales the spread but not the shape. At 10 bits the gate held, but with the rounded register value per time point, not through the PWL evaluator.
- The checksum column carries 1 of the 1 + c^2/m. With the checksum columns at 10 bits (step q/4) and the data columns at 8 bits, the rounding variance falls to (1/16 + c^2/m) q^2 / 12, about 0.26 times the float variance at t0 (0.14 with every column at 10 bits). This step runs both through E6's design procedure, with the PWL evaluator, and E6.2's backtest.

## Definitions
- **Slice and arrays**: E6.2's (encoding b, sigma_nu = 0.02, m = 16, c = 1, ratio readout; E3.1 calibration arrays 0 ... 499, evaluation arrays 0 ... 499, N = 2000, E3's time grid t/t0 = 10^0 ... 10^8).
- **Codes**: FS = 2 max |s y| over every output of the calibration arrays at t0 (E6.2's), q_b = FS / 2^b; code = clip(round(s y / q_b), -2^(b-1), 2^(b-1) - 1) with b = b_ck for the K checksum columns and b = b_d for the C data columns.
- **RTL residual**: |(code_ck << log2 m) - c (sum of the m data codes << (b_ck - b_d))|, in units of q_(b_ck) / m: the data sum is shifted by b_ck - b_d bits to the step of the checksum codes.
- **Variants** (`E6_4_config.VARIANTS`): `b8_pwl` (E6.2's design), `b10_register` (E6.2's 10-bit rows), `b10_pwl`, `ck10_d8_pwl`, `ck10_d8_register`.
- **Design per variant** (E6's procedure): theta0_code = the (1 - FPR0) quantile of the RTL residual at t0 over the calibration arrays; the digitized law rho_dig(L) = sigma_dig(sigma(L)) / sigma_dig(sigma(0)) with sigma_dig^2 = sigma^2 + (q_ck^2 + c^2 q_d^2 / m) / 12 (for equal steps E6's (1 + c^2/m) q^2 / 12) and sigma(L) E6's 49-point interpolant of E3.1's law; f(L) = theta0_code rho_dig(L) 2^f, f = 3 fraction bits. `pwl`: 32 segments uniform in L on [0, ln 10^8], base and end of each segment rounded, 8 interpolation bits, register width W_R = b_ck + log2 m + 2 + f; `register`: f(L) rounded per time point.
- **Alarm**: (RTL residual << f) > threshold (`alarm_of`); float reference: |s r| > theta0 rho(t) (E3.1's).
- **Rates**: E6.2's (pooled false-alarm rate per variant and t, 95 % percentile intervals from 2000 replicates of the evaluation arrays with E6.2's weights, the paired difference bit-true minus float per array, the share of clipped codes), the threshold relative to the float band (f_int 2^-f q_ck / m / (theta0 rho(t))) and the PWL representation error on 481 points of L.
- **Gate of E6**: |bit-true - float| at most 0.005 at every t, per variant.

## What is done
- Outputs `fpr_bittrue.csv`, `band_error.csv`, `design.json` (theta0, FS, q, and per variant theta0_code, W_R, the data shift, the residual width, the PWL coefficients and whether they fit W_R, the largest PWL error, the threshold at t0 over the float band), `records/counts.npz` (per array and t: float, float per group, bit-true per variant, clipped codes, weights).

## Checks
- **R0**: theta0, FS, the float counts per array, group and t, the 8-bit PWL counts and coefficients, theta0_code at 8 and 10 bits and the 10-bit register counts equal to E6.2 run 20261220_1350 (`design.json`, `records/counts.npz`, not in the repository).
- **R1**: the mixed-width rounding variance equals E6's for equal steps.
- **R3**: the independent check `experiments/E6.4/independent/e64_check.py`, written from this protocol only.
- **R4**: input files unchanged during the run; the PWL coefficients fit W_R.

## Known before the freeze
- E6.2's full-size results for `b8_pwl` and `b10_register` (gate failed at 8 bits with a largest difference of 0.0136, held at 10 bits with 0.0008); the reduction of the rounding variance by the 10-bit checksum columns follows from the definitions above.
- A smoke run (20 calibration and 12 evaluation arrays, 300 inferences) passed R1 and R4. Largest |bit-true - float|: `b8_pwl` 0.0085, `b10_register` and `b10_pwl` 0.0044, `ck10_d8_pwl` and `ck10_d8_register` 0.0032; theta0_code 14 (8 bits) and 40 (10-bit checksum columns, both variants); the threshold at t0 over the float band 1.48 at 8 bits and 1.05 with 10-bit checksum columns.
- The independent check, written from this protocol, reproduced the smoke run with no difference and found each of 22 errors planted in the records, the tables and the log. It takes about 3 to 5 minutes on a full run.
- Expected run time about 3 minutes on one core.

## Record
- Formal run `20261220_1914` (frozen at commit 3521dd8), 77 s. Outputs in `results/E6.4/20261220_1914/`, log `logs/E6.4/E6.4_20261220_1914.log`, output of the independent check in `independent_check.txt`. The smoke run of the frozen code (`20261220_1907_smoke`) and its check passed.
- R0: theta0, FS, the float counts, the 8-bit PWL coefficients and counts, theta0_code at 8 and 10 bits and the 10-bit register counts equal to E6.2: PASS. R1 PASS. R4 PASS (the PWL coefficients of every variant fit W_R).
- R3 (`e64_check.py`, about 3 minutes): 107 items agree; 1 differs. The check reads the first progress line of the log ("100 of 500 evaluation arrays") as the last; the log ends the progress lines with "500 of 500 evaluation arrays". Every recomputed number equals the run's. The check was corrected to read the last progress line and repeated: 108 items agree, PASS (`independent_check.txt`; the first report is `independent_check_first.txt`).
- Gate of E6 (largest |bit-true - float| over t):
  - `b8_pwl` 0.0136: FAIL, as in E6.2.
  - `b10_register` and `b10_pwl` 0.0008: PASS.
  - `ck10_d8_pwl` and `ck10_d8_register` 0.0033: PASS.
  - The PWL and register thresholds give the same counts at 10 bits and with 10-bit checksum columns.
- `ck10_d8_pwl`:
  - Bit-true rate against float, difference with its interval: t0 0.89 % against 1.10 % (-0.22, -0.28 to -0.16 percentage points); 10 t0 1.33 % against 1.07 %; 10^2 t0 the largest difference, +0.33 (+0.30 to +0.36) percentage points; 10^3 t0 1.53 % against 1.22 %; 10^8 t0 2.05 % against 1.89 %.
  - Threshold at t0 1.085 times the float band, 0.968 to 0.983 times it from 10 t0 on.
  - theta0_code 36; W_R 19 bits; residual 15 bits; data sum shifted by 2 bits; largest PWL error 3.6 %.
- `b10_pwl`:
  - Differences from -0.07 to +0.08 percentage points.
  - Threshold at t0 1.055 times the float band.
  - Largest PWL error 4.1 %.
- `b8_pwl`: the threshold at t0 is 1.57 times the float band.
- At 10^8 t0 the float band itself exceeds the budget criterion with the ratio readout (E3.1), and the 10-bit variants follow it.
- Records (`records/counts.npz`) are not in the history; they are attached to the releases of this repository.

