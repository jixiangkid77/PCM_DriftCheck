# E6.2 protocol: the bit-true false-alarm backtest of E6 at ensemble scale

Plan: `experiments/E6.2/E6_2_config.py`; code: `experiments/E6.2/E6_2_bittrue_scale.py`; independent check: `experiments/E6.2/independent/e62_check.py`. The digitized checker (RTL residual, PWL band evaluator, its helpers `alarm_of`, `pwl_eval_int`, `seg_u_of_L` and `LMAX` of `experiments/E6/E6_checker_flow.py`), the slice, bit widths and gate (`E6Config`), the physics (`E1Config`), the arrays (`E3_1_backtest_scale.build_array`, E3.1 branches 15/16 and 25/26) and the law (`model.r_moments`, `model.sigma_digitized`) are unchanged.

## Why
- E6 designed the digitized checker on the 20 arrays of E3 and compared its bit-true false-alarm rate with the float band on the same arrays (figure 3(b) of the paper). Here the same design procedure and the comparison run at ensemble scale, with an independent calibration ensemble and intervals.

## Definitions
- **Slice**: encoding b, sigma_nu = 0.02, m = 16, c = 1, ratio readout, E3's time grid t/t0 = 10^0 ... 10^8, N = 2000 inferences.
- **Calibration** (the first 500 calibration arrays of E3.1): theta0 = the 99 % quantile of |s r| at t0 (E3.1's; r rounded to float32); full scale FS = 2 max |s y| at t0 over every column and inference of the calibration arrays, from the float64 outputs (E4/E6's convention); LSB q_b = FS / 2^b for b in {6, 8, 10}; code = clip(round(s y / q_b), -2^(b-1), 2^(b-1) - 1); RTL residual |(code_ck << log2 m) - c sum_j code_j|; theta0_code(b) = its 99 % quantile at t0.
- **Bands**: float band theta0 rho(t), rho from `model.r_moments` (E3.1's); digitized band theta0_code(b) rho_dig(b, t) 2^f in units of 2^-f code (f = 3 fraction bits), rho_dig = sigma_digitized(sigma(L), q_b, m) / sigma_digitized(sigma(0), q_b, m) with sigma(L) interpolated linearly on 49 points of L in [0, ln 10^8] (E6's interpolant). At 8 bits the threshold comes from the 32-segment PWL evaluator with 8 interpolation bits whose coefficients are formed from theta0_code(8) exactly as E6 forms them (base and end of each segment rounded); at 6 and 10 bits from the rounded register value per t. Control: the analog law after the ADC, theta0_code(8) sigma(L)/sigma(0) 2^f.
- **Alarm**: (RTL residual << f) > threshold, per group and inference (`alarm_of`); float: |s r| > theta0 rho(t).
- **Rates** on the first 500 evaluation arrays of E3.1: the pooled false-alarm rate of each rule per t, 95 % percentile intervals from 2000 array bootstrap replicates (weights `SeedSequence([20260821, 62])`), and the paired difference bit-true minus float per array with its interval; the share of clipped codes (codes at either end of the range after clipping). The intervals are conditional on the calibration.
- **Band representation error**: |f_hw - f_exact| / f_exact of the PWL at 8 bits on 481 points of L (figure 3(a)).

## What is done
- Outputs: `fpr_bittrue.csv`, `band_error.csv`, `design.json` (theta0, FS, q, theta0_code, the PWL coefficients, whether they fit the register widths, how many differ from `rtl/E6/pwl_case.vh`), `records/counts.npz` (per array and t: float, bit-true and control counts, float counts per group, clipped codes, bootstrap weights).

## Checks
- **Gate of E6**: |bit-true - float| at most 0.005 at 8 and 10 bits, at every t (reported; E6's statistical gate).
- **R0**: theta0 and the float band counts per array, group and t equal to E3.1 (the counts of `b_s0.02_m16_c1_ratio`, first 500 arrays).
- **R3**: the independent check `experiments/E6.2/independent/e62_check.py`, written from this protocol only.
- **R4**: input files unchanged during the run; the PWL coefficients fit the register widths of E6.

## Known before the freeze
- A smoke run (20 calibration and 12 evaluation arrays, 300 inferences) passed R4; the gate failed there (largest difference 0.0085).
- A full-size run with the run's seeds: theta0 and the float counts equal to E3.1; FS 34.31 (29.98 on E6's 20 arrays); theta0_code 10, 13 and 35 at 6, 8 and 10 bits; the 64 PWL coefficients fit the register widths and all differ from `rtl/E6/pwl_case.vh`, which was formed on E6's 20 arrays; largest band representation error 1.42 %. The gate fails at 8 bits: bit-true minus float -0.0010 at t0 and +0.0114 to +0.0136 at every t >= 10 t0 (largest at 10^3 t0, interval +0.0123 to +0.0148; bit-true 2.3 to 3.0 % against 1.1 to 1.9 % for the float band). At 10 bits it holds (-0.0005 to +0.0008); at 6 bits the difference reaches +0.027.
- At 8 bits the rounding variance (1 + c^2/m) q^2 / 12 is 2.2 times the variance of the float residual at t0 (0.14 at 10 bits, 35 at 6 bits). The t0 statistic is then dominated by rounding, whose tail is lighter than that of the drifted residual, and rho_dig scales the spread but not the shape. The smoke's failure of the gate is therefore not a small-sample effect; the run reports the 8-bit result of E6's design procedure at ensemble scale.
- Expected run time about 3 minutes on one core.

## Record
- Formal run `20261220_1350` (frozen at commit 13cba59), 118 s. Outputs in `results/E6.2/20261220_1350/`, log `logs/E6.2/E6.2_20261220_1350.log`, output of the independent check in `independent_check.txt`. Tables and `design.json` equal to the full-size run in "Known before the freeze".
- R0: theta0 and the 36,000 float band counts equal to E3.1: PASS. R4 PASS (coefficients within the register widths). R3 (`e62_check.py`, about 2 min, every evaluation array rebuilt): PASS (60 lines, none differing).
- Gate of E6: FAIL at 8 bits (largest difference 0.0136), holds at 10 bits (largest 0.0008).
- 8 bits, bit-true and float rates: t0 1.00 % and 1.10 % (difference -0.10 percentage points, interval -0.20 to -0.00); 10 t0 2.39 % and 1.07 %; 10^4 t0 2.62 % and 1.34 %; 10^8 t0 3.03 % and 1.89 %. The difference lies between +1.14 and +1.36 percentage points at every t >= 10 t0, every interval clear of 0.
- Control (the analog law after the ADC at 8 bits): 1.00 % at t0, 0.02 to 0.10 % at t >= 10 t0, so the rounding term of rho_dig is needed; the excess of the digitized band at 8 bits is the change of shape noted in "Known before the freeze".
- Band representation error of the PWL at 8 bits: largest 1.42 %. Clipped codes: at most 0.33 % at 8 bits (10^8 t0), 1e-7 at 10 t0.
- Figure 3(b) of the paper (E6, 20 arrays, FS 29.98, largest difference 0.0042 at 8 and 10 bits) does not hold at ensemble scale at 8 bits for this slice; at 10 bits it does.
- Records (`records/counts.npz`) are not in the history; they are attached to the releases of this repository.
