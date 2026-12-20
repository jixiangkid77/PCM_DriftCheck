# E5.1 protocol: fault classes under the provisional statistics, at ensemble scale

Plan: `experiments/E5_1_config.py`; code: `experiments/E5_1_fault_classes.py` (part B uses the engine of `experiments/E9_1_fault_classes.py`); independent check: `experiments/E9_1_independent/e91_check.py` (part B) and `experiments/E5_1_independent/e51_check.py` (part A). Physics (`E1Config`), the grid (`E3Config`), the arrays and inputs (`E3_1_backtest_scale.build_array`, E3.1 branches 15/16 for calibration and 25/26 for evaluation), the residual model (`model.r_moments`, `model.predict_p1`) and E5's class arithmetic (`E5_fault_class_coverage.class_dm`) are unchanged.

## Why
- The fault-class table of E5 used the 20 arrays of E3 and gave no intervals. Part A repeats it on 500 evaluation arrays with theta0 from an independent calibration ensemble and array bootstrap intervals.
- Part B applies the fault classes of E9.1 (cells, several cells, rows, bit lines, word lines, inputs, column readout and ADC, abnormal drift, the ratio reference cell, bridges) to the provisional statistics, so that both device statistics are covered by the same definitions.

## Definitions
- **Part A**: encodings a and b, sigma_nu = 0.02, m = 16, c = 1, ratio readout, E3's time grid t/t0 = 10^0 ... 10^8, N = 2000.
  - Arrays: the first 500 evaluation arrays of E3.1; theta0 = the 99 % quantile of |s r| at t0 pooled over the 500 calibration arrays of E3.1 (as E3.1); band theta0 rho(t), mu_hat(t) of `model.r_moments` for encoding a, 0 for b; statistic |s r - mu_hat| with r as E3.1 forms it (float32).
  - Classes and their arithmetic as E5 (`class_dm`): `sa0`, `sa1`, `soft_abs` 0.3 and 0.95, `sign_flip`; a trial is a random (array, row, data column, inference, branch, sign); per class and t 20,000 trials from `SeedSequence([20260821, 19, encoding id, sigma index, m index, c index])`, drawn in E5's order (class, then t; array, row, column, inference, branch, sign). r' = r - lam x_i dM; a hit when |s r' - mu_hat| exceeds the band.
  - Reported per encoding, class and t: p1 = hits / trials, a 95 % percentile interval from 2000 array bootstrap replicates (weights `SeedSequence([20260821, 29, encoding id])`; replicate p1 = sum_a w_a hits_a / sum_a w_a trials_a), the model p1 of `model.predict_p1`, N90 = ln 0.1 / ln(1 - p1) (E5's definition), the fault-free rate of the band on the same arrays.
- **Part B**: the engine, classes, positions, datapaths, count rule, summaries and keep and d_min definitions of E9.1 on `prov_s0.02_m16_c1` and `prov_s0.02_m16_c2` (encoding b of the E3.1 arrays; the provisional model has no read noise, so the read conductances are the drifted ones). Analog datapath: E3.1's band, theta0 from the E3.1 calibration ensemble, rho(t) from `model.r_moments` (ratio and direct readouts). Digitized datapath as E9.1 with 12-bit ADCs (lifetime full scale per readout; the stuck-bit classes cover bits 0 ... 11): at 8 bits the quantization variance exceeds the provisional sigma(t0)^2, where the band is outside its assumptions. Stuck devices have nu = 0; abnormal drift raises the device's nu; the reference cell is E3's ratio reference cell. Seeds as E9.1 (positions and bootstrap weights by (m, c)).
- **Labels**: Part A keeps E5's semantics: a new random position for every trial, so its p1 is a per-inference hit rate averaged over positions (including false alarms) and its N90 = ln 0.1 / ln(1 - p1) is not the latency of one persistent fault; Part B gives the per-instance quantities. The Part A intervals are conditional on theta0.

## What is done
- Part A: `table.csv` and `records/table.npz` (per encoding: hits and trials per class, t and array, the band counts, theta0, the band, mu_hat). Part B: `detection.csv`, `keep.csv`, `dmin.csv`, `calibration.csv`, `fault_free.csv`, `audit.csv`, `records/<configuration>.npz`.

## Checks
- **R0**: Part A, theta0 and the band counts of both encodings equal to E3.1 (results/E3.1/20261220_0404, counts) for the first 500 arrays; Part B, theta0 equal to E3.1's right after the calibration (the run stops otherwise), and the band counts of the analog datapath equal to E3.1 where E3.1 has the record (ratio readout at c = 1 and 2, direct readout at c = 1); a missing record of the ratio readout fails.
- **R1**: the end-to-end audit of E9.1 for Part B.
- **R2**: the summaries recomputed from the records by the independent checks.
- **R3**: the independent checks.
- **R4**: input files unchanged during the run.

## Known before the freeze
- With the 8-bit full scale of the E4/E6 convention the quantization variance was about 1.5 times the provisional sigma(t0)^2 (about 1 % under the measured statistics), and a separate check measured a digitized fault-free rate of 2.1 to 2.8 % at every t > t0; with a lifetime full scale and 12 bits it is 1.6 % (ratio) and 0.6 % (direct) of sigma(t0)^2 in a smoke run. The checks of the first version of E9.1 apply to part B.
- A smoke run (12 arrays, 300 inferences) passed the self-tests, R1 and R4.
- Expected run time about 1 hour on one core.
