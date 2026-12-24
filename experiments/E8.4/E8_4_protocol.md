# E8.4 protocol: the transient after a fault appears within a stream (E8.1) on the arrays of E3.1, with intervals, a detectable large fault and the rules of E8.3

Plan: `experiments/E8.4/E8_4_config.py`; code: `experiments/E8.4/E8_4_transient_scale.py`; independent check: `experiments/E8.4/independent/e84_check.py`. Physics (`E1Config`), the arrays (`E3_1_backtest_scale.build_array`, E3.1 branches 15/16 and 25/26), the laws (`E3_2_ratio_robustness.build_laws`), the rule definitions and E8.3's helpers (`array_at`, `ewma_prev`, `ewma_from`, `ewma_stats`, `cusum_h`, `array_ratio`) and E4's fault model are unchanged.

## Why
- E8.1 followed, on the 20 arrays of E3 and without intervals, the excess alarm rate of a faulty stream over the healthy stream of the same group after a fault appears (figure 7 of the paper): the band keeps its excess while the online estimators absorb the fault. Here the same trajectories run on E3.1's ensembles with intervals, with the probe and CUSUM rules of E8.3, both readouts, and a fault that the band detects at t0.

## Definitions
- **Configuration**: encoding b, sigma_nu = 0.02, m = 16, c = 1 (E8.1's slice), both readouts (ratio z = s r, direct z = r), t/t0 in {1, 10^2, 10^4}, N = 2000 inferences per time point; the horizon is three circular passes of the stream (6000 inferences), as in E8.1. Calibration arrays 0 ... 499 and evaluation arrays 0 ... 499 of E3.1.
- **Calibration** (at t0, E8.3's definitions and values): theta0 and theta_p (the (1 - FPR0) quantiles of |z| and of the probe statistic |r - x-bar P|), the four EWMA thresholds, sigma_p0 (the law value of the probe statistic at t0) and h for k = 0.35 and k = 1.0 (bisection in log h on [0.3, 200], 50 steps, the smallest h whose pooled alarm rate at t0 is at most FPR0 = 1 %).
- **Rules** (alarm per inference of the faulty group; sc = s with the ratio readout, 1 direct):
  - `band`: |z| > theta0 rho(t);
  - `probe`: |sc (r - x-bar P)| > theta_p rho_p(t), with P the probe residual of the time point read before the fault;
  - `ewma_g6`, `ewma_g10`, `ewma_p6`, `ewma_p10`: |z_n| / sqrt(v_{n-1}) > k with E8's EWMA estimator v of z^2 per group (g) or of the mean of z^2 over the K groups (p), alpha = 2^-6 and 2^-10, started from the healthy steady state (the state before the first inference on the last of three circular passes over the healthy stream) and then fed the stream of the horizon;
  - `cusum_probe`, `cusum_probe_k1`: E8.3's two-sided CUSUM with restart on x_n = sc (r_n - x-bar_n P) / (sigma_p0 rho_p(t)), k = 0.35 and 1.0, S+ = S- = 0 before the first inference of the horizon.
- **Faults** (appearing at the first inference of the horizon, persistent through it):
  - `device_0.3`, `device_0.95`: E4's fault as in E8.1 and E8.3, the programmed conductance g0 of one data device changed to max(g0 +- delta, g0_floor), drifting with the exponent drawn for the original device; the residual changes by -lambda x_i e(t), e(t) = +-(g_new - g0) (t/t0)^(-nu) (sign + for the positive device of the pair); 2000 positions per fault, drawn once from `SeedSequence([20261233, 87])` in the order of the fault table (array, row, data column, device of the pair, sign) and used at every t;
  - `checksum_column_open`: the checksum output of group 0 of every evaluation array reads 0 (r -> r - y_ck; the probe residual P is read before the fault);
  - **forms**: `abrupt` (fully present from the first inference) and linear ramps over T = 256 and 4096 inferences (`ramp256`, `ramp4096`, E8.1's T = 4 x 2^s): at inference n the change is min(1, (n + 1) / T) times the full change.
- **Metrics** per t, readout, fault, form and rule: the excess per inference e(n) = mean over trials of alarm_fault(n) - alarm_healthy(n) (the healthy stream of the same group through the same rule, the same estimator start); the mean excess rate in the windows [0, 16), [16, 64), [64, 256), [256, 1024), [1024, 4096) and [4096, 6000); the cumulative excess alarms at 16, 64, 256, 1024, 4096 and 6000 inferences; the shares of trials with a first alarm within 16, 256 and 4096 inferences, faulty and fault-free. Intervals (`eval_only_thresholds_fixed`): percentiles over 2000 replicates of the evaluation arrays (weights `SeedSequence([20261233, 88])`), each trial weighted by the weight of its array.
- Descriptive; no primary claims.

## What is done
- Outputs `transient.csv`, `calibration.csv`, `records/trajectories.npz` (per key the excess trajectory, and per trial the array, the window excess counts, the cumulative excess counts and the first alarms; the healthy band counts per array and group; the bootstrap weights; not in the repository). BLAS runs on one thread. A run that is not a smoke run refuses to start while an input file is missing.

## Checks
- **R0**: the calibration (theta0, theta_p, the four EWMA thresholds, h for k = 0.35 and 1.0) equal to E8.3 run 20261220_1605 (`calibration.csv`, sigma_nu = 0.02, arrays 0 ... 499); the healthy band counts with the ratio readout per array, group and t equal to E3.1 run 20261220_0404 (`counts/b_s0.02_m16_c1_ratio.npz`, arrays 0 ... 499).
- **R1**: the band and the probe of an abrupt fault give the same alarms in every pass of the horizon.
- **R3**: independent check (`experiments/E8.4/independent/e84_check.py`), written without reading `E8_4_transient_scale.py`: from this protocol, E8.3's protocol and the E3.1 and E3.2 modules it rebuilds the calibration, the fault positions, the alarm sequences of every rule for a subset of trials, and the trajectories, window and cumulative excesses and intervals from the stored records.
- **R4**: the code, plan, protocol, check script, the modules it imports and the library modules have the same hashes at the end of the run as at the start.

## Known before the freeze
- A smoke run (20 calibration and 12 evaluation arrays, 300 inferences, 200 trials per device fault, t/t0 in {1, 10^2}) passed R1 and R4. At t0, abrupt, ratio readout, the column fault gave an excess rate over the first 16 inferences of 0.90 (band), 0.94 (probe), 0.92 (`cusum_probe`) and 0.51 to 0.88 (EWMA), and over 256 inferences the EWMA rules added 16 to 206 excess alarms against 233 to 244 for the band, the probe and the CUSUM rules; for `device_0.95` the band added 18, the probe 61 and `ewma_g6` 2.
- The independent check, written from this protocol, reproduced the smoke records exactly and found each of 25 errors planted in the records, the tables and the log; at full size its calibration equals E8.3 run 20261220_1605 and its healthy band counts equal E3.1 run 20261220_0404 on the arrays it rebuilt. It takes about 2 to 3 minutes with 100 trials per fault.
- Expected run time about 20 minutes on one core.

## Record
- Formal run `20261220_1833` (frozen at commit b15b330), 177 s. Outputs in `results/E8.4/20261220_1833/`, log `logs/E8.4/E8.4_20261220_1833.log`. The smoke run of the frozen code (`20261220_1833_smoke`) and its check passed.
- R0: the calibration equal to E8.3 (8 values) and the healthy band counts equal to E3.1 (arrays 0 ... 499, three time points): PASS. R1 PASS. R4 PASS.
- R3 (`e84_check.py`):
  - With its default of 100 rebuilt trials per fault (`independent_check_first.txt`), every per-trial window count, cumulative count and first alarm reproduces, and so do the calibration, the weights, every row of `transient.csv` and R0. Three items differ:
    - the check compares the excess trajectory of the 100 rebuilt trials with the trajectory of every trial (2000, or 500 for the column fault);
    - it reads the summary lines of the log with the last point of the smoke run's horizon (256, here 6000);
    - it reads the R0 verdict from the detail line before the verdict line.
  - With every trial rebuilt (`--n-trials 2000`, `independent_check_all_trials_first.txt`, 4 minutes) the trajectories agree too, and only the two log items differ.
  - Read with the last point taken from the line and the verdict line (`experiments/E8.4/independent/log_lines.py`, output in `log_lines.txt`): the 72 summary lines equal `transient.csv` to the printed digits, and R0 reads PASS.
  - The check was corrected in these three points afterwards (it rebuilds every trial, takes the last point from the line and reads the verdict line) and repeated: PASS (`independent_check.txt`).
- Ratio readout, abrupt fault. Values are the excess rate in the first 16 inferences / the excess rate in [1024, 4096) / the excess alarms over the 6000 inferences of the horizon:
  - `device_0.95`, t0: band 0.053 / 0.052 / 314; probe 0.230 / 0.229 / 1375; `cusum_probe` 0.171 / 0.180 / 1077; `ewma_g6` 0.090 / -0.002 / -12; `ewma_g10` 0.140 / -0.002 / 26; `ewma_p6` 0.071 / 0.035 / 214.
  - `device_0.95` at 10^2 t0 and later, and `device_0.3` at every t: an excess rate of at most 0.051 per inference for every rule; over the horizon at most 306 excess alarms (`cusum_probe`, `device_0.3`, t0), and at most 78 at 10^2 t0 and later.
  - `checksum_column_open`, t0 / 10^2 t0 / 10^4 t0, excess alarms over the horizon:
    - band 5480 / 3698 / 2190;
    - probe 5711 / 4702 / 3570;
    - `cusum_probe` 5512 / 3918 / 2629;
    - `ewma_p6` 2727 / 2155 / 1383;
    - `ewma_g10` 239 / 203 / 151;
    - `ewma_g6` 15 / 13 / 10.
  - The per-group EWMA rules absorb a persistent fault within about 2^s inferences (excess rate in [1024, 4096) at most 0.007), as in E8.1; the pooled estimators (`ewma_p6`, `ewma_p10`) keep part of it, since the faulty group is one of the K = 8 groups they average; the band, the probe and the CUSUM rules keep their excess over the whole horizon.
  - A ramp over 4096 inferences: the column fault gives the band 4754 excess alarms over the horizon and `ewma_g10` 517.
- Records (`records/trajectories.npz`) are not in the history; they are attached to the releases of this repository.
