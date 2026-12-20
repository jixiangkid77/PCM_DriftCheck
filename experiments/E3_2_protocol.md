# E3.2 protocol: reference cells, the scale-mixture threshold, the check before the ratio scaling and the all-ones probe on the provisional grid

Plan: `experiments/E3_2_config.py`; code: `experiments/E3_2_ratio_robustness.py`; independent check: `experiments/E3_2_independent/e32_check.py`. Physics (`E1Config`), the configuration grid (`E3Config`), the arrays and inputs (`E3_1_backtest_scale.build_array` with the E3.1 seed branches) and the interval machinery (E3.1 and E9, and the BCa p value of E11, `bca_p`) are unchanged.

## Why
- With the provisional device statistics, E3.1 finds the band within budget with the ratio readout in 10 of the 36 ratio configurations of encoding b, in none at sigma_nu = 0.04 (2.61 % at m = 16, c = 1, 10^8 t0, upper bound 3.51 %), while the direct readout at sigma_nu = 0.02, m = 16, c = 1 is within budget.
- The ratio scale s = (t/t0)^(nu_ref) of one reference cell multiplies every residual of the array; at sigma_nu = 0.04 and 10^8 t0 its standard deviation is about 0.8 of its mean, so the residual becomes a heavy-tailed scale mixture. This step asks whether more reference cells, a threshold from that mixture, the check before the scaling, or an all-ones probe keep the rate within budget, and under which conditions.

## Definitions
- **Configurations**: encoding b, every (sigma_nu, m, c) of the E3 grid: sigma_nu in {0.005, 0.01, 0.02, 0.04}, m in {8, 16, 32}, c in {1, 2, 3} (36); time grid t/t0 = 10^0 ... 10^8; N = 2000 inferences per time point. The provisional model has no read noise.
- **Ensembles**: the first 500 calibration arrays and the first 500 evaluation arrays of E3.1 (devices and inputs from the E3.1 branches 15/16 and 25/26), so `band_ratio` reproduces E3.1.
- **Reference cells**: the E3 reference cell of the array (g0_1, nu_1) and 31 extra cells from `encodings._make_ref` with a generator from `SeedSequence([20260821, b, a, 1, sigma index, m index, c index])`, b = 35 for calibration and 45 for evaluation arrays (31 calls in order). s_K(t) = sum_{k <= K} g0_k / sum_{k <= K} g0_k (t/t0)^(-nu_k); for K = 1 this is E3's s = (t/t0)^(nu_1), in which the programming spread of the cell cancels. s_K(t0) = 1. K in {1, 2, 4, 8, 16, 32}.
- **Statistics**: r = the E3 residuals of X M(t) (encodings.effective_matrix, checksum.residuals), rounded to float32 as E3 stores them; P = the residual of an all-ones probe input (one row of ones), rounded the same way; x-bar = the mean of the inputs of an inference. base: r; probe: r - x-bar P.
- **Rules** (alarm when |u| > theta b(t)):

| Rule | u | b |
|---|---|---|
| `band_direct` | base | rho_d(t) = sigma_d(t) / sigma_d(t0), sigma_d from `model.r_moments` (direct) |
| `band_ratio` | s_1 base | rho_r(t) from `model.r_moments` (ratio; E3.1's law) |
| `band_ratio_K` (K = 2 ... 32) | s_K base | sigma_K(t) / sigma_K(t0), sigma_K^2 = E[s_K^2] (sigma_d^2 + mu_d^2) - (E[s_K] mu_d)^2 |
| `mixq_ratio` | s_1 base | c(t) of the plain class |
| `probe_direct` | probe | sigma_p(t) / sigma_p(t0), sigma_p^2 = (R - 1) / 12 Var[Delta](t) |
| `probe_ratio` | s_1 probe | the same times sqrt(E[s_1^2]) (`model.ref_scale_moments`) |
| `mixq_probe_ratio` | s_1 probe | c(t) of the probe class |

  Here mu_d, sigma_d are the mean and spread of the pooled direct residual from `model.r_moments`, and Var[Delta] = (sigma_d^2 - (R/12)(2 mu_d / R)^2) 3 / R.
- **Monte Carlo of the reference cells**: 200,000 sets of 32 cells per sigma_nu from `SeedSequence([20261227, 39, sigma index])`: programming spread normals (n x 32), then drift normals (n x 32); g0 = max(ref_g0 (1 + sigma_p eps), g0_floor), nu = clip(mu_nu(g0) + sigma_nu eta, nu_clip). E[s_K], E[s_K^2] and the standard error of the latter per t; the samples of s_1 serve the mixture threshold.
- **Mixture factor c(t)** of a class (plain: the direct statistic; probe: the probe statistic): c(t0) = 1; for t > t0, c solves mean_s G0(c / (s rho_dir(t))) = G0(1) over the Monte Carlo samples of s_1, G0 the empirical survival function of the class's |u| / theta at t0 pooled over the calibration ensemble, rho_dir the class's direct time factor; bisection in log c on [0.05, 1000], 60 steps, the upper end taken (a factor at the bound is flagged).
- **Calibration**: theta per class (plain: `band_*`, `mixq_ratio`; probe: `probe_*`, `mixq_probe_ratio`) = the (1 - FPR0) quantile (numpy, linear) of |u| pooled over N inferences, K groups and 500 calibration arrays at t0 (s_K = 1, b = 1 at t0). FPR0 = 1 %.
- **Rates and intervals**: as E11: the false-alarm rate and the array alarm rate per rule, configuration and t, with the two-stage BCa intervals (2000 replicates, weights from `SeedSequence([20261227, 37, configuration index])` shared by every rule of a configuration, both jackknives), the percentile intervals, and the spread of E3.1. Budget criterion: the largest upper bound over t at most 1.5 % (also reported with the larger of the BCa and percentile bounds, and how many of the rules within budget have a lower bound over t below 0.5 %). The records hold the sums of u / b and (u / b)^2. The replicates keep c(t) fixed.
- **Paired differences**: every rule against `band_ratio` and `band_direct`, false-alarm rate and array alarm rate, BCa, with the two-sided p value from inverting the BCa interval at 0 (E11's `bca_p`), at least 1/B.
- **Primary claims** (fixed before the run): at sigma_nu = 0.04, m = 16, c = 1, the last time point, the false-alarm rate of `band_ratio_K8`, `mixq_ratio`, `band_direct` and `probe_direct` against `band_ratio`, Holm-adjusted, whether each meets the budget criterion, and whether it also keeps the smallest lower bound over t at or above 0.5 %. Everything else is descriptive.
- **Law checks** (`laws.csv`): for the band and probe rules the law sigma against the simulated spread over the evaluation ensemble (array jackknife standard error; flag above 5 %); E[s_K^2] with standard errors, the quadrature value of `model.ref_scale_moments`, the mixture factors.
- **Not covered**: encodings a and c, read noise (E11 under the measured statistics), detection (E11, E9.1). The probe has the cost and the scope stated in E11.

## What is done
- 36 configurations x 11 rules x 9 time points; outputs `fpr.csv`, `contrasts.csv`, `laws.csv`, `calibration.csv`, `primary.csv`, `records/<configuration>.npz` (not in the repository), `partial/<configuration>.json`. Each configuration is written when it is finished; `--resume` continues on the same machine and refuses when the plan or an input file differs. A run that is not a smoke run refuses to start while an input file is missing. BLAS runs on one thread.

## Checks
- **R0**: `band_ratio` equals E3.1 run 20261220_0404 on the first 500 evaluation arrays of every configuration: counts per array, group and t, array alarms, theta0 and the band (from E3.1's counts files, which are not in the repository; the log says when they are missing, and R0 then counts as not run).
- **R2**: the stored cells reproduce the exact counts at every rule's threshold, and every threshold factor used lies inside the stored cells.
- **R3**: independent check (`experiments/E3_2_independent/e32_check.py`), written without reading `E3_2_ratio_robustness.py`: from this protocol and the E3.1 modules it rebuilds the laws (rho per rule, E[s_K^2], c(t)), the thresholds, the statistics of every rule for a subset of arrays and configurations (counts, cells, sums, scales), and the rates, intervals, contrasts and primary claims from the stored records.
- **R4**: the code, plan, protocol, check script, the E3.1, E3, E1, E9 and E11 modules and configurations it uses and the library modules have the same hashes at the end of the run as at the start.
- **Coverage at t0**: the log counts the t0 intervals of the two classes that miss FPR0.

## Known before the freeze
- A full-size trial of sigma_nu = 0.04, m = 16, c = 1 with the run's seeds: `band_ratio` equal to E3.1 (counts, alarms, theta0, band); largest upper bounds over t: `band_ratio` 3.49 %, `band_ratio_K8` 2.03 %, `band_ratio_K16` 1.71 %, `band_ratio_K32` 1.52 %, `mixq_ratio` 1.58 %, `band_direct` 1.34 %, `probe_direct` 1.03 %, `probe_ratio` 3.68 %, `mixq_probe_ratio` 1.71 %; at 10^8 t0 the rates were 2.61 %, 1.64 %, 1.39 %, 1.23 %, 0.95 %, 1.08 %, 1.00 %, 2.78 % and 1.08 %. In this trial the bisection range of c(t) first ended at 20, below the factor needed (about 70 at 10^8 t0), which gave `mixq_ratio` 16 %; hence the range [0.05, 1000] and the flag.
- The same rules under the measured statistics are E11.
- Expected run time about 70 minutes on one core.
