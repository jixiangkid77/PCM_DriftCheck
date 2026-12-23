# E10 protocol: a detection bound for every rule on the checksum residuals of one read state

Plan: `experiments/E10/E10_config.py`; code: `experiments/E10/E10_detection_bound.py`; independent check: `experiments/E10/independent/e10_check.py`. Device models: `src/pcm_drift/devices.py` (measured, as E9) and the provisional model of E1 to E8 (`pcm_drift.model.cell_moments` for its moments; `pcm_drift.drift_model.mu_nu` and the parameters of `E3_validity_domain_scan.physics_params(E1Config())` for sampling). The weights of the arrays are those of E9.

## Why
- The paper shows that the time-dependent band controls false alarms where the per-inference threshold rules it compares do not. Whether a small fault can be detected at all is a separate question: it depends on how widely the fault-free row defects spread, not on the rule.
- This step bounds the detection probability of every rule that observes only the checksum residuals of one read state of the array after the fault appears, for the measured and the provisional device statistics. It gives the smallest detectable fault d_min(t), and shows how a pre-fault reference, two read states and design measures change it.

## Definitions
- **Group and row defect** (encoding b): a group has m data columns and k checksum columns (k = 1 except in the design measures) storing U = clip((c/m) sum_j w_j, -1, 1). Every stored value v is a differential pair with device targets g+ = g_min + s max(v, 0), g- = g_min + s max(-v, 0) (measured: s = 1 - g_min, as E9; provisional: s = s_d = g_max - g_min = 0.95), and L = G+ - G-. The row defect is D_i = L_ck,i - (c/m) sum_j L_ij, where L_ck is the mean over the k checksum columns. A digital checksum is computed exactly in digital logic as (c/m) sum_j h(w_ij, t), the time-dependent mean of the analog part. Coefficients of the devices in D: checksum +-1/k, data -+(c/m).
- **Device law at time t** (relative conductance, g_max = 1):
  - measured, one read: G = max(g_p (t/t0)^-nu (1 + q(g_p) F(t) eta), 0) with g_p = max(g + sigma_p(g) xi, 0) and nu = |mu_nu(g) + sigma_nu(g) zeta|, as the per_time read of E9 (the device model's `program`, `drift_nu`, `drifted` and `read`);
  - measured, read noise removed ("no read"): G = g_p (t/t0)^-nu; this is a reference value, not a bound (see the scope);
  - provisional: G = g0 (t/t0)^-nu for t > t0 and g0 at t0, with g0 = max(g (1 + sigma_p eps), g0_floor) and nu = clip(mu_nu(g0) + sigma_nu eta, nu_clip), sigma_nu in {0.005, 0.01, 0.02, 0.04}; no read noise.
- **Row statistics given the weights**: the devices are independent given their targets, so the rows are independent. mu_i and sigma_i^2 = Ve(U_i) / k + (c/m)^2 sum_j Ve(w_ij) (no Ve(U) term for a digital checksum) come from the pair mean h(v, t) and variance Ve(v, t): device moments on 1601 Gaussian points on [-8, 8] for the measured models and from `model.cell_moments` for the provisional model, computed once on the 2001 targets of v in [0, 1] and combined into h and Ve on 4001 values of v in [-1, 1], interpolated linearly.
- **Fault**: one device of the group.
  - Soft fault: an offset delta (in units of g_max; full scale delta = 1) added to the device's read conductance. It shifts D_i by +-(c/m) delta (data device) or +-delta / k (checksum device); the observer does not know the sign.
  - Stuck-at fault: the device reads a constant s in {g_min, g_max} (g_min of the case, g_max = 1; no drift, no read noise), which replaces its term in D_i.
- **Observer and scope**:
  - The observer knows the stored weights and the device statistics, and observes the residuals r_n = sum_i x_ni D_i of the group for any number of inferences of one read state after the fault, with known inputs (x uniform on [0, 1)). With R or more inferences it recovers every D_i.
  - It decides once per group and decision at level alpha, conditional on the weights (alpha = 1 %, and the grid 10^-4, 10^-3, 10^-2, 0.05, 0.1).
  - Covered: any rule that is a function of these residuals and inputs, for these device statistics. This includes per-inference thresholds, bands, statistics over many inferences of one read state, and the ratio readout, which multiplies all rows of an array by the same s, independent of the group. It also includes rules over the whole array whose array-level false-alarm rate is at most alpha, since the other groups are independent of the faulty one and the bound is concave in alpha.
  - Not covered:
    - rules that use the array's data from before the fault (reported separately below, Gaussian model);
    - rules that use several read states after the fault (two read states reported below, Gaussian model), including rules that use the spread of repeated reads: the read-noise variance of a row depends on its device states, so the "no read" law is a reference value for rules on read-averaged residuals, not a bound;
    - rules that use the data-column outputs one by one: with every column output and the weights, an observer sees each pair L_ij, whose spread is the pair spread (reported), not the row spread;
    - faults in the reference device of the ratio readout, several faulty devices, faults that change drift, correlated device variation, and codes other than the column-group checksum.
- **Row law from sampled devices**: for each case, read setting and time point:
  - Device samples: two sets of 3 x 10^6 standard normals (programming, drift, read) from `SeedSequence([20261224, 64, case index, read index, t index])`, read index 0 for one read and 1 for no read, the first set drawn first. The pair storing |v| is L = G_a - G_b, G_a the device at the target of |v| from the first set and G_b the device at the target of 0 from the second set; the same normals serve every table value. Each device is centered by its mean from the moments.
  - Pair table: 161 values of |v| (0, 0.00625, ..., 1). Each centered pair is binned once on the grid at every scale it is used at (1 for a single checksum column, 1/k for k averaged checksum columns, c/m for the data columns), and its FFT is stored. For the stuck-at bound the centered devices G_a are binned the same way at the scales 1 and c/m. Rounding to the grid adds about dx^2 / 12 of variance per binned pair, about 0.1 % of the row variance in the reference design.
  - For a stored value between table values, the pair density is the mixture of the two neighbouring table densities with linear weights (linear interpolation in the Fourier domain); for v < 0 it is reflected.
  - Row densities: the product of FFTs of the checksum part (the pair at U_i; for k > 1, the k-th power of the pair at scale 1/k; nothing for a digital checksum) and the data part (for every data column the reflected pair at w_ij, scale c/m).
  - Grid: spacing dx = (median row spread) / 40, centered on 0. Its length is a power of 2, at least 256, covering twice 12 times the larger of the largest pair spread and the largest row spread, plus the largest shift used. The largest shift is the larger of the largest grid shift and full scale, capped at 15 times the largest row spread; for the stuck-at bound it is at least 1.2.
  - Rows: every row of group 0 of the first 10 arrays (1280 rows).
  - Design jobs use the table seeds of hermes1 (case index 0), so they share its device samples.
- **Bound for a soft fault**:
  - For each row, the most powerful level-alpha test of its density f against the equal mixture of f(x - a) and f(x + a) (Neyman-Pearson; the boundary bin randomized so that the size is exactly alpha), on the window |x| <= 12 sigma_i + a. A shift above 15 sigma_i counts as detected with probability 1.
  - The average over rows bounds the average detection probability of every covered rule (over positions and both signs). For data devices, every data device of a row has the same shift, so the average over rows is the average over positions; checksum devices likewise. At the worst position the bound is the smallest row value; reported at full scale as the mean over the 10 arrays of the minimum over the rows of group 0.
  - Computed on 24 shifts a = d sigma_med, with d log-spaced from 0.05 to 25 (sigma_med the median row spread of these rows), and at the full scale delta = 1. For k = 1 the checksum-device curve is the data-device curve with delta scaled by c/m.
  - Also reported: the largest and the mean relative difference between the standard deviation of the computed row law and sigma_i.
- **Gaussian approximation, for comparison**: the same known-row bound with a Gaussian row law, P(|N(a / sigma_i, 1)| > z_{1-alpha/2}). Computed on the same rows, and on every row and group of the first 50 arrays.
- **Finite observation** (Gaussian approximation):
  - With only N* inferences seen (N* in {1, 5, 20, 64, 128}), the most powerful test for a known row has power P(|N(a sqrt(g_i), 1)| > z_{1-alpha/2}), where g_i = x_i^T (X Sigma X^T)^-1 x_i, Sigma = diag(sigma_i^2), and x_i is the column of the N* x R input matrix X for row i.
  - Inputs: one generator per case and design, `SeedSequence([20261224, 62, case index, m, c, k, digital])`; for each of the first 20 arrays in order, one draw of 50 x 128 x 128 values uniform on [0, 1); X is the first N* rows of each 128 x 128 matrix. The power is averaged over the 50 matrices and the 128 rows of group 0 of each array.
  - N* = 1 is the class of per-inference threshold rules. N* = 128 equals the full-information Gaussian value on the same rows, which is also reported.
- **d_min(t)**: the soft-fault size delta at which the bound (or its Gaussian counterpart) reaches 90 %.
  - Bound: linear interpolation of Phi^-1(p) against log delta on the 24 shifts; `floor` when 90 % is already reached at the smallest shift, `inf` when it is not reached at the largest. The same interpolation is applied to the Gaussian values on the same rows as a control of the interpolation.
  - Gaussian values: bisection in log delta on [10^-5, 10^4].
  - The d_min of the bound is also given for every alpha of the grid. Also reported: the median fault-free column error sqrt(sum_i Ve(w_ij)) and the median pair spread sqrt(Ve(w_ij)) of the data columns, in the units of delta.
- **Stuck-at faults** (the faulty device and its value known; reference design, one read state):
  - Devices: for every row of group 0 of the first 5 arrays, four devices — checksum-positive, checksum-negative, and the positive and negative device of one data column drawn per row (one call `integers(0, m, 128)` per array of a generator from `SeedSequence([20261224, 65, case index, round(log10(t/t0))])`) — each stuck at g_min and at g_max.
  - Test: f is the full row law. In coordinates centered on the fault-free row mean, the faulted row is the rest of the row shifted by coef (s - E[G]): the partner device of the pair (device table at the scale |coef|) and every other pair, all from the same tables. The most powerful test of f against that density at alpha = 1 %, on the window |x| <= 12 sigma_i + 1.2.
  - Also reported: the mean absolute shift, and the one-sided Gaussian power of the shift alone, Phi(|shift| / sigma_i - z_{1-alpha}). Values below 2 alpha are flagged: there the test region can follow fine structure of the computed densities, which raises the computed value, a safe direction for a bound.
- **Pre-fault reference and two read states** (Gaussian approximation; reference design; every row and group of the first 50 arrays; t > t0):
  - Reference: with the row defects known at an earlier time t1 (t1 = t0, or t1 = t / 10; t1 = t / 10 is skipped where it equals t0), Var(D_i(t) | D_i(t1)) = sigma_i^2(t) - Cov_i(t, t1)^2 / sigma_i^2(t1). This is the best linear reference rule in the Gaussian model, not a bound.
  - Covariance: Cov_i is summed over the devices in the same way as sigma_i^2. The device covariance is E[g_p^2 (1 + rho q(g_p)^2 F(t) F(t1))] E[(t/t0)^-nu (t1/t0)^-nu] - m1(t) m1(t1) for the measured models. Here rho = 0 means the read draws at t1 and t are independent, rho = F(t1) / F(t) means they are correlated as a random walk of the accumulated read noise, and rho = 1 means they are identical. For the provisional model (no read noise; rho = 0 only) it is E[g0^2 e^{-nu (L + L1)}] - m1(L) m1(L1), with L = ln(t/t0).
  - Two read states: with two read states after the fault (t1 and t, the same shift at both), the known-row power uses d^2 = a^2 1^T S^-1 1, with S the 2 x 2 covariance of the row at t1 and t.
- **Cases**:
  - hermes1 (main), hermes2, pcmlike, hermes1 with g_min = 0, and the provisional model at the four sigma_nu; m = 16, c = 1, k = 1.
  - Time grids: t/t0 = 10^0, 10^1, ... up to the first power of ten at or beyond 2 x 10^8 s (measured, as E9), and t/t0 = 10^0 ... 10^8 (provisional).
  - Every case gets the soft-fault bound (one read state; for the measured models also the no-read reference value), the Gaussian values, the finite observation, the stuck-at bound, the reference and the two read states.
- **Design measures** (hermes1, every t, one read state; the soft-fault bound, Gaussian values and finite observation):
  - c = 2, 3 at m = 16;
  - m in {1, 2, 4, 8, 32} at c = 1 (m = 1: every column duplicated);
  - k = 2, 4, 8 averaged checksum columns (two devices per checksum value behave like k = 2 if their errors are independent);
  - an exact digital checksum at m = 16, and at m = 1 (the limit: every column computed again digitally).
  - Overhead columns: extra analog cells per data column (k / m; 0 for a digital checksum); digital multiply-accumulates per array and inference (R C / m for a digital checksum) and their share of the matrix-vector product (1 / m); digital checksum words per array (R C / m); ADC conversions per group (k; 0 for a digital checksum). A digital checksum also needs the time-dependent means h(w_ij, t).
- **Arrays**: the logical weights of the first 50 evaluation arrays of E9, drawn from the first of the four generators spawned from `SeedSequence([20261220, 41, 16, 1, a])`. They are the same for every case and design, so the comparisons are paired.
- **Simulation check (G1)**:
  - Jobs (case, design, read setting): hermes1, hermes2, pcmlike, hermes1 with g_min = 0, and the provisional model at sigma_nu = 0.02 and 0.04, reference design, one read; hermes1 with the designs m = 1, m = 4, c = 3, k = 4, m = 16 digital and m = 1 digital, one read; hermes1, reference design, no read. Every t.
  - Sampling: every device of every row of group 0 of the first 10 arrays is sampled 500 times (seeds `SeedSequence([20261224, 63, case index, design index, read index, t index, array])`). The law of the check uses the table seed `[20261224, 64, case index, 100 + 100 read index + design index, t index]`.
  - Compared with the row law: the pooled shares below its 0.5 % and 0.05 % quantiles and above its 99.5 % and 99.95 % quantiles (the cdf taken at the right edge of each bin); the 0.5 % tail shares per stratum of |U_i| (edges 0.05, 0.1, 0.2); the false-alarm rate of the most powerful test against a full-scale data fault at alpha = 1 % and 0.1 %; for the reference design, the detection rate of the stuck-at test for the checksum-positive device stuck at g_min and the positive device of data column 0 stuck at g_max, on rows in which that device is replaced by the constant. The detection rate of the full-scale data fault (random sign) is reported against the computed power.
  - Criterion: every pooled share and false-alarm rate within max(4 binomial standard errors, 5 % of the nominal value) of nominal; every stratum share within max(4.5 standard errors, 5 %); every stuck-at detection rate within max(4 standard errors, 5 % of min(p, 1 - p)) of the computed power p. With a correct law about 0.05 rows are expected outside tolerance over the whole check.
- **Table spacing (G2)**: for 8 points (hermes1 at t0 and 10^6 t0, hermes1 with g_min = 0 at t0 and 10^6 t0, pcmlike at 10^7 t0, the provisional model at sigma_nu = 0.02 and 0.04 at 10^8 t0, reference design; hermes1 with m = 4 at 10^6 t0), the averaged bound at full scale (data device, one read, every alpha) is computed with the pair table and with half its spacing (321 values of |v|), from the same device samples (`SeedSequence([20261224, 64, case index, 300 + point index])`). Relative change: p(half spacing) / p(table) - 1. Criterion: at most 1 % in absolute value at every alpha.
- **What the numbers are for**: the bound on detection in the paper (a new proposition and its scope), d_min(t), and what a reference, two read states and the design measures change and at what cost. A data-device d_min above 1 (full scale) means that no covered rule reaches 90 % for any soft fault of that device. The comparison with the Gaussian approximation shows how much the shape of the row law matters.

## What is done
- 8 cases, 12 design measures, 13 check jobs and the table-spacing check.
- Outputs:
  - `known.csv`: bound and Gaussian values on the 24 shifts per case, design, read setting, t and fault;
  - `alpha.csv`: bound at full scale and d_min for every alpha;
  - `obs.csv`: finite observation;
  - `dmin.csv`: d_min of the bound and the Gaussian values with flags, the interpolation control, the worst-position bound, the law spread against sigma_i, the column error and the pair spread;
  - `stuck.csv`, `reference.csv`;
  - `design.csv`: design measures with overhead;
  - `sigma_rows.csv`: p10, p50 and p90 of sigma_i, the column error and the pair spread;
  - `check.csv`, `conv.csv`;
  - `partial/<job>.json`.
- Each job is written when it is finished. `--resume` continues on the same machine and refuses when the plan or an input file differs, naming what differs. A run that is not a smoke run refuses to start while an input file is missing. BLAS runs on one thread.

## Checks
- **G1**: the simulation check above; the run log states whether every check row is within tolerance.
- **G2**: the table-spacing check above; the run log states whether every change is within 1 %.
- **R3**: independent check (`experiments/E10/independent/e10_check.py`), written without reading `E10_detection_bound.py`. From this protocol, the device models and the weights it:
  - recomputes exactly sigma_i and the Gaussian values (known row, finite observation, reference, two read states) of every case and design (relative difference at most 10^-6; d_min from bisection at most 10^-4);
  - for at least three cases and three time points, rebuilds the row law with its own device sampling (other seeds) and compares the bound at full scale and the stuck-at bound (within 0.01 absolute or 5 % relative) and the d_min of the bound (within 5 % relative);
  - checks the overhead columns and recomputes each check row's and spacing row's criterion from its columns.
- **R4**: the code, plan, protocol, check script, the configurations of E1, E3 and E9, the scan module and the library have the same hashes at the end of the run as at the start.

## Known before the freeze
- A first version of this step used a Gaussian row law, and a mixture test over the rows for an unknown faulty row. Two separate checks at full size showed that the Gaussian row law fails in the tails at late times:
  - The checksum pair is skewed: its low-conductance device has a wide spread of drift exponents.
  - The excess kurtosis of the standardized row defect of hermes1 rose from 0.03 at t0 to 0.80 at 10^6 t0.
  - The Gaussian tests, applied to sampled devices, had false-alarm rates of 1.5 % (known row) and 13.6 % (unknown row) instead of 1 % at 10^6 t0.
  - The mixture over rows, which needs the joint law, is not used.
- A second version built the row law from a table of 21 values of |v| with a Gaussian data part for m >= 8. Two separate checks at full size showed:
  - The mixture of neighbouring table densities widens the law (pair spread up to 41 % above the true value for g_min = 0 at small |v|); the provisional data part is not Gaussian (the clipped drift exponent near g_max makes the devices light-tailed).
  - Both errors lower the computed bound: at full scale and alpha = 1 % by up to 10 % (provisional, sigma_nu = 0.04, 10^8 t0), at alpha = 10^-4 by up to 41 %.
  - G1 failed at full size for g_min = 0 and for the provisional model; the smoke check had too few values to see it. The G1 quantiles were taken at bin centers, which biased every tail share by about 4 %.
  - Hence the paired-sample table with 161 values, the data part from the same tables at every m, the stricter G1 and the spacing check G2.
- A spacing study with the present code (the same device samples, tables of 81, 161 and 321 values of |v|): between 161 and 321 values the averaged bound changed by at most 0.84 % at alpha = 10^-4 (hermes1 with g_min = 0, t0) and at most 0.13 % at alpha = 1 %; between 81 and 321 values by up to 3.7 % at alpha = 10^-4.
- A trial at full size with the present method (other seeds), hermes1, data device, full scale, alpha = 10^-4 / 10^-3 / 10^-2: 0.0039 / 0.0181 / 0.0797 at t0 and 0.0140 / 0.0809 / 0.2740 at 10^6 t0. The Gaussian values are 0.0799 at t0 and 0.3224 at 10^6 t0, with d_min 3.63 and 2.01.
- G1 at full size with the present code at the points where the second version failed and at the main points (hermes1 with g_min = 0 at t0 and 10^6 t0; the provisional model at sigma_nu = 0.02 and 0.04 at 10^8 t0; hermes1 m = 16 digital and m = 1 at 10^6 t0; hermes1 at t0 and 10^6 t0; time index 0 in the seeds): every row within tolerance. False-alarm rates 0.963 % to 1.013 % (alpha 1 %) and 0.0981 % to 0.1048 % (alpha 0.1 %); 0.05 % tail shares 0.046 % to 0.054 %; stuck-at detection rates within 0.0018 of the computed power (for example 0.1309 against 0.1309, checksum device stuck at g_min, hermes1 at t0); full-scale detection rates within 0.0007 of the computed power.
- A smoke run (small device tables, few rows) passed G1 and G2.
- Expected run time about 2.5 to 3 hours on one core (the check jobs about 40 s per time point), in two segments with `--resume`.

## Record
- Formal run `20261220_0851` (frozen at commit e451917): 8 cases, 12 design measures, 13 check jobs and the spacing check; two segments with `--resume` (08:51 to 10:48 and 10:49 to 11:43). Outputs in `results/E10/20261220_0851/`, log `logs/E10/E10_20261220_0851.log`, output of the independent check in `independent_check.txt`.
- G1: 96 of 96 check rows within tolerance (13 jobs, every t). G2: every change within 1 %; the largest is +0.85 % (hermes1 with g_min = 0 at t0, alpha = 10^-4), +0.13 % at alpha = 1 %. R4 PASS. R3 (`e10_check.py`, about 17 min): PASS; its own row law (other device seeds) agrees with the run within 0.08 of its tolerance.
- Bound at full scale, data device, one read state, alpha = 1 % (t0 and the last t): hermes1 0.080 and 0.272 (Gaussian 0.080 and 0.322; worst position 0.032 and 0.101), hermes2 0.160 and 0.523, pcmlike 0.217 and 0.308 (10^7 t0), hermes1 with g_min = 0 0.192 and 0.547; provisional sigma_nu = 0.02 1.000 and 0.378, sigma_nu = 0.04 1.000 and 0.139 (10^8 t0). Checksum device: 1.000 for every case and t.
- d_min (data device, alpha = 1 %, every inference of one read state): hermes1 3.63 at t0 to 2.09 at 10^6 t0, hermes2 2.65 to 1.53, pcmlike 2.23 to 1.86, g_min = 0 2.89 to 1.73: above full scale for every measured case and t, so no covered rule detects a single data device with 90 % for any soft fault within the conductance range. Provisional: 0.27 at t0 for both sigma_nu, 2.07 (0.02) and 3.37 (0.04) at 10^8 t0. Checksum device: hermes1 0.23 to 0.13. With 20 inferences (Gaussian, finite observation) the data-device d_min of hermes1 is 9.1 to 5.0, with one inference 151 to 84.
- Read noise removed (hermes1, a reference value): bound at full scale 0.091 and 0.319, d_min 3.40 and 1.93.
- Stuck-at (hermes1): a checksum device stuck at g_max is detected with probability 0.9999 at t0 and 10^6 t0; stuck at g_min 0.12 to 0.13 at t0 and 0.09 at 10^6 t0; a data device stuck at g_max 0.08 to 0.29, at g_min 0.02.
- Design measures (hermes1, data-device d_min at t0 and 10^6 t0): m = 1 0.52 and 0.42 (one extra cell per data column), m = 2 0.81 and 0.58, m = 4 1.30 and 0.83, m = 8 2.14 and 1.27, m = 32 6.32 and 3.61; c = 2 2.57 and 1.62, c = 3 2.17 and 1.52; k = 2, 4, 8 averaged checksum columns 2.73/1.61, 2.15/1.33, 1.80/1.18; a digital checksum at m = 16 1.37 and 1.01 (1/16 of the MAC count of the matrix-vector product), at m = 1 0.37 and 0.29.
- Pre-fault reference and two read states (hermes1, Gaussian, 10^6 t0): a reference at t0 gives d_min 1.58 (independent reads), 1.42 (random-walk reads), 1.36 (identical reads); a reference at t/10 gives 1.03, 0.27 and 0.19; two read states after the fault give 1.70 to 2.0.
