# E9.2 protocol: the decision rules of E8.3 under the measured statistics, with both read-noise treatments and both readouts, on the arrays of E11

Plan: `experiments/E9.2/E9_2_config.py`; code: `experiments/E9.2/E9_2_measured_rules.py`; independent check: `experiments/E9.2/independent/e92_check.py`. The device model, arrays, inputs, read states, read-noise treatments, faults of group 0, laws and the statistics of the band and the probe are those of E11 (`E11_false_alarm_control.array_stats` and `build_laws`, `E11Config`, E9's `E9Config`, unchanged); the rule definitions, the CUSUM, EWMA and count-rule helpers and the interval machinery are those of E8.3 (`E8_3_rule_comparison`, unchanged) and E3.1.

## Why
- E8.3 compares constant tolerances from an age table, the band, the probe, EWMA and CUSUM rules on the provisional model, which has no read noise and a single drift law per device. Under the measured statistics (E9, E11) the residual has read noise, either one read state per time point or a new read for every inference and for the probe, and the band and the probe follow E11's laws.
- This step runs the same rules there, with the check before and after the ratio scaling, and measures false alarms and detection at the same time points.

## Definitions
- **Model and arrays**: E11's main model (`hermes1`, g_min = 0.05, the laws of `hermes1`), m = 16, c = 1, R = C = 128, K = 8 groups, N = 2000 inferences per time point, t/t0 = 10^0 ... 10^6 (E9's grid for this model). Calibration arrays: E11's 500 (branch 31, extra draws branch 71). Evaluation ensembles: `hermes1`, E11's evaluation arrays 0 ... 499 of branch 41 (extra draws 81), the arrays of E9; `hermes1_new`, arrays 0 ... 999 of branch 44 (extra draws 84), which no run has used, for the primary claims; smoke and trial runs use branch 43 in its place.
- **Configurations**: each ensemble with each of E11's read-noise treatments, `per_time` (one read state shared by the inferences and the probe of a time point) and `per_inference` (a new read for every inference and one for the probe); four configurations. Statistics from `array_stats` run over the grid up to the time point, so the draws equal those of E11: r = the residual of `band_direct`, z = s r with the ratio readout (s = the ratio scale of one reference cell, s(t0) = 1) and z = r with the direct readout, the probe statistic u = r - x-bar P(t) of `probe_direct` (P the probe residual of the time point, read once per group), sc u with the ratio readout.
- **Laws**: from E11's `build_laws` for `hermes1`: rho(t) of `band_ratio` and `band_direct`, rho_p(t) of `probe_ratio` and `probe_direct`, per read-noise treatment; sigma_p0 = the law value of `probe_direct` at t0 (0.186 per time point, 0.241 per inference).
- **Rules** (alarm per inference and group; sc = s with the ratio readout, 1 direct):

| Rule | Alarm | Calibration on the calibration ensemble, per read-noise treatment |
|---|---|---|
| `const_t0` | \|z\| > theta0 | theta0 = (1 - FPR0) quantile of \|z\| at t0 |
| `const_eol`, `const_age`, `const_age_prev`, `const_age_next` | \|z\| > theta(t'), t' = the last grid point, t, the previous grid point (t0 at t0), the next grid point (the last at the last) | the age table theta(t) = (1 - FPR0) quantile of \|z\| at t, per readout |
| `band` | \|z\| > theta0 rho(t) | E11's band rules `band_ratio`, `band_direct` |
| `probe` | \|sc u\| > theta_p rho_p(t) | theta_p the t0 quantile of \|u\|; E11's `probe_ratio`, `probe_direct` |
| `ewma_g6`, `ewma_g10`, `ewma_p6`, `ewma_p10` | E8's O_g and O_p (E8.3) on z | t0 quantile of the statistic |
| `cusum_t0` | CUSUM of x_n = (z_n - x-bar_n P0) / sigma_p0, P0 = P(t0) stored at deployment | h such that the pooled alarm rate at t0 is at most FPR0 |
| `cusum_band` | the same with x_n divided by rho(t) | the same h |
| `cusum_probe` | CUSUM of x_n = sc u_n / (sigma_p0 rho_p(t)), the probe of the same time point | the same h (the three rules with k = 0.35 coincide at t0) |
| `cusum_probe_k1`, `cusum_probe_k01` | the same with k = 1.0 and k = 0.1 | their own h |

  - The CUSUM, EWMA and quantile definitions are E8.3's: S+ = max(0, (S+ + x) - k), S- = max(0, (S- - x) - k), S+ = S- = 0 at the first inference of each time point, alarm when either exceeds h, both reset to 0; h by bisection in log h on [0.3, 200], 50 steps; the EWMA starts at the stream mean and runs three circular passes; numpy's linear quantiles of the pooled values (N inferences, K groups, 500 arrays); FPR0 = 1 %.
  - k = 0.35 and 1.0 are E8.3's values. Under the measured statistics a checksum offset of about 0.26 has an onset shift of 2k at t0 (x-bar about 0.5, so the mean shift of x is about 0.5 d / sigma_p0); k = 0.1 is about half the onset shift of a data offset d = 1 at t0 (lambda 0.5 d / sigma_p0 = 0.17 per time point).
  - x-bar_n P0 is stored per inference and group as r(t0) - u(t0); at t0 the stale statistic is the probe statistic itself (P(t0) = P0).
- **Rates, intervals and contrasts**: as E8.3 (false-alarm rate and array alarm rate, BCa and percentile intervals from 2000 replicates, two-stage for every rule: calibration arrays resampled and every threshold recomputed from its cells, evaluation arrays resampled, both jackknives; CUSUM from the calibration counts on a grid of 41 log-spaced factors on [0.8, 1.25] times h, wider than E8.3's because the replicate h spreads more with read noise on the probe). Weights `SeedSequence([20261230, 92, ensemble index])`, shared by the two read-noise treatments of an ensemble. Paired differences of every rule minus `band` of the same readout, with E11's `bca_p`. Budget criterion: the largest upper bound over t at most 1.5 %.
- **Group-level count rule**: E8.3's randomized rule on non-overlapping windows of n = 10 and 100 inferences, k*(n) and gamma per rule, readout and t from the fault-free windows of the evaluation ensemble, window rate 1 %.
- **Faults** (evaluation arrays; persistent through the stream of a time point; after the reads at deployment, so P0 is that of the healthy array; t/t0 in {1, 10, 10^2, 10^4, 10^6}):
  - E11's four faults of group 0 of every evaluation array (`checksum_column_open`, `data_column_open`, `checksum_device_stuck`, `data_device_stuck`, with E11's read-noise changes): the faulty residual and the probe statistic with the probe read with the fault present are E11's (the `band_direct` and `probe_direct` entries of `array_stats`); the onset probe statistic is u + (r_fault - r).
  - `data_offset_<d>`, d in {1, 3}, and `checksum_offset_<d>`, d in {0.1, 0.3, 1}: E10's soft fault, an offset +-d on the read conductance of one device; the residual changes by -lambda x_i e (data device of row i) or +x_i e (checksum device), the probe residual by -lambda e or +e; 1000 positions per fault and ensemble, drawn once from `SeedSequence([20261230, 93, ensemble index])` in the order of the fault table (array, row, column, sign), the same for both read-noise treatments and at every t. x_i from the inputs of the array, regenerated from E9's input stream.
  - **States** as E8.3: `static` for the constant tolerances and the band; `onset` and `steady` for the probe, the EWMA rules and the CUSUM rules on the probe; `onset` only for `cusum_t0` and `cusum_band`.
- **Detection metrics** as E8.3: detection rate, fault-free rate of the same group (`fpr_pair`), paired excess, first alarm within 10, 100 and 1000 inferences (not for `steady`), randomized window power at n = 10 and 100, detection at a matched per-inference false-alarm rate; percentile intervals over evaluation arrays with thresholds fixed (each trial weighted by the stage-2 weight of its array); the paired excess minus the band's on the same trials, formed per trial in alarm counts (integers, divided by N at the end), with a BCa interval (leave-one-array-out jackknife over the evaluation arrays that hold trials) and its p value.
- **Primary claims** (fixed before any run of this code; on `hermes1_new`; Holm over ten; the run fails when one of them is missing or not finite):
  - per read-noise treatment, P1: `cusum_probe` minus `probe`, both `onset`, window power at n = 10 for `checksum_offset_0.3` at t0 (the readouts coincide at t0; conditional on the calibrated thresholds);
  - per read-noise treatment and readout, P2: `cusum_probe` minus `band`, false-alarm rate at 10^6 t0 (two-stage);
  - per read-noise treatment and readout, P4: `const_age` minus `band`, false-alarm rate at 10^6 t0 (two-stage).
  Everything else is descriptive.
- **Not covered**: the other device models and the model mismatch of E11 (the rules there are E11's), exact equality and the per-group bands of E8.3 (E11's group rule covers per-group calibration under these statistics), faults that appear within a stream (E8.4).

## What is done
- 4 configurations x 16 rules x 2 readouts x 7 time points; 9 faults at 5 time points; outputs `fpr.csv`, `contrasts.csv`, `detection.csv`, `det_contrasts.csv`, `calibration.csv`, `primary.csv`, `records/<configuration>.npz` (not in the repository), `partial/<configuration>.json`. Each configuration is written when it is finished; `--resume` continues on the same machine and refuses when the plan or an input file differs. A run that is not a smoke run refuses to start while an input file is missing. BLAS runs on one thread.

## Checks
- **R0**: on `hermes1` with both read-noise treatments, `band` and `probe` of both readouts equal E11 run 20261220_1107 (counts per array, group and t, alarmed inferences and the thresholds, from `records/hermes1.npz`, which is not in the repository; the log says when it is missing, and R0 then fails), and so do their detection rates of E11's four faults (`band` static, `probe` steady) at the fault time points. Identities at t0: `const_t0` = `const_age` = `band`; `cusum_t0` = `cusum_band` = `cusum_probe`; both readouts of every rule whose t0 threshold is a t0 quantity (all but `const_eol` and `const_age_next`); s(t0) = 1.
- **R1**: the inputs regenerated for the offsets give x-bar P(t) of E11's probe statistic (r - u equals x-bar times one value per group, relative tolerance 1e-9).
- **R2**: as E8.3: the stored cells and the CUSUM grid reproduce the exact counts at every rule's threshold; every replicate and jackknife threshold lies inside them; on the first 20 evaluation arrays at every t, the interpolated CUSUM counts at the smallest and the largest replicate h are within 2 % of a direct run.
- **R3**: independent check (`experiments/E9.2/independent/e92_check.py`), written without reading `E9_2_measured_rules.py`: from this protocol, E11's `array_stats` and `build_laws` and E8.3's protocol it rebuilds the calibration (theta0, theta_p, the age table, the EWMA thresholds, sigma_p0, h), the statistics and counts of every rule for a subset of arrays and time points, the fault statistics of a subset of trials, the window thresholds, and the rates, intervals, contrasts and primary claims from the stored records.
- **R4**: the code, plan, protocol, check script, the modules and configurations it imports (E8.3, E11, E10, E9, E3.2, E3.1, E3, E1) and the library modules have the same hashes at the end of the run as at the start.

## Known before the freeze
- A smoke run of a first version (20 calibration arrays) left one replicate h outside E8.3's grid of factors 0.9 ... 1/0.9 with read noise on the probe; hence the wider grid here and 40 calibration arrays in the smoke.
- A trial run with 100 calibration arrays and 100 evaluation arrays of branches 41 and 43 (the trial branch in place of the primary ensemble; 200 trials per offset fault, otherwise full settings) passed R1, R2 and the t0 identities. The replicate h of the CUSUM rules spread over 0.86 to 1.16 times h with a new read per inference and 0.98 to 1.02 with one read state per time point. At the quantities of the primary claims on branch 43: P1 +0.144 (one read state per time point) and -0.035 (a new read per inference); P2 -0.007 and -0.003 (one read state, ratio and direct), -0.014 and -0.008 (new reads); P4 -0.008 and +0.002 (one read state), -0.008 and +0.000 (new reads). At 10^6 t0 the constant tolerance of t0 with the ratio readout reached 13 to 15 %, and the CUSUM with the stored t0 reference 4 to 8 % with new reads and 16 to 30 % with one read state. The primary ensemble (branch 44) has not been used.
- A run with the 500 calibration arrays and the first 20 evaluation arrays of `hermes1` passed R0: thresholds, counts, alarmed inferences and the detection of E11's four faults equal to E11 for both rules, both readouts and both read-noise treatments.
- Expected run time about 1.9 hours on one core (calibration about 7 minutes per configuration, evaluation about 3 minutes per 100 arrays), peak memory about 1.5 GB.

## Record
- Formal run `20261220_1658` (frozen at commit 80bc71c), 7476 s in one segment (the segment's time limit was lifted 3 minutes before it would have stopped the last configuration). Outputs in `results/E9.2/20261220_1658/`, log `logs/E9.2/E9.2_20261220_1658.log`, output of the independent check in `independent_check.txt`. The smoke run of the frozen code (`20261220_1656_smoke`) and its check passed.
- R0: band and probe of both readouts and both read-noise treatments equal to E11 (thresholds, counts, alarmed inferences, detection of E11's four faults; 8 comparisons) and the identities at t0: PASS. R1 PASS. R2 PASS (interpolated CUSUM counts within 0.0060 of direct runs). R4 PASS. R3 (`e92_check.py`, about 7 minutes): PASS, 147 items, no difference.
- Primary claims (`hermes1_new`, Holm over ten):
  - P1, `cusum_probe` minus `probe` (onset), window power at n = 10, `checksum_offset_0.3`, t0: +0.142 (+0.140 to +0.145) with one read state per time point, -0.030 (-0.035 to -0.027) with a new read per inference; Holm p 0.005 for both.
  - P2, `cusum_probe` minus `band`, false-alarm rate at 10^6 t0: one read state, ratio -0.0042 (-0.0067 to -0.0019), Holm p 0.005; direct -0.0011 (-0.0031 to +0.0009), Holm p 0.90. New reads: ratio -0.0092 (-0.0117 to -0.0069), direct -0.0036 (-0.0054 to -0.0017), Holm p 0.005 for both.
  - P4, `const_age` minus `band` at 10^6 t0: one read state, ratio -0.0047 (-0.0079 to -0.0014), Holm p 0.005; direct +0.0011 (-0.0011 to +0.0034), Holm p 0.90. New reads: ratio -0.0049 (-0.0076 to -0.0022), Holm p 0.005; direct -0.0000 (-0.0019 to +0.0019), Holm p 0.97.
- False-alarm rates at 10^6 t0 (both ensembles, both read-noise treatments):
  - `band`: ratio 1.66 to 1.85 %, outside the budget criterion everywhere; direct 1.11 to 1.13 %, within it everywhere.
  - `probe`: direct 0.96 to 1.01 %, within the budget everywhere; ratio 1.57 to 1.78 %, outside it.
  - `cusum_probe` (k = 0.35) and `cusum_probe_k01` within the budget with both readouts everywhere (0.75 to 1.33 %); `cusum_probe_k1` with the direct readout everywhere, with the ratio readout only with new reads per inference.
  - `const_age` (the same entry as `const_eol` at the last time point): direct 1.11 to 1.23 %, within the budget everywhere; ratio 1.19 to 1.36 %, within it only on `hermes1_new` with new reads.
  - `const_t0`: ratio 11.7 to 12.0 %; direct 0.04 to 0.05 %, within the budget (the direct residual shrinks with t under the measured statistics).
  - `cusum_t0` 4.8 to 28.9 %, `cusum_band` 4.4 to 25.0 %; the EWMA rules 0.95 to 0.99 %.
- Detection on `hermes1_new`, direct readout (per-inference rate / window power at n = 10), t0 and 10^6 t0:
  - One read state per time point:
    - `checksum_offset_0.3`: band 0.020 / 0.023 and 0.030 / 0.031; probe (onset) 0.055 / 0.121 and 0.112 / 0.328; `cusum_probe` (onset) 0.101 / 0.264 and 0.152 / 0.545.
    - `checksum_offset_1`: probe 0.520 / 0.993 and 0.655 / 1.000; `cusum_probe` 0.375 / 0.995 and 0.497 / 1.000.
    - `checksum_column_open`: band 0.199 / 0.268 and 0.155 / 0.179; probe 0.545 / 0.912 and 0.383 / 0.803; `cusum_probe` 0.407 / 0.844 and 0.274 / 0.720.
    - `data_offset_3`: window power at most 0.185 for every rule at these two time points; `data_column_open` at most 0.282.
  - A new read per inference: the probe's own read noise is a stale offset for the CUSUM (h = 12.7 for k = 0.35, 4.6 with one read state), and the CUSUM loses its advantage:
    - `checksum_offset_1`: probe 0.381 / 0.904 and 0.577 / 0.995; `cusum_probe` 0.123 / 0.371 and 0.185 / 0.769.
    - `checksum_column_open`: probe 0.429 / 0.766 and 0.291 / 0.639; `cusum_probe` 0.137 / 0.431 and 0.089 / 0.271.
- Records (`records/*.npz`, 387 MB) are not in the history; they are attached to the releases of this repository.

