# E5.2 protocol: a time-aware sign reference for the sign-cell encoding

Plan: `experiments/E5.2/E5_2_config.py`; code: `experiments/E5.2/E5_2_sign_reference.py`; independent check: `experiments/E5.2/independent/e52_check.py`. Physics (`E1Config`), the flip ensembles, the dense time grid, kappa and FPR0 (`E5Config`), the builder of encoding c (`encodings.build`) and E5's flip model (`model.p_flip_model`) are unchanged.

## Why
- In encoding c every logical weight has a PCM sign cell programmed to a high (0.8) or low (0.2) level; E5 resolves it against one drifting PCM reference cell at 0.5 (`pcm_ref`). Lawful flips grow with the spread of the drift exponents, and beyond the edge t_c, where the share of group readouts containing a flipped sign cell reaches kappa FPR0 = 0.5 %, a faulty flip is not separable from lawful ones (t_c = 1.24 x 10^4, 86.7 and 10.3 at sigma_nu = 0.01, 0.02 and 0.04 in E5).
- A sign reference that follows time (as in time-aware sign references of earlier work) removes the random trajectory of the reference cell. This step measures how far that moves t_c.

## Definitions
- **Flip ensembles** (E5): for each sigma_nu in {0.005, 0.01, 0.02, 0.04}, 1600 arrays of encoding c with m = 16, devices from `SeedSequence([20260821, 10, array, sigma index])`; R = C = 128; t/t0 = 10^(k/2), k = 0 ... 16.
- **Sign rules** (a sign cell of programmed sign +1 flips when it reads -1, and the reverse):
  - `pcm_ref`: g_s(t) > g_ref(t) of the array's sign reference cell (E5);
  - `fixed_th_raw`: g_s(t) > 0.5;
  - `fixed_th_norm`: s(t) g_s(t) > 0.5, s(t) the ratio normalization of the array's ratio reference cell;
  - `time_aware`: g_s(t) > th(t), th(t) = sqrt(0.8 (t/t0)^(-mu_nu(0.8)) 0.2 (t/t0)^(-mu_nu(0.2))), mu_nu the model's mean drift exponent; one threshold for every array, no reference cell.
- **Quantities** per sigma_nu, rule and t: the lawful flip rate (share of sign cells flipped, averaged over arrays), the contamination (share of groups, m data columns and their checksum column, with at least one flipped sign cell), t_c = the t at which the contamination reaches kappa FPR0 = 0.5 %: in log t, interpolated on the running maximum of the simulated contamination, and on the model on 61 log-spaced points of [10^0, 10^8] (E5's definitions).
- **Models**: `pcm_ref` E5's `model.p_flip_model`; the deterministic thresholds (`fixed_th_raw`, `time_aware`): the programming spread integrated on 4001 uniform nodes over +-6 sigma_p with renormalized Gaussian weights, the drift exponent clip(mu_nu(g0) + eta) in closed form (a high cell is below th iff nu > ln(g0 / th) / ln(t/t0)), cells independent: contamination 1 - (1 - p_hi)^(n/2) (1 - p_lo)^(n/2), n = R (m + 1). No model for `fixed_th_norm`.

## What is done
- The four rules on the same ensembles; outputs `flip_rate.csv`, `t_c.csv`.

## Checks
- **R0**: `pcm_ref` reproduces E5's t_c (model and empirical, as E5's log records them to four significant digits) for every sigma_nu.
- **R2**: for the deterministic thresholds, the model flip rate against simulation at every point with at least 20 observed flips (E5's convention), z = (simulated - model) / sqrt(model (1 - model) / cells), every |z| within the Bonferroni gate Phi^-1(1 - 0.01 / (2 n)) for n points (family-wise 1 % if the points were independent; the flips are nested over t, so neighbouring points are positively correlated and the gate is conservative).
- **R3**: the independent check `experiments/E5.2/independent/e52_check.py`.
- **R4**: input files unchanged during the run.

## Known before the freeze
- A smoke run (60 arrays, sigma_nu = 0.02) passed R2 and R4; t_c of `pcm_ref` from the model was 86.73 as in E5.
- A full-size trial of a first version (41 quadrature nodes, gate |z| <= 2.5): every count and t_c reproduced, R0 exact for every sigma_nu (t_c of `pcm_ref` inf, 1.24e4, 86.73, 10.31 from the model and inf, 1.028e4, 66.79, 10.1 empirical); `time_aware` t_c 1.73e4 (model) and 1.504e4 (empirical) at sigma_nu = 0.02, 80.8 and 49.3 at 0.04. R2 failed: at three `time_aware` points the 41 nodes could not resolve the jump of a low cell's flip probability where its threshold crosses the lower clip of nu (largest |z| 21.0; at most 1.41 with 4001 nodes), and two `fixed_th_raw` points gave z = -3.47 and +2.61, unchanged by the quadrature, with neighbours of the same sign (-2.44, -1.92). Hence the 4001 nodes and the Bonferroni gate.
- A full-size run of this version: the empirical t_c as in the trial, model t_c of `time_aware` 1.730e4 at sigma_nu = 0.02 and 80.4 at 0.04 (80.8 with 41 nodes); R2 PASS with 69 points of at least 20 observed flips, largest |z| 3.47 (`fixed_th_raw`, sigma_nu = 0.01, 10^5 t0) against the gate 3.80; the largest `time_aware` |z| 2.48 (sigma_nu = 0.02) and 1.42 (0.04).
- Expected run time about 2 minutes.

## Record
- Formal run `20261220_1348` (frozen at commit 13cba59), 62 s. Outputs in `results/E5.2/20261220_1348/`, log `logs/E5.2/E5.2_20261220_1348.log`, output of the independent check in `independent_check.txt`.
- R0: `pcm_ref` equal to E5's t_c for every sigma_nu (model inf, 1.24e4, 86.73, 10.31; empirical inf, 1.028e4, 66.79, 10.10): PASS. R2: 69 points, largest |z| 3.47 (`fixed_th_raw`, sigma_nu = 0.01, 10^5 t0) against the gate 3.80: PASS. R4 PASS. R3 (`e52_check.py`, about 1 min): PASS (160 lines, none differing).
- t_c of `time_aware` (model, empirical): inf at sigma_nu = 0.005 and 0.01 (contamination 0 up to 10^8 t0); 1.730e4 and 1.504e4 at 0.02 (`pcm_ref` 86.73 and 66.79, a factor of about 200); 80.42 and 49.29 at 0.04 (`pcm_ref` 10.31 and 10.10, a factor of about 5).
- The fixed thresholds do not help: `fixed_th_raw` reaches t_c first at every sigma_nu (empirical 7171, 367.9, 33.28, 9.345), with a flip rate of 0.25 to 0.27 at 10^8 t0, as the high level drifts down toward 0.5; `fixed_th_norm` follows `pcm_ref` (empirical inf, 1.400e4, 100.8, 10.12).
- At 10^8 t0 and sigma_nu = 0.02 the contamination of `time_aware` is 0.996 (flip rate 0.0026): the time-aware threshold moves the edge, it does not remove it.
