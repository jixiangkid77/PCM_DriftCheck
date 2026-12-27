# E9.5 protocol: exact equality at 1 to 12 output bits under the measured device statistics

Plan: `experiments/E9.5/E9_5_config.py`; code: `experiments/E9.5/E9_5_exact_equality.py`; independent check: `experiments/E9.5/independent/e95_check.py`. Devices, arrays, inputs, read states, the law of the spread and the limit of the band are those of E9 (run 20261220_0518).

## Why
- E4 and E8.3 measured the false alarms of exact equality with the provisional drift parameters, and E17.4 in the running network at one resolution. This experiment measures them under the measured statistics at every resolution from 1 to 12 bits, tests the law that explains them, and asks what a count of unequal codes over a window finds once its limit is set for the age.

## Definitions
- **Arrays**: m = 16, c = 1, 128 x 128, 8 groups, 2000 inputs. Models: hermes1 (main), hermes2, pcmlike, hermes1 with g_min = 0. Calibration: 500 arrays of E9's branch 31; evaluation: arrays 0 to 499 of its branch 41, with E9's draws. Ages of E9, a factor of 10 apart.
- **Exact equality**: the checksum output y_c and the scaled sum y_d = (c/m) sum_j y_j of the group are rounded to the step q (nearest code, numpy `rint`), and an alarm is given if the codes differ. The residual is r = y_c - y_d. Step for b bits: q = 2 A / 2^b, A the largest magnitude of any output, data or checksum, of the calibration arrays at t0 (one read state). Code 0 is centred on 0, and outputs beyond A are not clipped. This range is wide for a checksum output, which is a mean of 16 columns, so the steps are coarse and the false alarms low; `steps.csv` gives the step over the spread of the residual and over that of the checksum output (root mean square at t0).
- **Readouts**: `direct`; `ratio`, outputs and residual times s = G_ref(t0) / G_ref(t) of the reference device of the array (E9).
- **Treatments**: `per_time`, one read of every device per age; `per_inference`, a new read of every device for every inference: E9's normal noise n of the residual with the variance V_c + V_d, of which the checksum column carries V_c / (V_c + V_d) n + sqrt(V_c V_d / (V_c + V_d)) z', z' new standard normals (`SeedSequence([20261350, 31 or 41, array])`, inferences x groups at every age in order); `converted`, as `per_time`, but every data output and the checksum output are first rounded to the step q before the sum, the scaling and the comparison: rint(s rint(y_c/q) q / q) against rint(s (c/m) (sum of rint(y_j/q)) q / q), evaluated from left to right in double precision. The sum of 16 codes lies on a boundary in 1 of 16 cases; these ties go to the even code but for the rounding of the products.
- **Devices without errors**: outputs of the weights themselves, (1 - g_min) W, the checksum output equal to the scaled sum. Exact equality then never fails; with `converted outputs` as above it fails by the rounding alone.
- **Leakage law**: if the position of an output between two code boundaries is uniform and independent of the residual, a residual r (after the scaling) leads to different codes with the probability min(|r| / q, 1). `law_residuals`: the mean of min(|r| / q, 1) over the measured residuals. `law_normal`: its mean for a normal residual with the spread sigma of E9's variance law, sqrt(2/pi) (1 - exp(-a^2/2)) / a + 2 Phi(-a), a = q / sigma. `first_order`: sqrt(2/pi) / a. The position is uniform only if the step is small against the spread of the outputs, up to about 1.25 of it. With coarser steps most outputs keep the code 0 and rarely reach a boundary, and the measured rate falls below the law. With the ratio readout the pooled residual is a normal one times the scale of one reference device per array, so `law_normal` lies above the measured rate by up to about 0.02 at 6 bits and late ages; `law_residuals` has no such error. `bits_for_budget`: the bit width at which `law_normal` would give 1 % (a = 79.79), log2(2 A / (a sigma)); it lies outside the range in which the law holds and only shows how far the step is from the spread of the residual.
- **Faults** of group 0, `per_time`, present at every age: the first data column or the checksum column reads 0; the read conductance of one data device moves by 1, that of one checksum device by 0.3 or 1 (row = `integers(128)` and sign, + if `random()` < 0.5, once per array and for all offsets, `SeedSequence([20261350, 7, array])`; the residual changes by (c/m) x_i or x_i times the offset).
- **Limit with the same false alarms** (`detection.csv`): alarm for |r| above the value that the same share of the healthy inferences exceeds as exact equality reports, per model, readout, age and bit width, from a histogram of |r| / sigma with 6000 bins up to 12, linear within a bin. The limit comes from the residuals that it is applied to; where exact equality gives no false alarm it is the largest residual (the upper edge of its bin). The false alarms in the table are those of all groups; `excess` is the detection minus the false alarms of group 0 in the same arrays.
- **Windows** (`windows.csv`, `window_pairs.csv`): 20 windows of 100 inferences per array and age. Statistics: the number of inferences with unequal codes; the mean of r^2. Limits at 1 % false reports: from the calibration arrays at t0; for the squares also this limit times sigma(t)^2 / sigma(t0)^2; and from the healthy windows of the evaluation arrays at the same age. For the counts the limit is randomized: a report from k on and with a fixed share at k - 1, so that exactly 1 % of the windows of the set that the limit comes from are reported (windows of every array and group); for the squares it is the 0.99 quantile.
- **Intervals**: percentile, 95 %, 2000 replicates over the evaluation arrays (one draw `integers(0, 500, (2000, 500))` for every table, `SeedSequence([20261350, 8])`; ends at the ranks 2.5 % and 97.5 % without interpolation), steps and limits fixed.
- **Primary claims** (fixed before the run):
  - P1: at 6, 8 and 10 bits the lower end of the false-alarm rate is above 1 % for every model, readout, treatment and age.
  - P2a: at 6, 8 and 10 bits the measured rate differs from `law_residuals` by at most 0.005 (`per_time` and `per_inference`, every model, readout and age). P2b: from `law_normal` by at most 0.02 with the direct readout; the difference with the ratio readout is reported.
  - P3a: exact equality keeps 1 % (upper end) only at 4 bits or fewer, for every model, readout, treatment and age. P3b: wherever it does (`per_time`), its excess detection of an open checksum column is below 0.05. P3c: there the limit with the same false alarms finds more (lower end above 0).
  - P4: hermes1, open checksum column, windows with the limit of the age: the squares find more than the count of unequal codes at 8 and at 10 bits, for both readouts and every age (lower end above 0). At 4 to 6 bits the smoke runs showed no such difference, and none is claimed.

## Checks
- R0: the limits of t0 from the calibration arrays equal `theta0` of E9 for every model; the false alarms of E9's band on the evaluation arrays equal E9's table where it has them on the same arrays (hermes1 `main_first_arrays.csv`, the other models `fpr.csv`).
- R1: the limits with the same false alarms report the same share of the healthy inferences as exact equality at 6, 8 and 10 bits (2e-4).
- R3: the independent check rebuilds arrays from the device formulas and every table from the records. R4: the input files are unchanged at the end of the run.

## Known before the run
- E8.3 (provisional parameters): 31 to 73 % false alarms at 6 bits, 74 to 93 % at 8 bits, 93 to 98 % at 10 bits. E17.4 (running network): 63 to 68 %.
- Smoke runs with 12 arrays: hermes1 at t0 54, 87 and 97 % false alarms at 6, 8 and 10 bits; devices without errors and converted outputs 6 %. The measured rate lies within 0.0025 of `law_residuals`; the largest difference from `law_normal` is 0.039, from the spread of 12 arrays and from the shape of the residual with the ratio readout. 1 % is kept only at 1 to 3 bits. P4 lower end +0.07; at 4 to 6 bits the count of unequal codes finds about as much as the squares, and from 7 bits on nearly every inference has unequal codes and the count says little.
- The 500 calibration arrays: A is 18.2 to 19.3 instead of 14.8 with 12 arrays, so the steps are a quarter wider than in the smoke runs, and P3a is stated with 4 instead of 3 bits.
- First forms of the claims, changed before the freeze: P2 on `law_normal` for both readouts; P3 on `bits_for_budget`, which lies outside the range of the law; P4 on single inferences, where at 8 and 10 bits a limit with the same false alarms (87 and 97 %) and exact equality find the same.

## Record
- Formal run `20261227_2053` (frozen at commit f96fc8c), 832 s in one segment. Outputs in `results/E9.5/20261227_2053/`, log `logs/E9.5/E9.5_20261227_2053.log`. The smoke run of the code and its check passed.
- R0 PASS (limits of t0 of every model; 58 false-alarm rates of E9's band equal). R1 PASS. R4 PASS. R3 (`e95_check.py`): PASS (462 s, `independent_check.txt`). It rebuilds all calibration and evaluation arrays of the four models from the device formulas; no count differs. Every column of the tables follows from the records.
- **Primary claims**: all hold. P1: at 6, 8 and 10 bits the lowest lower end is 25.3 % (pcmlike, 10^7 t0, 6 bits). P2a: the measured rate lies within 0.0019 of the mean of min(|r| / q, 1). P2b: within 0.0047 of the law of a normal residual with the direct readout; with the ratio readout the law lies up to 0.021 above it. P3a: 1 % is kept at 4 bits at most (pcmlike, direct readout, last two ages), in the other conditions at 3 or 2 bits. P3b: there exact equality finds at most 0.08 % more open checksum columns than false alarms. P3c: the limit with the same false alarms finds more in every case; the smallest lower end is 0.00003, at 1 bit, where the limit is the largest residual of all arrays. P4: at 8 and 10 bits the mean of r^2 finds more than the count of unequal codes, smallest lower end 0.076.

| false alarms (%), hermes1 | 2 bits | 3 bits | 4 bits | 5 bits | 6 bits | 8 bits | 10 bits | 12 bits |
|---|---|---|---|---|---|---|---|---|
| t0 | 0.0 | 0.5 | 10.9 | 26.3 | 48.9 | 85.1 | 96.2 | 99.1 |
| 10^4 t0, direct | 0.0 | 0.0 | 3.3 | 18.6 | 37.2 | 79.2 | 94.7 | 98.7 |
| 10^6 t0, direct | 0.0 | 0.0 | 1.7 | 17.7 | 36.8 | 79.2 | 94.7 | 98.7 |
| 10^4 t0, ratio | 0.0 | 1.8 | 14.8 | 32.1 | 55.5 | 87.3 | 96.8 | 99.2 |
| 10^6 t0, ratio | 0.1 | 4.1 | 20.2 | 40.4 | 63.6 | 90.1 | 97.5 | 99.4 |
| 10^6 t0, ratio, `per_inference` | 0.1 | 4.0 | 20.2 | 40.3 | 63.4 | 90.1 | 97.5 | 99.4 |
| 10^6 t0, ratio, `converted` | 0.0 | 7.9 | 31.4 | 55.7 | 68.3 | 90.2 | 97.5 | 99.4 |
| devices without errors, converted outputs | 0.0 | 0.2 | 4.2 | 6.0 | 6.1 | 6.2 | 6.1 | 6.1 |

- **Why**: the residual of a sound group has a spread of 0.65 steps at 6 bits and 10 steps at 10 bits (hermes1, t0). If the output lies anywhere between two boundaries with equal probability, a residual r changes the code with the probability min(|r| / q, 1), and the measured rates follow this law from 6 bits on to 0.002 for every model, readout and age (`per_time` and `per_inference`). A finer step brings more of the residuals over a boundary. By the law of a normal residual, 1 % would need a step of 80 times its spread. That is 0.40 to 1.35 times the whole range of the outputs, a resolution of about one bit, and at such steps the law no longer holds.
- **Coarse steps** do not help either. At 2 to 4 bits the step is 3 to 11 times the spread of the checksum output (hermes1), a normal output of this spread keeps the code 0 in 84 % of the inferences at 4 bits and 99 % at 3 bits, and the rate falls below the law. It is at most 0.1 % at 2 bits, below 1 % at 3 bits with the direct readout, and up to 7.9 % at 3 bits with the ratio readout (below 1 % in 40 of 87 conditions). The check is then blind: where it keeps 1 %, it reports an open checksum column in at most 0.6 % of the inferences, a limit on |r| with the same false alarms in up to 33 % (pcmlike, t0, 3 bits, where exact equality finds 0.1 %). The one fault that it sees in part is a full deviation of a checksum device at 4 bits, which only pcmlike with the direct readout keeps within 1 %, at the last two ages: excess detection 11 against 50 % and 10 against 47 %.
- **Rounding alone**: with devices without errors, exact equality of converted outputs fails in 4 to 6 % of the inferences from 4 bits on.
- **Fine steps**: from 8 bits on exact equality finds as much as a limit on |r| with the same false alarms (checksum faults, within 0.005). Its fault is not the statistic but the operating point: the false alarms are set by the drift and the step, at 70 to 98 %, and cannot be chosen. At 6 bits the limit finds 0.01 to 0.14 more, at 5 bits 0.02 to 0.33.
- **Windows of 100**: a limit on the number of unequal codes, set for every age, does not rescue the check. From 7 bits on more than 1 % of the sound windows have 100 unequal codes of 100 at t0, so the limit reports a share of these. At 4 to 6 bits the count finds a part of the open checksum columns: for hermes1 0.06, 0.17 and 0.08 on average over ages and readouts, the mean of r^2 0.22. The mean of r^2 finds more in every model, readout and age and for an open checksum column and a checksum offset of 1 (lower end above 0), at 4 to 6 bits too, where the smoke runs had not shown it.

| windows of 100, hermes1, 1 % false reports at every age: found (%), open checksum column / checksum offset 1 | t0 | 10^4 t0, direct | 10^6 t0, direct | 10^4 t0, ratio | 10^6 t0, ratio |
|---|---|---|---|---|---|
| mean of r^2 | 24.1 / 18.3 | 26.2 / 45.6 | 17.2 / 43.9 | 21.6 / 36.0 | 11.7 / 28.5 |
| count, 4 bits | 6.0 / 9.3 | 1.7 / 8.8 | 0.7 / 8.2 | 11.7 / 12.7 | 9.5 / 8.0 |
| count, 5 bits | 21.3 / 10.1 | 16.2 / 15.7 | 7.4 / 6.4 | 16.7 / 9.6 | 7.5 / 3.4 |
| count, 6 bits | 7.1 / 4.0 | 14.8 / 7.8 | 11.0 / 5.5 | 4.5 / 3.1 | 2.5 / 2.3 |
| count, 8 bits | 1.5 / 1.7 | 1.8 / 2.0 | 1.7 / 2.0 | 1.6 / 1.9 | 1.4 / 1.9 |
| count, 10 bits | 1.5 / 1.7 | 1.5 / 1.9 | 1.4 / 1.9 | 1.5 / 1.9 | 1.4 / 1.9 |

- With the limit of t0 the count at 6 bits leaves its false reports as the squares do without the law: from 1.2 % at t0 to 0.2 % (direct) and 4.4 % (ratio) at 10^6 t0. At 8 and 10 bits they stay at 0.8 to 1.3 %, but there the count finds almost nothing.

| windows of 100, hermes1, limit of t0: false reports (%) | t0 | 10^4 t0, direct | 10^6 t0, direct | 10^4 t0, ratio | 10^6 t0, ratio |
|---|---|---|---|---|---|
| mean of r^2 | 1.17 | 0.06 | 0.05 | 5.03 | 13.73 |
| mean of r^2, limit times the law | 1.17 | 0.99 | 1.25 | 1.48 | 1.95 |
| count, 6 bits | 1.15 | 0.24 | 0.21 | 2.43 | 4.40 |
| count, 8 bits | 1.08 | 0.79 | 0.77 | 1.17 | 1.33 |
| count, 10 bits | 1.05 | 0.85 | 0.85 | 1.13 | 1.32 |

- The open data column and the full deviation of one data device are found by none of these rules (at most 2.3 % of the windows at 1 % false reports, hermes1).
