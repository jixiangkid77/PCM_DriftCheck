# E12.10 protocol: what the moving width gives beside the moving centre, and test reads at a quarter of their share

Plan: `experiments/E12.10/E12_10_config.py`; code: `experiments/E12.10/E12_10_fixed_width.py`; independent check: `experiments/E12.10/independent/e1210_check.py`. The arrays are those of E12.9 (ResNet-18, 976 arrays: 61 tiles on the chips 0 to 15) and of E18.6 (transformer, 672 arrays: 84 tiles on the chips 0 to 7), with their devices, inputs, renewals at half the age, read states, fault sites, onsets and errors that end.

## Why
- The band of E12.9 and E18.6 has a centre that moves with the probe and a width that moves with the variance law. It was compared with a constant tolerance that has neither. A width that stays at the one of t0 around the moving centre was followed by windows only (`probe_t0` in E17.2 and E17.6), not until a fault is found, so the gain in time was not divided between the two.
- Test reads were followed in the ResNet-18 only, and with a share of reported healthy groups four times that of `quarter`.

## Definitions
- **Statistic**: u, the residual of a group minus its centre from the last probe read; s0, its width from the renewal at t0 (root of half its own mean square over the 256 test inferences and half the mean of its tile); rho, the factor of the variance law of the tile, chip and age (centre at the probe, inputs of the last renewal; ResNet-18: records of E17.2, `rho17` of the arm `timed` for the chips 0 to 7 and `rho` for 8 to 15; transformer: `rho` of E18).
- **Report of the window sums**: in every window of 100 inferences the first one at which the magnitude of the running sum of z passes 100 L1 or the running sum of its square passes 100 L2; at most one per window. L1 and L2 are the limits of `quarter` in the earlier experiments: 0.99875 quantiles (smallest value whose share is reached) of the healthy windows of the development arrays at t0, per stage or kind of matrix (part).
- **Policies**
  - `quarter`: z = u / (s0 rho), limits L1 and L2. As in E12.9 and E18.6.
  - `fixed_quarter`: z = u / s0, the same limits.
  - `fixed_equal`: z = u / s0, limits f L1 and f^2 L2, one factor f per part and age. The level of a healthy window is the larger of a / L1 and the root of b / L2, with a the largest magnitude of the running sum and b the sum of squares of u / s0, both over 100. If `quarter` reports k healthy windows of the evaluated arrays of a part at an age, f is the mean of the k-th and the (k+1)-th largest level (1.001 times the largest if k is 0). Both policies then report the same number of healthy windows in every part and age, but for one or two where the k-th and the next level are equal (a few windows of an array have the same inputs). `constant_equal` of E12.9 took its factors from the windows of E17.2, half of the arrays with other read states, and its shares were not quite equal. The windows of the ResNet-18 are computed in this run (`windows_<tile>.npz`); those of the transformer are in the records of E18.
  - `tests`: one test read every 16 inferences, in turn the probe input and the references 85 and -86 at the data converters (E12.6, E12.9). A group is reported by a probe read if the largest change of its 16 data codes is above a limit: the change is the magnitude of y - (y.y0 / y0.y0) y0 over the mean magnitude of y0, with y the codes of all data columns of the tile now and y0 those of the last renewal. It is reported by a reference that is read off by more than 4 steps. The limit per part and age is passed by 0.48 % of the healthy groups in one probe read, which is 1 % per 100 inferences. First read: ResNet-18 as in E12.6; transformer `SeedSequence([20261540, 5, tile, chip])`, `integers(16)`.
  - `tests_quarter`: the same with 0.12 %. This is the counterpart of `quarter`, whose shares are a quarter of those of E17. On the development arrays both cause at most 0.025 verifications without a fault per group and 1000 inferences at t0 (0.25 % of the windows; 0.12 % of the groups in every third read). The references have no share to reduce. The read state is the same over the 8000 inferences, so a healthy group above the limit of the probe reads is reported by every one of them. The test reads themselves, 62.5 per 1000 inferences, are not in `cost.csv`.
- **Limits of the probe reads**: 1 - 0.0048 and 1 - 0.0012 quantiles (`inverted_cdf`) of the largest change per group. ResNet-18: the values `far` without noise in the records of E12.6 (development tiles, 8 chips, 4 read states per age). Transformer: the development tiles of E18 on 8 chips; at the age number i the renewal of E18 with the inputs stored at t0 (read state 1 + 2i of the chip), then the read states 100 + 4i + q of the chip, q = 0 to 3.
- **Verification** as in E12.9 and E18.6: after a report the next 8 inferences of the 17 columns are recomputed; the group fails if the root mean square error of a column is above the tolerance of the part times its error at the renewal. A report of a test read is verified in the same way.
- **Faults**: the 16 of E12.9 and the 11 of E18.6. **Found**: end of the first verification that fails (report plus 8), counted from the onset; only reports from the onset on count. `costly`: mean of bit 7 at 0 and bit 6 at 1 in the ResNet-18, and of the four stuck bits 7 and 6 in the transformer, as before. `nine`: mean of the open data line and the eight stuck bits 7 to 4. **Errors that end** as before: bit 7 or bit 6 of a data converter inverted for 1 to 200 inferences; caught if a report that falls into the error leads to a verification that fails.
- **Averages**: faults over the arrays, tiles weighted by the tiles of their matrix in the network per evaluated tile (transformer: per tile among the 84 of E18). Healthy groups: mean per tile, mean of the tiles of a part, parts weighted by their group checks per image.
- **Intervals**: percentile, 1000 replicates of the tiles within every part, the draws of the earlier experiments (`SeedSequence([20261352, 11, 0])` for the ResNet-18, `SeedSequence([20261440, 11, 1])` for the transformer), so that the rows of `quarter` and `tests` can be compared with theirs. Limits, factors and tolerances fixed, as there.
- **Tables**: `limits.csv`: the limits L1 and L2, tolerance, healthy windows, windows reported by `quarter`, factor f and the two limits of the probe reads, per part and age. `found.csv`: share found within 100, 1000 and 7000 inferences, per fault and for `costly` and `nine`. `times.csv`: median and 0.9 quantile of the inferences until a fault is found (weighted; -1: more than 7000; limits of the interval by the nearest replicate) and the mean number of verifications from the onset up to the catch over the arrays in which it is found within 7000. `cost.csv`: verifications without a fault per group and 1000 inferences, and those that fail, for the network and every part. `bursts.csv`: share of the errors that are caught. `differences.csv`: `quarter` minus each other policy, tile by tile in the same replicates, at every age: `costly` within 100 and within 1000 inferences, `nine` within 1000, and the verifications of `cost.csv`.

## Primary claims (10^4 t0; Holm over the eight)
- P1 (ResNet-18), P2 (transformer): `costly` found within 1000 inferences, `quarter` minus `fixed_equal`.
- P3, P4: `costly` found within 100 inferences, `quarter` minus `tests_quarter`.
- P5, P6: `nine` found within 1000 inferences, `quarter` minus `fixed_equal`.
- P7, P8: `costly` found within 1000 inferences, `quarter` minus `fixed_quarter`.
- `fixed_equal` takes its factor from the healthy windows of the evaluated arrays at the same age, which nobody has in use. P1, P2, P5 and P6 ask whether the width tells faults better, not whether it is needed: a value near zero means that the moving width only keeps the share of reports. P7 and P8 compare with the width that can be used without knowing the drift, at the same limits and at another number of verifications (`cost.csv`).
- P3 and P4 compare with test reads as such, not with a quarter of their share: a stuck bit 7 to 4 is caught by a reference, which has no share. The share matters for the open data line and other faults of a line or of devices.

## Checks
- R0: every record of `quarter` and `tests` equals that of E12.9 in the ResNet-18, and every record of `quarter` that of E18.6 in the transformer; the limits of `tests` in the ResNet-18 equal those of E12.6. The log also gives the largest difference between the healthy windows reported by `fixed_equal` and by `quarter` in a part and age. R2: the first tile of each network computed again, every record equal. R3: the independent check sets the limits of the probe reads and the factors again, rebuilds arrays of both networks with every policy, age, fault and error, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.2, ResNet-18, windows at 10^4 t0: with the limits of t0 `probe_t0` reports 0.58 % of the healthy windows and the law 1.45 %; at 1 % of the healthy windows of every stage they detect the nine faults in 0.638 and 0.644 of the windows. The law makes the band narrower than at t0.
- E12.9 and E18.6, 10^4 t0: `quarter` finds `costly` within 1000 inferences in 0.97 and 0.94, with 0.037 and 0.020 verifications without a fault per group and 1000 inferences; `tests` in the ResNet-18 finds it within 100 inferences in 0.96 (`quarter` 0.83).
- Smoke run (one tile per stage on the chips 0 to 8, every tenth tile of the transformer on two chips, t0 and 10^4 t0): R0 and R2 hold; the healthy windows reported by `fixed_equal` and by `quarter` differ by one in one stage, where two levels are equal. At t0 the three bands report the same windows. At 10^4 t0 `quarter` minus `fixed_equal` is -0.005 and +0.011 for `costly` and -0.002 and +0.005 for `nine` within 1000 inferences; `quarter` minus `fixed_quarter` is +0.02 and +0.23 for `costly`. `tests_quarter` finds `costly` within 100 inferences more often than `quarter`, by 0.06 and 0.39.

## Record
- Formal run `20261230_1555` (frozen at commit ba2bffb), in two segments: the machine stopped after 50 of 145 parts (4405 s), then resumed from the stored parts, 1033 s. Outputs in `results/E12.10/20261230_1555/`, log `logs/E12.10/E12.10_20261230_1555.log`. The smoke run of the code and its check passed.
- R0: `quarter` and `tests` of the ResNet-18 equal E12.9 in all 1 303 552 values, `quarter` of the transformer E18.6 in all 432 768. R2 PASS. R4 PASS. R3 (`e1210_check.py`): PASS.

| P (10^4 t0; Holm over the eight) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, `costly` found within 1000 inferences, `quarter` minus `fixed_equal` | -0.006 | -0.018 to 0.004 | 1 |
| P2 transformer, the same | +0.001 | -0.006 to 0.007 | 1 |
| P3 ResNet-18, `costly` within 100, `quarter` minus `tests_quarter` | -0.131 | -0.174 to -0.090 | 0.016 |
| P4 transformer, the same | -0.370 | -0.399 to -0.337 | 0.016 |
| P5 ResNet-18, `nine` within 1000, `quarter` minus `fixed_equal` | -0.007 | -0.020 to 0.006 | 1 |
| P6 transformer, the same | -0.000 | -0.007 to 0.006 | 1 |
| P7 ResNet-18, `costly` within 1000, `quarter` minus `fixed_quarter` | +0.048 | 0.032 to 0.065 | 0.016 |
| P8 transformer, the same | +0.268 | 0.241 to 0.292 | 0.016 |

| 10^4 t0: ResNet-18; transformer | `quarter` | `fixed_quarter` | `fixed_equal` | `tests` | `tests_quarter` |
|---|---|---|---|---|---|
| `costly` within 100 | 0.83; 0.61 | 0.72; 0.30 | 0.83; 0.62 | 0.96; 0.98 | 0.96; 0.98 |
| `costly` within 1000 | 0.97; 0.94 | 0.92; 0.67 | 0.98; 0.94 | 1.00; 1.00 | 1.00; 1.00 |
| `nine` within 1000 | 0.72; 0.48 | 0.60; 0.31 | 0.72; 0.48 | 1.00; 0.94 | 1.00; 0.93 |
| data line open within 1000 | 0.55; 0.01 | 0.31; 0.00 | 0.56; 0.01 | 0.99; 0.53 | 0.99; 0.48 |
| checksum line open within 1000 | 0.91; 0.37 | 0.89; 0.25 | 0.91; 0.36 | 0.01; 0.00 | 0.00; 0.00 |
| bit 7 inverted for 5; 10 inferences, caught, ResNet-18 | 0.34; 0.89 | 0.06; 0.54 | 0.34; 0.87 | 0.25; 0.57 | 0.25; 0.57 |
| the same, transformer | 0.03; 0.16 | 0.00; 0.03 | 0.04; 0.17 | 0.25; 0.57 | 0.25; 0.57 |

| verifications without a fault per group and 1000 inferences, t0; 10^2; 10^4; 10^6 t0 | ResNet-18 | transformer |
|---|---|---|
| `quarter` and `fixed_equal` | 0.025; 0.037; 0.037; 0.051 | 0.014; 0.017; 0.020; 0.036 |
| `fixed_quarter` | 0.025; 0.010; 0.012; 0.024 | 0.014; 0.002; 0.001; 0.001 |
| `tests` | 0.117; 0.129; 0.145; 0.109 | 0.141; 0.148; 0.147; 0.178 |
| `tests_quarter` | 0.019; 0.031; 0.049; 0.057 | 0.043; 0.070; 0.040; 0.059 |

- **What the moving width does.** Around the renewed centre the residual gets narrower than at t0 in every part but the first stage of the ResNet-18 (factor 0.66 to 0.86 at 10^4 t0, 1.00 there). A width that stays at the one of t0 then reports fewer healthy windows and fewer faults: at 10^4 t0 it finds `costly` within 1000 inferences in 0.67 of the arrays of the transformer in place of 0.94 and in 0.92 of the ResNet-18 in place of 0.97. The moving width keeps the reports from falling without a new calibration. They rise with the age: verifications without a fault at 10^6 t0 are about twice those at t0.
- **What it does not do.** At 10^4 t0 and the same number of healthy windows reported the two widths find the same faults (P1, P2, P5, P6; every interval within 0.021 of zero). The moving width does not tell faults from drift better there; the factor of `fixed_equal`, however, has to be known, and it was taken from the evaluated arrays. At 10^2 t0 the fixed width is ahead by 0.005 (0.001 to 0.009) in the transformer. At 10^6 t0 `quarter` is ahead by 0.006 (0.001 to 0.011) in the ResNet-18 and 0.023 (0.013 to 0.035) in the transformer, there within 100 inferences by 0.038 (0.019 to 0.056).
- **Test reads find a lasting fault of a data column sooner in both networks**: `costly` within 100 inferences in 0.96 and 0.98 against 0.83 and 0.61. With `tests_quarter` they cost 0.049 verifications without a fault per group and 1000 inferences against 0.037 in the ResNet-18 and 0.040 against 0.020 in the transformer, where the ratio at the other ages is 1.7 to 4. Until an open data line is caught they need 1.9 and 4.5 verifications, the band 1.1 and 1.4. They need 62.5 reads per 1000 inferences, which are not counted here, and they do not see the checksum column (0.00 to 0.02 at every age), whose open line the band finds in 0.91 and 0.37 (1.00 and 0.55 at t0, 0.75 and 0.20 at 10^6 t0). For errors that end the band leads for bit 7 inverted for 5 to 10 inferences in the ResNet-18 only, at t0 not for 5; in the transformer the test reads catch as many or more for every error.
- A quarter of their share costs the test reads nothing for the stuck bits and the open data line of the ResNet-18. A short between data lines and eight stuck devices of a group are found in 0.60 and 0.20 in place of 0.65 and 0.30 within 1000 inferences. In the transformer the open data line falls from 0.53 to 0.48 within 1000 inferences.
- Limits: one fault that is new after the renewal; limits, factors and tolerances fixed in the intervals, which do not cover the draw of chips; the arrays of E12.9 and E18.6.
