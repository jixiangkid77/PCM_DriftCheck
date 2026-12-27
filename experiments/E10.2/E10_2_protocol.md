# E10.2 protocol: what any linear code can find with a given number of check values

Plan: `experiments/E10.2/E10_2_config.py`; code: `experiments/E10.2/E10_2_linear_codes.py`; independent check: `experiments/E10.2/independent/e102_check.py`. Device models, arrays, moments and the normal test are those of E10 (`E10_detection_bound.py`: `Tables`, `stats_of`, `weights`, `t_grid_of`).

## Why
- E10 bounds every rule on the residuals of one code: a check column that stores the mean of 16 data columns. Other codes were left open: sums with weights, several sums over the same columns, sums over rows, and both directions together. This experiment bounds all of them at once and evaluates eleven of them.

## Definitions
- **Code**: n stored weights (device pairs) and q check values. Check value k stores the sum_j B_kj w_j of the weights w_j, clipped to [-1, 1], and is compared with the same sum of the values that the data devices hold at the age t. The sums may run over columns, over rows or over both. The coefficients B do not depend on the weights. The redundancy is q / n; one check value per 16 weights is the design of E10.
- **Errors**: at the age t (one read state) pair j deviates from its mean by an error with the variance v_j = Ve(w_j, t), check value k by one with the variance D_k. `devices`: the check value is stored in a device pair, D_k = Ve(U_k, t), U_k the stored value. `exact`: D_k = 0. The errors are independent. The observer knows the means and the variances, so it holds the q differences s with the covariance S = diag(D) + B V B^T, V = diag(v_j). Errors are taken as normal; `sampled.csv` tests this.
- **Fault**: the read conductance of one device of pair j moves by an offset +delta or -delta, equally likely, delta in units of the conductance range. The best test at the level alpha = 1 % knows j. It has the power P(d_j), P(d) = Phi(d - z) + Phi(-d - z), z the 1 - alpha/2 quantile, with d_j^2 = delta^2 x_j and x_j = B_j^T S^-1 B_j. alpha bounds, for every pair j, the probability that a false report covers j, whatever a report covers (a check value, a group, a block, the array). The plain sum reaches its bound with one test per check value. A code whose check values overlap would first have to locate j, so the comparison favours the other codes.
- **What the code can share out**: sum_j v_j x_j = tr(S^-1 B V B^T) = q - tr(S^-1 diag(D)) <= q. With s_k the k-th diagonal entry of B V B^T, the sum is at most sum_k s_k / (s_k + D_k), and the plain sum over separate groups reaches this value. `used` is the mean of v_j x_j over the weights divided by q / n. It is 1 for exact check values with S of full rank; `both_32` has the rank 63 of 64 per block and so 0.984.
- **Bound of the mean detection**: x_j = y_j / (1 + v_j y_j), where y_j is the same expression without pair j. If the weights are drawn independently and D does not depend on them (exact check values, or D replaced by its smallest value), y_j does not depend on w_j. The expected mean over the weights of P(delta sqrt(x_j)) therefore lies below the upper concave hull of the points (mean over w of v x, mean over w of P(delta sqrt(x))), x = y / (1 + v y), 0 <= y < infinity, at the abscissa (q / n) times `used`.
  - `use` = `any`: `used` = 1 for exact check values. For check values in devices, S is at least D_min + B V B^T with the smallest pair variance D_min over the stored values, and `used` is at most s / (s + D_min), s = |B_k|^2 mean(v), the mean over the weights (concavity). This holds for every code whose rows of B have at most the given length.
  - `use` = `plain`: the hull at the value of `used` that the plain sum reaches with the same check values. A reference value and not a bound: D_k depends on the weights of its sum, and a code can use its check values slightly better than the plain sum. `primary.csv` reports how close a tested code with check values in devices comes to it for an offset of 1.
  - Hull over y = 0 and 1200 values spaced evenly in log y from 1e-6 to 1e6 over mean(v); means over w from |w| of all arrays rounded to 1/400 (the mean of v from the weights themselves). At redundancies beyond the last point of the hull its last value holds.
- **Offsets that every device needs**: from sum_j v_j x_j <= q `used`, and from v_j x_j <= 1, a code finds every pair with 90 % only from delta = d* sqrt(max(mean(v) n / (q `used`), largest v)), the largest v over the same values of |w| from 0 to 1, d* = 3.857 with P(d*) = 0.90 (`dmin_every`). `dmin_mean`: the smallest delta at which the bound of the mean reaches 90 %.
- **Codes** (`CODES`, all with one check value per 16 weights): `sum_16`, the plain sum of 16 columns; `subset_8`, `_4`, `_2`, `_1`, only the first 8, 4, 2 columns or the first one of each group; `linear_16`, coefficients 1 to 16; `two_32`, a plain sum and a sum with the coefficients 1 to 32 over the same 32 columns; `sign_128`, eight sums over all columns with the signs (-1)^(number of ones that the binary numbers k and j share), k = 0 to 7 the sum and j the column (its result for exact check values is close to that of `sum_16`, because the signs depend on j modulo 8 only); `random_128`, eight sums with standard normal coefficients, one draw of 8 x 128 for all rows (`SeedSequence([20261340, 1])`), each sum scaled to the length below; `row_16`, a check row per 16 rows; `both_32`, a check column per 32 columns and a check row per 32 rows. Sums over rows compare outputs only if the rows of a sum receive the same input, so they need reads of their own; here they are granted them.
- **Length of the coefficients**: |B_k| = c / 4 with c = 1 (the design: a stored check value has the standard deviation of a mean of 16 weights, 0.12) and c = 3. `exact` check values are evaluated at c = 1; their result does not depend on c.
- **Arrays**: the weights of the first 50 arrays of E10 (128 x 128, normal with the standard deviation 0.5, clipped to [-1, 1]). Models and ages of E10's measured statistics: hermes1 (main), hermes2, pcmlike, hermes1 with g_min = 0. Every code at every age of hermes1 and at the first and last age of the others; the plain sum everywhere.
- **Tables**: `bound.csv` (redundancies 1/32 to 1; offsets 0.25, 0.5, 1), `codes.csv` (offset 1: mean detection with the standard error over the arrays; the mean of the weakest and of the strongest column, or row for `row_16`; the weakest single weight; mean detection at 0.25 and 0.5; `dmin_mean`, infinite if weights are left out), `stuck.csv` (the bound for offsets of the size that a stuck device has on average, |level - mean conductance|, level g_min or 1, in the device that holds the weight or in the other one of the pair, direction known, z the 1 - alpha quantile; the spread that a stuck device loses, which would raise the detection, is not counted), `sampled.csv`.
- **Sampled devices** (hermes1, first and last age, c = 3, `devices`): array 0, 4000 draws of every device from its own law (programming, drift, read; `SeedSequence([20261340, 2, index of the age])`). Share of |T_j| > z for the normal test T_j of every weight that enters a check value, without a fault and with the offset +1 or -1 (mean of both), against the normal value.
- **Scope**: the claims hold for the mean over the weights and for an offset of 1. Where the detection of the plain sum is low (smaller offsets, and an offset of 1 at t0 with check values in devices), its point lies below a straight part of the hull: a code that leaves weights out can raise the mean at the cost of the weights that it leaves out. `codes.csv` shows both. The coefficients do not know the weights, the weights are independent draws, and one device deviates.
- **Primary claims** (fixed before the run):
  - P1: with one exact check value per 16 weights, the bound of the mean detection of an offset of 1 exceeds the detection of the plain sum by less than 0.05 for every model and age.
  - P2: no tested code exceeds its bound (`any`) by more than 0.002.
  - P3: no tested code exceeds the plain sum with the same check values by 0.07 or more in mean detection of an offset of 1.

## Checks
- R0: `dmin_mean` of the plain sum with check values in devices, c = 1, equals `dmin_gauss` of E10 run 20261220_0851 for every model and age (relative 1e-6).
- R1: 200 random codes (2 to 64 weights, any number of check values up to that, random coefficients and variances, a quarter with exact check values): the identity of the sum and x = y / (1 + v y) hold to 1e-8, the sum is at most q, every v_j x_j at most 1.
- R3: the independent check computes the moments from the device formulas, every table and the claims without the code of this experiment. R4: the input files are unchanged at the end of the run.

## Known before the run
- E10: the plain sum with device check values finds an offset of 1 with 0.08 at t0 and 0.32 at 10^6 t0 (normal), with a checksum computed digitally 0.61 and 0.90.
- Smoke runs with 4 of the 50 arrays covered every model, age and code, so the claims are not blind. P1 +0.032 (hermes1 with g_min = 0, last age), P2 -0.0001, P3 +0.058. hermes1, one exact check value per 16 weights: at most 0.614 at t0 and 0.926 at 10^6 t0, plain sum 0.609 and 0.897. Two earlier forms of the bound were tried there: one that lets the coefficients follow the weights (0.70 at t0), and the present one without the row `use` = `plain`. A search for better coefficients (gradient, 13 to 16 starts, up to 8 check values over 128 weights) found gains over the plain sum of at most 0.024 for exact check values and 0.056 for check values in devices, and no code above its bound.

## Record
- Formal run `20261227_2053` (frozen at commit 8e74684), 969 s in one segment. Outputs in `results/E10.2/20261227_2053/`, log `logs/E10.2/E10.2_20261227_2053.log`. The smoke run of the code and its check passed.
- R0 PASS (`dmin_mean` of the plain sum equals E10's for every model and age). R1 PASS. R4 PASS. R3 (`e102_check.py`): PASS (299 s, `independent_check.txt`). It takes the moments by another quadrature, finds the hull in another way, recomputes every column of the tables, and draws the sampled devices anew. It also optimises the coefficients of 27 codes (one, two and four check values per 32 weights) to exceed the bound, and none does; the closest lies 0.0016 below. 23 of them find more than a plain sum with as many check values, by up to 0.089.
- **Primary claims**: P1 holds: with one exact check value per 16 weights, the bound for any code lies at most 0.032 above the plain sum (hermes1 with g_min = 0, last age; hermes1 0.005 at t0 and 0.029 at 10^6 t0). P2 holds: every tested code stays below its bound. P3 holds: a tested code gains at most 0.058 over the plain sum with the same check values (`sign_128`, devices, c = 1, hermes1 with g_min = 0, last age; hermes1 0.029).

| hermes1, one check value per 16 weights, offset 1 | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| devices, c = 1: plain sum | 0.080 | 0.152 | 0.237 | 0.322 |
| devices, c = 1: best tested code | 0.107 (`subset_4`) | 0.177 (`subset_8`) | 0.256 (`subset_8`) | 0.322 (`row_16`) |
| devices, c = 1: hull at the use of the plain sum | 0.110 | 0.185 | 0.263 | 0.340 |
| devices, c = 1: bound for any code | 0.169 | 0.310 | 0.462 | 0.607 |
| devices, c = 3: plain sum | 0.266 | 0.422 | 0.542 | 0.627 |
| devices, c = 3: best tested code | 0.280 (`subset_8`) | 0.425 (`sign_128`) | 0.556 (`sign_128`) | 0.652 (`sign_128`) |
| devices, c = 3: hull at the use of the plain sum | 0.290 | 0.434 | 0.561 | 0.663 |
| devices, c = 3: bound for any code | 0.472 | 0.699 | 0.827 | 0.893 |
| exact: plain sum | 0.609 | 0.782 | 0.861 | 0.897 |
| exact: best tested code | 0.609 (`sign_128`) | 0.786 (`both_32`) | 0.872 (`both_32`) | 0.915 (`both_32`) |
| exact: bound for any code | 0.614 | 0.797 | 0.884 | 0.926 |

| code, hermes1, t0 / 10^6 t0 | devices, c = 1 | devices, c = 3 | exact | weakest line, exact |
|---|---|---|---|---|
| `sum_16` | 0.080 / 0.322 | 0.266 / 0.627 | 0.609 / 0.897 | 0.608 / 0.896 |
| `subset_8` | 0.094 / 0.319 | 0.280 / 0.442 | 0.464 / 0.501 | 0.010 / 0.010 |
| `subset_4` | 0.107 / 0.231 | 0.219 / 0.250 | 0.257 / 0.257 | 0.010 / 0.010 |
| `subset_2` | 0.099 / 0.132 | 0.131 / 0.133 | 0.134 / 0.134 | 0.010 / 0.010 |
| `subset_1` | 0.068 / 0.072 | 0.072 / 0.072 | 0.072 / 0.072 | 0.010 / 0.010 |
| `linear_16` | 0.089 / 0.308 | 0.266 / 0.488 | 0.486 / 0.638 | 0.013 / 0.017 |
| `two_32` | 0.072 / 0.261 | 0.200 / 0.488 | 0.565 / 0.826 | 0.292 / 0.603 |
| `sign_128` | 0.078 / 0.320 | 0.262 / 0.652 | 0.609 / 0.897 | 0.608 / 0.896 |
| `random_128` | 0.081 / 0.314 | 0.261 / 0.595 | 0.571 / 0.833 | 0.130 / 0.299 |
| `row_16` | 0.080 / 0.322 | 0.266 / 0.626 | 0.609 / 0.897 | 0.608 / 0.895 |
| `both_32` | 0.079 / 0.319 | 0.262 / 0.643 | 0.604 / 0.915 | 0.598 / 0.909 |

- **Exact check values**: for the mean over the weights and an offset of 1, no choice of coefficients or direction can add more than 0.032 to the plain sum, if the coefficients do not know the weights. Sums over rows find what sums over columns find. Four check columns and four check rows together (`both_32`) come closest to the bound at the later ages, 0.017 above the plain sum at 10^6 t0 for hermes1.
- **Check values in devices**: the proven bound is 1.9 to 2.1 times (c = 1) and 1.4 to 1.8 times (c = 3) the detection of the plain sum for hermes1 (all models 1.5 to 2.7 and 1.1 to 1.9), so a better code is not excluded there. The best tested code reaches 0.53 to 0.73 of it for hermes1. The gain over the plain sum is at most 0.029 (hermes2 0.053, pcmlike 0.030, hermes1 with g_min = 0 0.058), and all codes stay below the hull at the use of the plain sum (closest 0.0004, `sign_128`, hermes2, last age). The plain sum uses 17 % of its check values at t0 and 28 % at 10^6 t0, the rest is lost to the errors of the checksum devices. Three times the scale raises this to 46 and 57 %, exact check values to 100 %. With exact check values the same sum finds 0.609 and 0.897 instead of 0.080 and 0.322: the error of the check values, not the choice of the code, limits the mean detection of the design.
- **Leaving weights out**: where the plain sum finds little, a code that covers a part of the columns has a higher mean and is blind for the others: `subset_4` finds 0.107 against 0.080 at t0 with check values in devices (c = 1), and nothing in 12 of 16 columns. Smaller offsets show the same for every kind of check value. At 0.25 the largest gain for hermes1 is 0.038 (`subset_4`, exact, 10^6 t0: 0.098 against 0.060).

| offset 0.5, hermes1, t0 / 10^6 t0 | devices, c = 1 | devices, c = 3 | exact |
|---|---|---|---|
| `sum_16` | 0.024 / 0.066 | 0.056 / 0.149 | 0.127 / 0.290 |
| `subset_8` | 0.025 / 0.078 | 0.065 / 0.178 | 0.155 / 0.309 |
| `subset_4` | 0.028 / 0.092 | 0.077 / 0.168 | 0.163 / 0.226 |
| `subset_2` | 0.031 / 0.089 | 0.079 / 0.115 | 0.121 / 0.130 |
| `subset_1` | 0.035 / 0.064 | 0.061 / 0.069 | 0.071 / 0.071 |
| `linear_16` | 0.025 / 0.075 | 0.062 / 0.167 | 0.144 / 0.296 |
| bound for any code | 0.052 / 0.173 | 0.132 / 0.297 | 0.169 / 0.327 |

- **The weakest weight** gains from codes that mix many columns. Offset at which the weakest of the 819 200 weights is found with 90 %, and the offset for a mean of 90 %:

| weakest weight / mean, hermes1 | devices, c = 1: t0 | 10^6 t0 | devices, c = 3: t0 | 10^6 t0 | exact: t0 | 10^6 t0 |
|---|---|---|---|---|---|---|
| `sum_16` | 6.39 / 3.62 | 4.19 / 2.00 | 3.12 / 2.18 | 2.99 / 1.49 | 1.70 / 1.37 | 1.46 / 1.00 |
| `row_16` | 6.49 / 3.62 | 4.34 / 2.01 | 3.11 / 2.18 | 3.01 / 1.49 | 1.73 / 1.37 | 1.55 / 1.00 |
| `sign_128` | 4.23 / 3.36 | 2.41 / 1.86 | 2.61 / 2.02 | 1.89 / 1.33 | 1.73 / 1.37 | 1.53 / 1.01 |
| `both_32` | 5.96 / 3.47 | 3.65 / 1.92 | 3.02 / 2.08 | 2.86 / 1.37 | 1.57 / 1.36 | 1.26 / 0.98 |

  With exact check values `sign_128` has no such advantage. It comes from the errors of the checksum devices, which depend on the stored value and differ from group to group; `sign_128` spreads every weight over eight check values. No tested code finds every weight at the offsets of the next table.
- **Offset that every device needs** for 90 % at least, whatever the code, exact check values, against the number of check values per weight:

| offset that every device needs for 90 % with exact check values, first / last age | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 | 1 |
|---|---|---|---|---|---|---|
| `hermes1` | 1.92 / 1.40 | 1.36 / 0.99 | 0.96 / 0.70 | 0.68 / 0.49 | 0.49 / 0.49 | 0.49 / 0.49 |
| `hermes2` | 1.26 / 0.98 | 0.89 / 0.69 | 0.63 / 0.49 | 0.44 / 0.35 | 0.31 / 0.34 | 0.30 / 0.34 |
| `pcmlike` | 1.02 / 0.89 | 0.72 / 0.63 | 0.51 / 0.44 | 0.36 / 0.31 | 0.25 / 0.26 | 0.23 / 0.26 |
| `hermes1_gmin0` | 1.78 / 1.33 | 1.26 / 0.94 | 0.89 / 0.66 | 0.63 / 0.49 | 0.48 / 0.49 | 0.48 / 0.49 |

  At one check value per 16 weights hermes1 needs at least 1.36 of the conductance range at t0 and 0.99 at 10^6 t0, hermes2 0.89 and 0.69, pcmlike 0.72 and 0.63.
- **Stuck devices** (exact check values, direction known, hermes1, t0 and 10^6 t0): for an offset of the mean size of the deviation, the bound gives 0.15 and 0.10 for the device that holds the weight and sticks at the low level (deviation 0.37 and 0.18), 0.31 and 0.75 at the high level (0.58 and 0.77), 0.65 and 0.95 for the other device of the pair at the high level (0.95 and 0.99), 0.01 and 0.02 at the low level (0.00 and 0.04). The spread that a stuck device loses would raise these values.
- **Normal law**: with devices drawn from their own laws the normal test gives 1.00 to 1.01 % false alarms at t0 and 1.05 to 1.23 % at 10^6 t0, and its detection of an offset of 1 lies within 0.001 of the normal value (hermes1, c = 3, five codes). This tests the normal test, not whether a better one exists for the true law.
