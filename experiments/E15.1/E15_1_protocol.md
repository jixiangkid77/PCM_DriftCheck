# E15.1 protocol: the spread of the statistic per group

Plan: `experiments/E15.1/E15_1_config.py`; code: `experiments/E15.1/E15_1_group_spread.py`; independent check: `experiments/E15.1/independent/e151_check.py`. Networks, images, device model, array builder, renewals, statistics, faults and window decision are those of E15.

## Why
- E15 divides the statistic of every group by one spread, measured on the test inferences of the whole array. The groups of an array differ in the offset that is left after the correction, more so when some cells did not converge or deviations are common to a column, and a common spread is then too small for the groups with the largest offsets. The same test inferences give a spread for every group at no further cost.

## Definitions
- **Spread** of group g at a renewal, from the mean square of the statistic over the 256 test inferences: `array`, the root of the average over the groups (E15's `meas`); `group`, the root of the mean square of the group; `shrunk`, the root of the average of the two mean squares.
- **Decision**: as `mr` in E15, the running sum of statistic / spread within a window of 100 inferences on either side and the sum of its square, each with a limit at 0.5 % of the windows.
- **Limits**: one pair per read treatment, offset estimate and spread, from the calibration inferences at t0 of the arrays of E15's set `dev` (same blocks, images and seeds).
- **Set `fresh`**: up to four tiles of every layer that neither E14 nor E15 used, where the layer has any, else E15's tiles; 8 new device draws; 1000 test images that no experiment used (positions 4000 to 4999 of E14's permutation). Arrays `SeedSequence([20261252, 1, block, draw])`, fault sites `SeedSequence([20261252, 3, 1, block, draw])`.
- Offset estimates `none`, `p1`, `p4` and `rows`, ages 1, 10^2, 10^4 and 10^6 t0 with renewals at t0 and at half the age, read noise `state` and `white`, 13 faults: as in E15.
- **Reported**: windows of healthy groups reported with the limits of t0 (`window_rate`), its largest value over the blocks, and the share of groups (of one array at one age) with more than 10 % of their windows reported; detection at a window rate of exactly 1 % (`power`) and with the limits of t0, per fault and averaged over the nine faults of E15.
- **Intervals**: BCa over the blocks, 2000 replicates, the matched limit found again in each.

## Primary claims (read noise `state`, t/t0 = 10^4; Holm over the four)
- P1: `window_rate` of `p1_shrunk` minus 1 %.
- P2 (the spread): mean detection over the nine faults, `p1_shrunk` minus `p1_array`.
- P3 (the probe): `p1_shrunk` minus `none_shrunk`. P4: `rows_shrunk` minus `p1_shrunk`.

## Checks
- R0: the limits of the spread `array` equal the limits of the running sum and of the sum of squares in E15's `limits.csv` (same arrays, same calibration inferences).
- R2: block 0 computed again from scratch, every record equal.
- R3: the independent check rebuilds the limits from all development arrays, a subset of the arrays of `fresh` with every decision, every estimate of the tables, and the intervals of a part of the rows and of the primary claims.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- Trials on 18 development blocks x 4 draws (single tiles of every layer, other seeds), made while E15 was running and before any of its results on `held` were read. At 10^4 t0, windows reported and mean detection over the nine faults with one probe: `array` 1.02 % and 0.575, `group` 0.74 % and 0.604, `shrunk` 0.87 % and 0.608; without a probe 0.82 % and 0.482, 0.51 % and 0.542, 0.54 % and 0.533; with learned rows 0.89 % and 0.765, 0.72 % and 0.728, 0.77 % and 0.771.
- With departures from the arrays of the limits (2 % compression, 1 % gain errors, 0.5 % of cells not converged, shared deviations, another device model, converter offsets and a temperature change together) the same trials gave 2.92 % for `p1_array` and 1.15 % for `p1_shrunk`. `shrunk` was chosen as the main rule for these two reasons. The departures are the subject of E16.

## Results
(after the run)
