# E14.13 protocol: the faults that cost accuracy, with 32 test inferences and with a fixed width

Plan: `experiments/E14.13/E14_13_config.py`; code: `experiments/E14.13/E14_13_few_and_fixed.py`; independent check: `experiments/E14.13/independent/e1413_check.py`. Networks, chips, arrays, sites, inputs and windows are those of E14.8, E14.10 and E14.11 (ResNet-18, chips 8 to 23) and E18 (transformer, chips 0 to 7).

## Why
- E14.10 and E14.11 give the reports of the 184 and 225 harmful faults with widths from 256 test inferences. E17.15 found that 32 are enough for the false reports and for all faults alike; for the faults that cost accuracy this was not measured.
- They compare the band with a constant tolerance centred at zero, which differs from it in the centre and in the width. What the moving width adds to the moving centre was not separated.

## Definitions
- **Faults**: the 184 and 225 cases of `cases.csv` of E14.11 (more than 20 of 2000 further images lost at 10^4 t0) with the images they cost at t0, 10^4 and 10^6 t0. `at 1e4 t0`: all of them; `at this age`: those that lose more than 20 images at this age (none given at 10^2 t0).
- **Windows** of the group with the fault over the width of t0: records of E14.8 and E14.10 (10^4 t0) and E14.11 (other ages) on the tile of the chip; records of E18. 80 windows of 100 inferences, 8 runs of ten windows.
- **Number of test inferences** n = 256 or 32, the first n of the 256 of a renewal, at t0 and at the last renewal. Width of t0 of a group: root of half its mean square and half that of its tile. The mean squares for 32 come from the records of E17.15; on the tiles of the chips of the ResNet-18 the renewals are computed again with the draws of E14.8.
- **Rules** (centre; width in use over that of t0):
  - `law` (probe; variance law of the tile with all 768 stored inputs, as before), `law_few` (n = 32 only; the same law with the inputs of the 32 test inferences, at t0 and at the renewal);
  - `median` (probe; median over the groups of the tile of the growth of the root mean square of the n test inferences);
  - `fixed` (probe; 1); `constant` (zero; 1; n = 256 only).
- **Limits** per stage or kind of matrix from the development arrays at t0, set again for every n: `full` (0.5 % of the healthy windows above each of the two limits) and `quarter` (0.125 %). `equal`, for `fixed` only: one factor per stage or kind on the width with the limits `quarter`, so that the share of the healthy windows reported is that of `law`, `quarter`, with the same n at the same age. With x1, x2 the two sums over the width of t0 and L1, L2 the limits of the sample, the level of a window is max(x1 / L1, sqrt(x2 / L2)); the factor is the smallest level at which the cumulative weight of the healthy windows reaches 1 minus the share, and a window is reported above it. In every replicate share and factor are set again (a thousandth of a window is allowed for the rounding of the share). Here the windows of a stage or kind count alike, elsewhere its tiles; the two are the same, since all tiles of a stage or kind have the same number of groups.
- **Healthy windows**: arrays of E17.2 and E17.6 (61 tiles, 16 chips) and of E18 (84 tiles, 8 chips) at all four ages, with their mean squares in E17.15. Tiles alike within a stage or kind, these weighted by their group checks per image (`network`). At 10^4 t0 (ResNet-18, `law`, `quarter`) E14.10 found 0.40 % on the tiles of the chips, where these arrays have 0.42 %.
- **Intervals**: percentile, 95 %, 1000 replicates of the tiles within every stage or kind, limits set again: `SeedSequence([20261600, 11, network, 0])` development tiles, `[20261600, 11, network, 1]` the others; network 0 is the ResNet-18. A replicate in which no tile with a fault of the set is drawn is left out; if there are more than 5 %, no interval is given.

## Tables
- `coverage.csv`: share of the windows (100) or runs (1000) with a report, mean over the faults of the set, each alike; faults reported every time and in less than half; `loss_reported`, share of the lost images that falls on windows or runs with a report.
- `healthy.csv`: healthy windows and runs of ten windows reported, per stage or kind and `network`.
- `widths.csv`: width in use over that of t0 on the arrays with the healthy windows: mean, lowest, highest, and root mean square of the relative difference from `law`.

## Primary claims (faults `at 1e4 t0`, age 10^4 t0; Holm over the six)
- P1 (ResNet-18), P2 (transformer): `law`, `quarter`, runs of 1000 inferences, 32 test inferences minus 256.
- P3, P4: windows of 100, 256 test inferences: `law`, `quarter`, minus `fixed`, `equal`.
- P5, P6: windows of 100, 256 test inferences, `quarter` for both: `law` minus `fixed`.

## Checks
- R0: the mean squares of 256 test inferences and the factors of the law computed here equal the records; the reports of the single faults equal `cases.csv` of E14.10 and of E14.11; the shares with 256 equal `coverage.csv` of E14.11, those of the healthy windows `rates.csv` of E17.15 (256 and 32). R2: one tile computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.11: with 256 test inferences every value of `law`, `median` and `constant`. E17.15: with 32 instead of 256 the nine faults lose 0.030 (ResNet-18) and 0.014 (transformer) of their windows with `quarter`, all arrays alike.
- Smoke run (every fourth tile: 48 and 42 of the faults, 100 replicates, all ages and rules), so P1 to P6 are known on these: 32 minus 256 -0.008 (-0.034 to 0.000) and -0.012 (-0.038 to 0.010); `law` minus `fixed` with equal shares -0.002 (-0.009 to 0.003) and -0.014 (-0.045 to 0.006), with `quarter` for both +0.023 (0.011 to 0.037) and +0.181 (0.094 to 0.286). The width of the law falls with age, to 0.81 (ResNet-18) and 0.70 (transformer) of that of t0 at 10^4 t0. The claims were set before this run and were not changed after it.
- The faults were chosen by their loss at 10^4 t0; what holds for them need not hold for faults that are harmful only at another age.

## Record
- Pending.
