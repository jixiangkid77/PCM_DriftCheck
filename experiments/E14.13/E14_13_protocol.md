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
- Formal run `20261230_2132` (frozen at commit d0a0784), one segment, 502 s. Outputs in `results/E14.13/20261230_2132/`, log `logs/E14.13/E14.13_20261230_2132.log`. The smoke run of the code and its check passed.
- R0: mean squares and factors of the law equal the records (4.4e-16), the reports of the single faults equal E14.10 and E14.11, 168 shares of `coverage.csv` of E14.11 to 5e-9 and 320 shares of healthy windows of E17.15 to 7e-10. R2 PASS. R4 PASS. R3 (`e1413_check.py`): PASS.

| P (faults harmful at 10^4 t0, at that age; Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, `law`, `quarter`, runs of 1000 inferences, 32 test inferences minus 256 | -0.005 | -0.022 to 0.003 | 0.45 |
| P2 transformer, the same | -0.012 | -0.024 to 0.003 | 0.45 |
| P3 ResNet-18, windows of 100, `law` minus `fixed` at equal shares | +0.016 | -0.002 to 0.047 | 0.37 |
| P4 transformer, the same | -0.012 | -0.025 to 0.005 | 0.42 |
| P5 ResNet-18, windows of 100, `quarter` for both, `law` minus `fixed` | +0.028 | 0.013 to 0.042 | 0.012 |
| P6 transformer, the same | +0.155 | 0.118 to 0.196 | 0.012 |

| 184 and 225 faults, runs of 1000 inferences with a report, t0; 10^2; 10^4; 10^6 t0 | ResNet-18 | transformer |
|---|---|---|
| `law`, 256 test inferences, `quarter` | 0.965; 0.980; 0.976; 0.969 | 0.871; 0.923; 0.942; 0.945 |
| `law`, 32 | 0.961; 0.974; 0.970; 0.959 | 0.859; 0.912; 0.930; 0.935 |
| `law_few` (inputs of the 32 only) | 0.961; 0.974; 0.969; 0.961 | 0.859; 0.913; 0.934; 0.935 |
| `median`, 32 | 0.961; 0.967; 0.966; 0.957 | 0.859; 0.899; 0.929; 0.940 |
| `fixed`, 32 | 0.961; 0.948; 0.949; 0.942 | 0.859; 0.844; 0.853; 0.852 |
| `fixed`, 256, `equal` | 0.965; 0.980; 0.968; 0.947 | 0.872; 0.929; 0.951; 0.946 |
| `constant`, 256 | 0.926; 0.910; 0.897; 0.904 | 0.869; 0.843; 0.848; 0.846 |
| harmful at the age, `law_few`, 32 | 1.000; ; 0.969; 0.973 | 0.962; ; 0.934; 0.949 |

| healthy windows reported (%), `quarter`, 10^4; 10^6 t0 | ResNet-18 | transformer |
|---|---|---|
| `law`, 256; `law`, 32; `law_few`, 32 | 0.42; 0.44; 0.45, at 10^6 t0 0.54; 0.52; 0.57 | 0.20; 0.18; 0.18, at 10^6 t0 0.36; 0.33; 0.34 |
| `fixed`, 256 | 0.14; 0.25 | 0.01; 0.01 |

- **32 test inferences are enough for the harmful faults as well.** Runs with a report fall by 0.005 and 0.012, which is not told from zero, windows by 0.013 and 0.012. The largest loss is at t0, 0.016 and 0.030 of the windows; there the transformer has 66 of 225 faults that are seen in less than half of the windows, 54 with 256. The variance law may take its inputs from the same 32: the widths differ by 1 to 4 % (root mean square) from those with all 768 stored inputs, and the shares by at most 0.004.
- **The moving width keeps the reports from falling; that it separates faults better is not shown.** At equal shares of healthy windows the difference from a width that stays at the one of t0 is not told from zero at 10^4 t0 (P3, P4). It grows with the age in the ResNet-18, 0.006, 0.016 and 0.030 from 10^2 to 10^6 t0, and stays between -0.005 and -0.012 in the transformer, both without an interval but at 10^4 t0. With the limits in use the fixed width reports fewer faults (P5, P6), since it is too large after t0: 0.14 and 0.01 % of the healthy windows at 10^4 t0 in place of 0.42 and 0.20 %. With the law this share rises from 0.26 and 0.14 % at t0 to 0.54 and 0.36 % at 10^6 t0. E12.10 has the same result at 10^4 t0 for the time until a fault is found.
- The lead over `constant` at 10^4 t0 is mostly that of the centre in the ResNet-18 (`fixed` 0.919 and `constant` 0.848 of the windows with 256 test inferences) and that of the width in the transformer (0.685 and 0.671). The limits are `quarter` for all three, at 0.42, 0.14 and 1.20 % of the healthy windows in the ResNet-18 and 0.20, 0.01 and 0.02 % in the transformer; there the lead of the width is that of P6 and is gone at equal shares (P4).
- Limits: the faults were chosen by their loss at 10^4 t0. A report is not verified here (E14.11). `equal` takes its factor from the healthy windows of the same age, which nobody has in use.
