# E17.9 protocol: the comparisons in the running network that had 488 arrays, on 976

Plan: `experiments/E17.9/E17_9_config.py`; code: `experiments/E17.9/E17_9_more_arrays.py`, which calls the jobs and tables of the experiments below; independent check: `experiments/E17.9/independent/e179_check.py`. Development arrays, limits and inputs are those of E17, E17.2 and E17.6.

## Why
- The rates of the band rest on 976 arrays (61 tiles on the chips 8 to 23, E17.6). Several comparisons with it rest on one half of them, 488. This experiment runs the missing chips, so that every comparison has at least as many arrays as the rates, and asks whether any conclusion changes.

## Parts
| part | experiment | what it compares | arrays before | now |
|---|---|---|---|---|
| `online` | E17.4 | exact equality, a constant tolerance, widths estimated in use, the band | chips 8 to 15 | chips 8 to 23 |
| `renewal` | E17.3 | 34 faults after the last renewal or before it, width of the law or of the group | chips 8 to 15 | chips 8 to 23 |
| `median` | E17.7 | the same with the median of the groups of the tile, without the changed conditions | chips 8 to 15 for the faults | chips 8 to 23 |
| `shared` | E17.8 | a converter that serves several groups, without the changed conditions | chips 8 to 15 | chips 8 to 23 |
| `centre` | E17 | what is subtracted from the residual: nothing, one probe read, all rows, the stored digital copy | chips 0 to 7 | chips 8 to 23 |
| `noise` | E16.4 | the part of the read noise that is new in every input | chips 0 to 7 | chips 0 to 15 |
| `reads` | E14.6 | one read of every row at a renewal, with the rows and the weights compared | chips 0 to 7 | chips 0 to 15 |
| `conditions` | E17.8 | the comparison of the median with the law at a renewal under changed conditions, tiles without a fault | chips 0 to 3 | chips 4 to 12 (E16.5, 549 arrays) |

- Faults, sites, read states, windows, limits, factors and averages are those of the experiment in the second column. New arrays take the draws that the experiment has for their chip number, so the chips of the earlier run keep their records: for `online`, `renewal` and `shared` they are read from the earlier run and joined with the new ones, for the other parts all chips are computed again.
- `centre`: rules `none_shrunk`, `p1_shrunk`, `rows_shrunk` and `dig_p1_shrunk` of E17 in its arm `timed`, width measured by the group at the last renewal, windows of 100 inferences with two sums. E17's third limit, on one inference, is left out. `matched`: one factor per stage on both limits so that 1 % of the healthy windows are reported.
- `shared`: the values that E17.8 took from the renewals of the chips 16 to 23 (`cap`, `typical`, `most`) come from the chips 0 to 7 of E17 here, since the chips 16 to 23 are now evaluated (`shared/references.csv`).
- `noise`: the factor of the law for the chips 8 to 15 is that of E17.2.
- `conditions`: read from the records of E16.5 (31 conditions, four ages, centre at the probe). A tile is reported if the median over its groups of the growth of the spread exceeds `cap` of E17.8 times the law; tiles weighted by the tiles of their layer. The law of E16.5 has 256 modelled arrays, that of E17.8 16.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage. `online`, `renewal`, `median`, `shared` and `centre` with this seed (`SeedSequence([20261363, 11, ..])`, the last number as in the experiment; `conditions` 2); `noise` and `reads` keep the seeds of theirs.
- `summary.csv` puts the earlier value beside the new one: rates and faults of `online`, the nine faults of `renewal`, `median` and `centre`, stuck bits at 1 % and healthy windows of `shared`, rates and the nine faults of `noise`, and the arrays that the comparison of rows and weights reports in `reads`. The folders of the parts hold every table of the experiment. `claims.csv`: the primary claims.

## Primary claims
- No new ones. The primary claims of E17.4 (five), E17.3 (five), E17.7 (P1 to P3), E17.8 (five), E16.4 (two) and E14.6 (six) are tested again, Holm within an experiment as there (E17.7: over the three that are repeated). `claims.csv` gives for each the estimate on all arrays, the earlier one, and the one on the new chips alone (16 to 23, for `noise` and `reads` 8 to 15).
- The chips of the earlier runs are among those of the new one (not in `centre`), so an earlier value inside the new interval is expected. The new chips alone are the independent repetition. P3 of E17.7 had all 976 arrays before. No claim is tested on `centre` and `conditions`; their tables give the values with intervals.
- `same_side_as_before`, `same_side_on_the_new_chips`: the two intervals lie on the same side of zero, or both contain it. A claim whose interval ended at zero before and now excludes it, with an estimate inside the earlier interval, is resolved and not contradicted.

## Checks
- R0: on tile 0 the windows of `centre` at zero and at the probe equal the records of E17.2 and E17.6 once the width measured at the renewal is replaced by that of t0; `noise` and `reads` on the chips 0 to 7 equal the records of E16.4 and E14.6 (runs in the configuration). R2: tile 0 of `online`, `renewal`, `shared`, `centre` and `noise` computed again, every record equal. R3: the independent check rebuilds records of new chips in every part and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- The tables of the earlier experiments, and those of E16.5 from which `conditions` is computed. Smoke runs with one new chip (549 arrays, 100 replicates): 595 numbers with an earlier value, the largest difference 0.017, no earlier value outside the new interval. P6 of E14.6, whose interval ended at zero, then excluded it.

## Record
- Formal run `20261229_0121` (frozen at commit 195d251), 3165 s. Outputs in `results/E17.9/20261229_0121/`, log `logs/E17.9/E17.9_20261229_0121.log`. The smoke run of the code and its check passed.
- R0 PASS (`centre` on tile 0 against E17.2 and E17.6, `noise` against E16.4, `reads` against E14.6). R2 PASS. R4 PASS. R3 (`e179_check.py`): PASS after the same amendment as in E17.8. The code of E17 ends the window sums at 6e4, which the check did for `shared` and not for `renewal`; its first report (`independent_check_first.txt`) has 50 of 1 028 160 windows of one tile with bit 9 of the checksum converter at 1 and no other difference. These windows are thousands of times over their limit, so no table is touched.
- **No conclusion changes in the parts with claims.** Of the 26 claims, 25 have an interval on the same side of zero as before, on all chips and on the new chips alone. The other is P6 of E14.6 (an open word line with noise in the converters minus without, rows compared): its interval ended at zero before and now lies below it, -0.0013 (-0.0027 to -0.0002).
- Of the 595 values in `summary.csv` with an earlier one, 593 have it inside their new interval. The two others are single bits of the input converter that the comparison of the weights hardly ever reports (`reads`, 0.021 against 0.008 and 0.026 against 0.012 of the arrays). Largest difference 0.036 (`reads`), 0.014 elsewhere. Half of the arrays are the same as before in every part but `centre`, so this is expected; the claims on the new chips alone are the repetition.

| claim (`law`, 10^4 t0 where no age is given) | 976 arrays | 488 arrays | new chips alone |
|---|---|---|---|
| E17.4 P1 nine faults late, band minus width estimated in use per group | +0.350 (0.332 to 0.370) | +0.355 | +0.344 (0.324 to 0.364) |
| E17.4 P4 the same, minus one estimate per tile | +0.042 (0.037 to 0.047) | +0.042 | +0.042 (0.036 to 0.047) |
| E17.4 P5 healthy windows, band minus estimate per group, points | +0.39 (0.09 to 0.81) | +0.37 | +0.42 (0.12 to 0.81) |
| E17.3 P1 fault before the renewal, width of the law minus measured | +0.278 (0.259 to 0.296) | +0.280 | +0.276 (0.258 to 0.292) |
| E17.3 P4 data line open, before minus after the renewal | -0.367 (-0.430 to -0.311) | -0.366 | -0.368 (-0.428 to -0.308) |
| E17.3 P5 nine faults, the same | -0.070 (-0.079 to -0.063) | -0.072 | -0.069 (-0.077 to -0.061) |
| E17.7 P1 fault before the renewal, median minus law | -0.013 (-0.017 to -0.010) | -0.012 | -0.013 (-0.017 to -0.010) |
| E17.7 P2 median minus measured | +0.265 (0.246 to 0.284) | +0.268 | +0.262 (0.244 to 0.281) |
| E17.8 P1 shared converter, one column of every group, law minus median | +0.471 (0.455 to 0.489) | +0.466 | +0.474 (0.456 to 0.495) |
| E17.8 P2 all data columns | +0.243 (0.194 to 0.306) | +0.240 | +0.245 (0.194 to 0.312) |
| E17.8 P3 all checksum columns | +0.807 (0.777 to 0.835) | +0.804 | +0.810 (0.781 to 0.838) |
| E16.4 P1 healthy windows, all of the noise new in every input minus none, points | -0.76 (-0.96 to -0.58) | -0.67 | -0.86 (-1.15 to -0.63) |
| E16.4 P2 nine faults, the same | -0.009 (-0.012 to -0.005) | -0.006 | -0.012 (-0.017 to -0.005) |
| E14.6 P1 word line open, rows minus weights | +0.989 (0.981 to 0.995) | +0.993 | +0.986 (0.976 to 0.994) |

`claims.csv` has all 26.

| online, 976 arrays | healthy windows reported (%), t0 / 10^2 / 10^4 / 10^6 t0 | nine faults, 1 % of the healthy windows, 10^4 t0, first 500 inferences; from 4000 on |
|---|---|---|
| `constant` | 0.94 / 0.93 / 3.07 / 5.59 | 0.44; 0.44 |
| `band` | 1.00 / 1.22 / 1.42 / 1.62 | 0.64; 0.64 |
| `online_zero` | 0.76 / 0.98 / 1.42 / 1.94 | 0.52; 0.06 |
| `online_group` | 0.78 / 1.00 / 1.03 / 1.13 | 0.64; 0.29 |
| `online_group_64` | 0.66 / 0.83 / 0.88 / 0.99 | 0.35; 0.25 |
| `online_tile` | 0.82 / 1.09 / 1.29 / 1.47 | 0.65; 0.60 |

- Exact equality reports 67.8, 63.2, 64.1 and 65.5 % of the inferences of the sound groups at the four ages, and 80.3, 77.7, 77.2 and 77.4 % of those of the group with one of the nine faults.

| `centre`, chips 8 to 23, 10^4 t0 | healthy windows reported with the limits of t0 (%) | nine faults at 1 % of the healthy windows | on chips 0 to 7 (E17) |
|---|---|---|---|
| nothing subtracted | 1.35 (1.08 to 1.87) | 0.531 (0.510 to 0.555) | not in E17's tables at this window |
| one probe read | 0.89 (0.67 to 1.33) | 0.654 (0.636 to 0.675) | 0.653 |
| every row read | 0.57 (0.38 to 0.95) | 0.789 (0.767 to 0.816) | 0.800 |
| stored digital copy of the weights and one probe read | 1.32 (0.95 to 2.01) | 0.857 (0.833 to 0.883) | 0.862 |

- The comparison of the centres of E17 repeats on 16 other chips with the same order at every age. With the limits of t0 the stored digital copy reports 2.1 % at 10^2 t0. The values are those with the width measured by the group at the renewal, not those of the band with the width of the law.

| `conditions`, median more than `cap` times the law, tiles without a fault | 10^2 t0 | 10^4 t0 | 10^6 t0 | on chips 0 to 3 at 10^4 t0 (E17.8) |
|---|---|---|---|---|
| unchanged devices and converters | 0.009 | 0.010 (0.001 to 0.025) | 0.009 | 0.001 |
| `hermes2` | 0.054 | 0.318 | 0.626 | 0.298 |
| `pcmlike` | 0.328 | 0.541 | 0.509 | 0.609 |
| `cold_20_renewed` | 0.252 | 0.500 | 0.546 | 0.473 |
| `warm_20_renewed` (0.950 at t0) | 0.642 | 0.103 | 0.051 | 0.074 |
| `noise_1` | 0.175 | 0.377 | 0.399 | 0.375 |
| `shared` | 0.034 | 0.105 | 0.080 | 0.060 |
| `offset_05` | 0.055 | 0.093 | 0.082 | 0.065 |
| `offset_noise` | 0.075 | 0.129 | 0.181 | 0.206 |

- Under changed conditions the comparison at the renewal reports up to 95 % of the sound tiles, as in E17.8, and it does so on 549 other arrays and at 10^6 t0 as well. It says that the law no longer describes the tile, not that the tile has a fault. In 18 of the 31 conditions it reports at most 5 % of the tiles at every age.
- `conditions` is not among the 595 values. Of its 93 values with an earlier one (chips 0 to 3), 11 lie outside the new interval, among them `shared` (0.105 against 0.060) and `offset_noise` (0.129 against 0.206) at 10^4 t0. All its arrays are new, the intervals cover tiles and not chips, and the law has 256 modelled arrays instead of 16. Without a change 1.0 % of the tiles are reported (0.1 to 2.5), against 0.1 % on the chips 0 to 3 and 0.7 to 2.2 % on the chips 8 to 15 in E17.8. Which conditions are reported often and which hardly is the same as there.
- Limits: the parts keep the ranges of their experiments (one network, `hermes1` where no other device is named). `noise` and `reads` have 16 chips of which eight are new, `conditions` nine, all new.
