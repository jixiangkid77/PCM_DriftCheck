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
