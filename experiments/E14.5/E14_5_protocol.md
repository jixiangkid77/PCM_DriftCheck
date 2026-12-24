# E14.5 protocol: faults that grow over several renewals, and renewals after a temperature change

Plan: `experiments/E14.5/E14_5_config.py`; code: `experiments/E14.5/E14_5_renewals.py`; independent check: `experiments/E14.5/independent/e145_check.py`. Tiles, inputs, converters, probe and window limits are those of E17 (arm `timed`), the temperature model that of E16, the four comparisons those of E14.2.

## Why
- A renewal takes the present state of the array as its new reference. E14.2 showed that a fault that appears between two renewals leaves the residual at the next one but is found by comparing the two. All its faults were steps. A line that loses its contact over several renewals changes little from one to the next.
- E16 calls for a renewal after a temperature change of 10 K or more. Whether the comparison of renewals still works across such a step has not been tested.

## Definitions
- **Renewals** at the ages 2^0 to 2^13 t0. A renewal keeps, each scaled by its drift compensation: the probe residual P and the mean square of the statistic of every group, the codes of the data columns for the probe, the rms error of every column in the 256 test inferences against its recomputation from the stored weights, and the codes at the zero input.
- **Growing faults**, at E17's sites: none at the renewal of t0, then in equal steps to the full size after 1, 4 or 12 renewals: one polarity of a data column (`data_line`), a whole data column (`data_column`), one input (`word_line`), an offset of a data converter of 16 steps (`offset`).
- **Comparisons**, one decision per array and renewal: `last`, E14.2's four with the renewal before; `first`, the same four with the renewal of t0; `weights`, the largest column error over its value at the renewal of t0 (half its own mean square, half that of all columns of its kind); `first+weights`, both. A code of more than 4 steps at the zero input counts in all of them. `in_use`: the faulty group is reported in at least 10 % of the 80 windows before a renewal, with the last renewal's probe and spread and E17's limits per stage.
- **Limits** per stage from 64 new arrays on each of E17's development tiles, inputs of its development chips at t0: the 99.75 % quantiles for each of the four, 99 % for `weights`, so that at most 1 % of the healthy arrays pass at one renewal. `last` has one limit for all renewals, the others one per renewal.
- **Evaluation**: E17's 61 tiles, 8 new arrays each (`SeedSequence([20261264, 1, 1, tile, chip])`), inputs of E17's evaluation chip at the nearest of its ages. The read states are the same for every fault. **Found**: reported at one renewal or more up to the one with half the size, the full size, or the last. Tiles are weighted by the tiles of their layer.
- **Temperature**: the renewals at 128 and 8192 t0 are repeated at the same age 20 and 10 K below and above, without a fault and with an open data line, and compared with the one at the old temperature and with that of t0.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (Holm over the six)
- Growth over 12 renewals, found by the last: P1 `data_line`, `weights` minus `last`; P2 `data_line`, `first` minus `last`; P3 `data_column`, `weights` minus `last`; P4 `word_line`, `first` minus `last`.
- P5: healthy arrays reported at one renewal, `weights`, minus 1 %. P6: healthy arrays reported at 8192 t0, `last`, 20 K colder minus at the old temperature.

## Checks
- R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the comparisons of some development arrays and of two arrays under every fault and temperature with their windows in use, the limits and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- A trial on 18 of the development tiles (24 arrays each for the limits, 2 others for the faults; unweighted): a data line that opens over 12 renewals is found by the last renewal in 0.25 of the arrays with `last`, 1.00 with `first` and with `weights`; without a fault 0.22, 0.19 and 0.08 of the arrays are reported at least once. A data column over 12 renewals: 0.25, 0.64, 0.92; a word line: 0.14, 0.50, 0.11. After a step of -20 K 0.31 and 0.42 (`last`), 0.67 and 0.47 (`first`), 0.42 and 0.19 (`weights`) of the healthy arrays are reported, at steps of 10 K at most 0.14. The comparisons `first` and `weights` were defined before this trial, `first+weights` after it.

## Record
