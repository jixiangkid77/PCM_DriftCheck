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
- Formal run `20261225_0300` (frozen at commit 1dc43da), 4142 s in one segment. Outputs in `results/E14.5/20261225_0300/`, log `logs/E14.5/E14.5_20261225_0300.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e145_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (Holm over six; p at most): P1 +0.693 (0.605 to 0.776), P2 +0.692 (0.603 to 0.774), P3 +0.831 (0.744 to 0.899), P4 +0.181 (0.081 to 0.280), each p 0.012. P5 -0.03 points (-0.43 to +0.44), p 0.88. P6 +0.227 (0.140 to 0.309), p 0.012.

| arrays reported by the time the fault has its full size (in brackets: arrays without a fault up to the same renewal) | `last` | `first` | `weights` | `first+weights` | `in_use` |
|---|---|---|---|---|---|
| `data_line`, 1 renewal | 1.00 (0.00) | 1.00 (0.02) | 1.00 (0.01) | 1.00 (0.03) | 0.78 (0.02) |
| 4 renewals | 0.92 (0.05) | 1.00 (0.08) | 1.00 (0.03) | 1.00 (0.10) | 0.20 (0.06) |
| 12 renewals | 0.30 (0.15) | 1.00 (0.17) | 1.00 (0.08) | 1.00 (0.23) | 0.23 (0.17) |
| `data_column`, 1 renewal | 0.69 (0.00) | 0.74 (0.02) | 1.00 (0.01) | 1.00 (0.03) | 0.24 (0.02) |
| 4 renewals | 0.30 (0.05) | 0.75 (0.08) | 1.00 (0.03) | 1.00 (0.10) | 0.14 (0.06) |
| 12 renewals | 0.15 (0.15) | 0.67 (0.17) | 1.00 (0.08) | 1.00 (0.23) | 0.18 (0.17) |
| `word_line`, 1 renewal | 0.64 (0.00) | 0.65 (0.02) | 0.24 (0.01) | 0.67 (0.03) | 0.02 (0.02) |
| 4 renewals | 0.08 (0.05) | 0.56 (0.08) | 0.22 (0.03) | 0.61 (0.10) | 0.06 (0.06) |
| 12 renewals | 0.16 (0.15) | 0.34 (0.17) | 0.13 (0.08) | 0.41 (0.23) | 0.20 (0.17) |
| `offset`, 1, 4, 12 renewals | 1.00 | 1.00 | 1.00 | 1.00 | 0.58, 0.70, 0.81 |

- **Reading**. The comparison with the renewal before misses a fault that grows: a data line or a column that fails over 12 renewals is reported as often as an array without a fault, or little more. The stored weights are a reference that no renewal moves: the column errors of the test inferences report both in every array, at half the size already in 0.97 and 0.91. They need the recomputation of the test inferences at a renewal, 256 inferences of the tile. The renewal of t0 as a reference finds the line as well and is the better of the two for a word line, which changes every column a little; that fault is still found in less than half of the arrays when it grows over 12 renewals.
- **Arrays without a fault** are reported at one renewal in 1.6 % (`last`), 3.5 % (`first`, 0.9 to 7.9), 1.0 % (`weights`) and 4.4 % (`first+weights`) with the tiles weighted by their layer; the means per stage are 1.0 to 1.9 %, 1.2 to 3.8 % and 1.1 to 2.4 %, so the limits taken from 64 arrays per development tile are exceeded somewhat more often on other tiles. Over 13 renewals 17, 18, 9 and 24 % of the arrays are reported at least once; every report costs a verification.
- **Renewal at another temperature**, arrays without a fault reported at 128 and 8192 t0: 20 K colder 30 and 25 % (`last`), 52 and 28 % (`first`), 41 and 25 % (`weights`); 20 K warmer 30 and 19 %, 9 and 2 %, 0 and 0 %; at steps of 10 K 3 to 5 %, 2 to 15 % and 0 to 10 %. An open data line is found in at least 0.97 of the arrays after every step. So a renewal after a large temperature step still tells an open line from a sound array only together with a verification.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
