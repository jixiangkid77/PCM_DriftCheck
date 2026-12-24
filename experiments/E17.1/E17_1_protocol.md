# E17.1 protocol: the window of the decision, 100 against 1000 inferences

Plan: `experiments/E17.1/E17_1_config.py`; code: `experiments/E17.1/E17_1_window.py`; independent check: `experiments/E17.1/independent/e171_check.py`. Tiles, chips, arrays, inputs, renewals (arm `timed`), statistics and fault sites are those of E17.

## Why
- The window of 100 inferences was fixed in E8.3 for faults that must be found at once. E12.2 found that an open line that stays is reported less often within 8000 inferences than by checks at regular intervals. A longer window averages over more inputs; the checker would hold a second pair of sums per group.

## Definitions
- **Decisions** on 1000 consecutive inferences of a group: `short`, one or more of its ten windows of 100; `long`, one window of 1000 with limits on the largest magnitude of the running sum and on the sum of squares; `both`, either of them.
- **Limits** per stage from new arrays on E17's development tiles (`SeedSequence([20261265, 1, 0, tile, chip])`), its 8 development chips at t0, 8 runs of 1000 consecutive positions of the development images: at most 1 % of the healthy groups reported per 1000 inferences by each decision, half of it for each of the two sums, and half of that again for each window in `both`.
- **Evaluation**: E17's 61 tiles x 8 chips and its read states and inputs, 8 x 1000 inferences per group, ages 1, 10^2, 10^4 t0; `none_const`, `p1_shrunk`, `dig_p1_shrunk`; the 34 fault classes of E14.2, present throughout. Healthy groups reported per stage and over the network (weighted by group checks per image); faults with the tiles weighted by the tiles of their layer; `nine`, the mean over the data line open and the eight converter bits.
- **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage, the limits set again in each.

## Primary claims (`p1_shrunk`, 10^4 t0, faults reported within 1000 inferences; Holm over the four)
- P1 data line open, P2 bit 5 stuck at 1, P3 `nine`: `long` minus `short`. P4 `nine`: `both` minus `short`.

## Checks
- R2: tile 0 computed again, every record equal. R3: the independent check rebuilds tile inputs of one development chip, every record of one development and two evaluation tiles on some chips, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E17's rates and detection per window of 100 on the same arrays. The smoke run on E17's smoke run (18 development tiles, 2 chips), 10^4 t0: `nine` 0.83 with `short`, 0.80 with `long`, 0.87 with `both`.

## Record
