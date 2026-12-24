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
- Formal run `20261225_0409` (frozen at commit 23f847d), 2439 s in one segment. Outputs in `results/E17.1/20261225_0409/`, log `logs/E17.1/E17.1_20261225_0409.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e171_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (`p1_shrunk`, 10^4 t0; Holm over four; p at most): P1 data line open +0.051 (0.015 to 0.110), p 0.016. P2 bit 5 stuck at 1 +0.141 (0.098 to 0.186), p 0.008. P3 `nine` +0.046 (0.031 to 0.067), p 0.008. P4 `nine`, `both` minus `short`, +0.024 (0.014 to 0.044), p 0.008.

| `p1_shrunk`, reported within 1000 inferences: `short`, `long`, `both` | t0 | 10^2 t0 | 10^4 t0 |
|---|---|---|---|
| healthy groups over the network (%) | 1.25, 1.23, 1.10 | 0.93, 0.97, 0.76 | 0.88, 0.73, 0.73 |
| `nine` | 0.650, 0.707, 0.678 | 0.689, 0.746, 0.718 | 0.700, 0.746, 0.723 |
| data line open | 0.700, 0.768, 0.736 | 0.584, 0.653, 0.602 | 0.481, 0.532, 0.505 |
| bit 5 at 1 | 0.447, 0.568, 0.492 | 0.521, 0.673, 0.607 | 0.602, 0.743, 0.679 |
| data column gives 0 | 0.182, 0.216, 0.189 | 0.187, 0.211, 0.184 | 0.134, 0.146, 0.138 |

- The longer window finds more of the faults of middle size, bit 5 most; on large faults (bits 7 and 6, the checksum line) and on small ones (one device, a shorted pair, offsets up to 4 steps, an open word line) the three decisions differ by at most 0.02. `none_const` gains 0.03 to 0.04 on `nine`, `dig_p1_shrunk` 0.04.
- Ten windows of 100 at 1 % per 1000 inferences have wider limits than those of E17, which allow about 1 % per 100. The window of 100 stays the rule, since it is the one that finds a fault within 100 inferences; a second pair of sums over 1000 inferences adds 0.02 to 0.08 for lasting faults of middle size without more healthy groups reported.
- Records (`records/*.npz`) and the inputs of the development tiles (`partial/*.npz`) are not in the history; they are attached to the releases of this repository.
