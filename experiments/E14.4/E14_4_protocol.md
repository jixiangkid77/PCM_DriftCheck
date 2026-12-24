# E14.4 protocol: faults that cost accuracy, with the check in the running network

Plan: `experiments/E14.4/E14_4_config.py`; code: `experiments/E14.4/E14_4_costly_faults.py`; independent check: `experiments/E14.4/independent/e144_check.py`. Chips, images, renewals (arm `timed`), arrays, statistics and limits are those of E17; the cases and their losses those of E14.1 and E14.3.

## Why
- Limits per stage (E17) move false reports out of the first stage and detection into the later ones. Twelve of the 13 single faults that cost more than one point of accuracy (E14.1) lie in the first stage, where one pair of limits is loose. What does the change do to the faults that matter?

## Definitions
- **Cases**: the 630 of E14.3, one fault (data line open, bits 7 to 4 of a data converter at 0 or 1) at E14.1's site in each of E14's 70 tiles, with the loss measured at t0 on 500 images.
- **Weights**: `loss`, images lost, negative values 0; `harmful`, cases above one point; `equal`.
- **Arrays**: E14's tiles on the 8 chips of E17's evaluation with new devices (`SeedSequence([20261262, 1, tile, chip])`), inputs of E17's evaluation images from those chips, at new positions. The tiles are those on which E17's limits were set, on other chips and images. Ages 1, 10^2, 10^4 t0.
- **Rules** and **limits**: `none_const`, `p1_shrunk`, `dig_p1_shrunk`; one pair (`pool`) and per stage (`stage`), from E17's `limits.csv`. Detection with these limits, no matched rate; the healthy windows of the first and last stage are given beside it.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage.

## Primary claims (weight `loss`, t/t0 = 10^4; Holm over the three)
- P1: limits per stage, `p1_shrunk` minus `none_const`. P2: `p1_shrunk`, limits per stage minus one pair. P3: limits per stage, `dig_p1_shrunk` minus `p1_shrunk`.

## Checks
- R2: tile 0 computed again, every record equal. R3: the independent check rebuilds tile inputs of one chip, every window statistic of two tiles on all chips, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- From E14.3's records, one factor per stage on E15.1's limits changes the detection weighted by the loss at 10^4 t0 from 0.742 to 0.704 for `p1_shrunk` and from 0.541 to 0.476 for `none_const`, both at 1 % of the healthy windows.
- A smoke run on E17's smoke run (10 tiles, 2 chips): weighted by the loss, limits per stage, 0.62 for `p1_shrunk`, 0.37 for `none_const` and 0.78 for `dig_p1_shrunk`; with one pair 0.59, 0.39 and 0.79.

## Record
- Formal run `20261225_0110` (frozen at commit fa8d572), 2089 s in one segment. Outputs in `results/E14.4/20261225_0110/`, log `logs/E14.4/E14.4_20261225_0110.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e144_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (weight `loss`, 10^4 t0; Holm over three): P1 `p1_shrunk` minus `none_const`, limits per stage, +0.159 (0.121 to 0.210), p 0.006. P2 `p1_shrunk`, limits per stage minus one pair, -0.010 (-0.028 to +0.014), p 0.44: no difference found. P3 `dig_p1_shrunk` minus `p1_shrunk`, limits per stage, +0.160 (0.138 to 0.181), p 0.006. (p values are at most the values given.)

| detection, limits per stage (one pair) | t0 | 10^2 t0 | 10^4 t0 |
|---|---|---|---|
| weighted by the loss, 287 cases: `none_const` | 0.580 (0.607) | 0.543 (0.570) | 0.546 (0.578) |
| `p1_shrunk` | 0.696 (0.701) | 0.711 (0.720) | 0.705 (0.715) |
| `dig_p1_shrunk` | 0.896 (0.906) | 0.892 (0.903) | 0.865 (0.870) |
| above one point, 13 cases: `none_const` | 0.682 (0.749) | 0.654 (0.704) | 0.669 (0.740) |
| `p1_shrunk` | 0.804 (0.879) | 0.780 (0.859) | 0.765 (0.823) |
| `dig_p1_shrunk` | 0.932 (0.981) | 0.947 (0.996) | 0.911 (0.966) |
| all 630 cases: `none_const` | 0.420 (0.387) | 0.392 (0.366) | 0.403 (0.377) |
| `p1_shrunk` | 0.547 (0.475) | 0.581 (0.513) | 0.582 (0.521) |
| `dig_p1_shrunk` | 0.851 (0.797) | 0.848 (0.797) | 0.810 (0.751) |

- Healthy windows reported by `p1_shrunk` in the first stage: 3.92, 3.46 and 2.77 % with one pair, 0.75, 0.51 and 0.53 % with limits per stage; in the last stage 0.03, 0.02 and 0.04 % against 0.84, 0.76 and 1.04 %. The tiles are those on which the limits were set, on other chips and images.
- So limits per stage remove most of the false reports of the first stage at 0.01 less detection weighted by the loss (0.06 to 0.08 for the 13 cases above one point), and find 0.06 to 0.07 more of all the faults. At t0 the advantage of `p1_shrunk` over `none_const` for faults weighted by their loss is 0.12, at 10^4 t0 0.16.
- Records (`records/*.npz`) and the inputs of the tiles (`partial/*.npz`) are not in the history; they are attached to the releases of this repository.
