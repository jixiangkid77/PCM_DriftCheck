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
