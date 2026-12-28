# E17.12 protocol: how many data columns one checksum column serves

Plan: `experiments/E17.12/E17_12_config.py`; code: `experiments/E17.12/E17_12_group_size.py`; independent check: `experiments/E17.12/independent/e1712_check.py`. Tiles, stored values and input codes are those of E17, E17.2 (chips 8 to 15) and E17.6 (chip 16). The arrays are simulated anew.

## Why
- One checksum column serves 16 data columns in all experiments with the network. The number is the main choice between cost and detection: the checksum column is 1/m of the data columns, and the residual collects the rounding, the noise and the drift of m of them. E3.1 and E10 looked at other sizes on arrays with drawn weights, with other rules. Here they are compared in the running network, with the rule and the limits of the band set anew for every size.

## Definitions
- **Group size** m = 8, 16, 32: a tile of 64 (first stage) or 128 columns has 8, 4, 2 or 16, 8, 4 groups. The checksum value of a row is the sum over the group divided by m, as in E17. Converters: 8 bits for the data columns, 10 bits with a quarter of the step for the checksum column, for every m; its rounding is then 1/3, 1/2 and 2/3 of the rounding variance with 8, 16 and 32 columns. Rows, devices (`hermes1`), renewal at half the age, correlation 0.65 between the probe and the test inferences, windows of 100 inferences and the 13 faults are those of E17.2.
- **Draws** for every size of their own: devices `SeedSequence([20261375, 1, m, kind, tile, chip])`, kind 0 for development and 1 for use; reads `[.., 2, m, kind, tile, chip, age]`; law `[.., 5, m, tile]`, 16 modelled arrays. Sites: `sites` of E14.2 with the seeds of E15.1 and E14.2 set to 20261378.
- **Limits** per size and stage from the healthy windows of 70 development tiles on eight chips at t0: `full`, 0.5 % above each of the two limits; `quarter`, 0.125 %. **Width** `law` or `median` as in E17.7. `matched`: one factor per stage on the width, so that 1 % of the healthy windows are reported with the limits `full` at that size, width and age (the limit of the running sum takes the factor, that of the sum of squares its square). In a replicate the factor is set again on the limits of the sample. `matched_tile`: the same with 0.5, 1 and 2 % of the healthy windows for 8, 16 and 32 columns. A healthy window is one of a group, and a tile has twice as many groups with 8 columns and half as many with 32, so these shares give the same number of healthy reports per tile and image. With 32 columns the median of `median` is taken over two groups in the first stage, which is their mean, and over four in the others.
- **Averages**: healthy windows, tiles alike within a stage and stages weighted by their group checks per image (the weights are those for m = 16; the ratio between the stages is the same for every m). Faults, group with the fault, tiles weighted by the tiles of their layer.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage with the limits set again (`SeedSequence([20261375, 11, 0])` and `[20261375, 11, 1]`), the same draws for every size.

## Primary claims (`law`; Holm over the four)
- P1, P2: `nine`, `matched_tile`, 10^4 t0, 8 and 32 columns, each minus 16.
- P3, P4: healthy windows reported over the network with the limits `full` at 10^6 t0, 8 and 32 columns, each minus 16. The question is whether the band keeps its rate at every size.

## Checks
- R2: one tile computed again, every record equal. R3: the independent check rebuilds arrays of every size with and without a fault, the law and every table with its intervals. R4: the input files are unchanged at the end of the run. The rows for 16 columns can be compared with E17.6, which has other devices.

## Known before the run
- Smoke run (chip 8, two development chips, t0 and 10^4 t0): `nine` at 1 % of the healthy windows and 10^4 t0 0.83, 0.63 and 0.43 with 8, 16 and 32 columns; healthy windows reported with the limits `full` 1.1 %, 1.4 % and 2.5 %, where limits from two chips are uncertain. P1 and P2 were moved from `matched` to `matched_tile` after it, which puts 8 columns at the smaller and 32 at the larger share.

## Record
