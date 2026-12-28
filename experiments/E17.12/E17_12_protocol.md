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
- Formal run `20261229_0103` (frozen at commit d65e154), 900 s. Outputs in `results/E17.12/20261229_0103/`, log `logs/E17.12/E17.12_20261229_0103.log`. The smoke run of the code and its check passed.
- R2 PASS, R4 PASS. R3 (`e1712_check.py`): PASS.

| P (`law`) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 nine faults, same number of healthy reports per tile, 10^4 t0, 8 columns minus 16 | +0.133 | 0.115 to 0.154 | 0.008 |
| P2 32 columns minus 16 | −0.139 | −0.155 to −0.125 | 0.008 |
| P3 healthy windows, `full`, 10^6 t0, 8 minus 16 | +0.04 points | −0.30 to 0.40 | 0.97 |
| P4 32 minus 16 | +0.23 points | −0.21 to 0.81 | 0.67 |

| `law` | 8 columns | 16 columns | 32 columns |
|---|---|---|---|
| Checksum columns over data columns | 12.5 % | 6.25 % | 3.1 % |
| Healthy windows, `full`, t0 / 10^2 / 10^4 / 10^6 t0 (%) | 0.94 / 1.17 / 1.43 / 1.58 | 1.03 / 1.07 / 1.26 / 1.54 | 0.83 / 1.07 / 1.35 / 1.77 |
| Healthy windows, `quarter` (%) | 0.21 / 0.29 / 0.41 / 0.50 | 0.30 / 0.33 / 0.43 / 0.60 | 0.18 / 0.31 / 0.48 / 0.61 |
| Nine faults, `quarter` | 0.729 / 0.772 / 0.763 / 0.750 | 0.531 / 0.581 / 0.592 / 0.585 | 0.317 / 0.381 / 0.405 / 0.419 |
| Nine faults, 1 % of the healthy windows (`matched`) | 0.804 / 0.822 / 0.803 / 0.779 | 0.606 / 0.636 / 0.630 / 0.607 | 0.389 / 0.429 / 0.443 / 0.445 |
| Nine faults, same number of healthy reports per tile (`matched_tile`) | 0.767 / 0.785 / 0.763 / 0.736 | 0.606 / 0.636 / 0.630 / 0.607 | 0.429 / 0.475 / 0.490 / 0.492 |

| 10^4 t0, `law`, `matched_tile` | 8 columns | 16 columns | 32 columns |
|---|---|---|---|
| Data line open | 0.64 | 0.35 | 0.13 |
| Checksum device stuck | 0.45 | 0.65 | 0.80 |
| Converter bit 7 stuck at 0, at 1 | 1.00, 0.99 | 1.00, 0.98 | 0.98, 0.94 |
| Bit 6 stuck at 0, at 1 | 0.99, 0.96 | 0.97, 0.87 | 0.86, 0.68 |
| Bit 5 stuck at 0, at 1 | 0.89, 0.74 | 0.69, 0.50 | 0.44, 0.23 |

- **The false reports stay in the same range at every size.** From t0 to 10^6 t0 the healthy windows reported stay between 0.8 and 1.8 % with `full` and between 0.2 and 0.6 % with `quarter`. At 10^6 t0 no difference between the sizes is found (P3, P4), but one of up to 0.4 points for 8 columns and 0.8 for 32 is not excluded. With `quarter` the upper end of the interval stays below 1 % with 8 and 16 columns (0.89 and 0.87 % at 10^6 t0) and not with 32 (0.61, 0.44 to 1.03).
- **The size sets the detection at every age.** Halving the group adds 0.13 to `nine` at 10^4 t0 and doubles the checksum columns; doubling it takes 0.14 away and halves them. The steps are somewhat larger early (+0.16 and -0.18 at t0) than late (+0.13 and -0.12 at 10^6 t0), and larger at the same share per window (`matched`, +0.17 and -0.19 at 10^4 t0). The reported share of open data lines goes 0.64, 0.35, 0.13.
- Only the stuck device in the checksum column goes the other way, which fits that one row of that column stands for more data columns in a larger group.
- `median` gives the same picture (`nine` with `matched_tile` 0.763, 0.632, 0.496 at 10^4 t0).
- The rows for 16 columns agree with E17.6 on 976 arrays with other devices: at 10^4 t0 with `full` 1.26 against 1.42 % of the healthy windows and 0.655 against 0.660 for `nine`.
- Limits: the converters are the same for every size. A checksum column with a range fitted to its size would change the share of its rounding, not the noise of the group. The cost in area is counted in columns alone.
