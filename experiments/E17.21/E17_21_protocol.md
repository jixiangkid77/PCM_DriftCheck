# E17.21 protocol: healthy windows reported in the first and the last matrix, on more arrays

Plan: `experiments/E17.21/E17_21_config.py`; code: `experiments/E17.21/E17_21_first_and_last.py`, with the matrices, tiles and development arrays of E14.12; independent check: `experiments/E17.21/independent/e1721_check.py`.

## Why
- E14.12 measured the rate of healthy windows in the first and the last matrix of both networks on eight chips, 8 to 96 arrays, and E17.17 that of the first layer of the ResNet-18 on 40. The intervals reach from 0.2 to 4.3 % and from 1.0 to 6.5 %. All other rates come from more than 500 arrays. This experiment brings these matrices to the same size.

## Definitions
- **Matrices** and tiles of E14.12: 0 `conv1` (1 tile), 1 `linear` (4), 2 `patch_embed.proj` (12), 3 `head` (2), filled and grouped as there. No faults.
- **Sets of inputs**: stored inputs and 8 runs of 1000 inferences in use. Classifiers: what the chips 8 to 15 (ResNet-18) and 0 to 7 (transformer) give them at that age, with the positions of E14.12; at t0 and 10^4 t0 the codes stored by E14.12, at 10^6 t0 computed in the same way (read state 7 of the chip for the stored images, 8 for those in use) and kept in `partial/free_<network>_1_<chip>_2.npz`. `patch_embed.proj`: the sets of E14.12 for the chips 0 to 7. `conv1`: 64 sets with the numbers 1000 to 1063 in the place of the chip in the seeds of the positions (`[20261460, 4, c, 0]`, `[20261460, 7, c, 0]`). The first matrices see the images at every age. Their inputs are kept with 32 bits, as in E14.12.
- **Arrays**: all devices and read states are their own. `SeedSequence([20261521, 1, i, c, b, d])` devices, `[20261521, 2, i, c, b, d, k]` renewal and use (matrix i, set c, tile b, array d, age number k). Arrays per tile and set: 8, 16, 6, 32, so 512, 512, 576 and 512 arrays.
- Ages in use t0, 10^4 and 10^6 t0, renewal at half the age, centre, 256 test inferences and windows as in E14.12. Width of t0 from the 256 test inferences of t0.
- **Variance law** per tile as in E14.12 (`[20261590, 5, i, b]`), over the three ages.
- **Rules** `law`, `median`, `constant` and limits `full`, `quarter` of E14.12 with its development arrays: the limits of the sample are those of E14.12. The width recommended there is `median` for `conv1` and `law` for the other three.
- **Rate**: share of the windows of all groups of a matrix, arrays alike; `largest`: largest of the three ages, taken in every replicate.
- **Intervals**: percentile, 1000 replicates. Limits: clusters of the development arrays drawn again, the tiles of the first stage for `conv1` and the eight chips for the others (`[20261521, 11, i]`). Arrays: the sets of inputs drawn again, and within every drawn set its d-values, the same ones for all tiles (`[20261521, 12, i]`; one replicate after another, first its sets, then a table of sets x d-values).

- **Records** `m<i>_<set>.npz`: `healthy` (ages x centres, probe and zero, x arrays x groups x windows x 2), `ms` (ages x centres x arrays x groups), `law` (ages x tiles).

## Primary claims (limits `quarter`, recommended width, largest of the ages; Holm over the four)
- P1 to P4: healthy windows reported in `conv1`, `linear`, `patch_embed.proj` and `head`, minus 1 %.

## Checks
- R0: the classifier of the transformer on chip 0 computed with E14.12's function and seeds equals its record. R2: one set of inputs computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.12, `quarter`, recommended width, 10^4 t0: 1.25 % (0.23 to 4.30), 0.12 % (0.00 to 1.48), 0.08 % (0.02 to 0.34) and 3.15 % (1.04 to 6.53). E17.17, first layer: at most 1.23 % over nine ages (0.49 to 3.57).
- Smoke run (two sets, two arrays per tile and set): R0 and R2 pass.

## Record
- Formal run `20270102_1752` (frozen at commit ec6863e), one segment, 927 s. Outputs in `results/E17.21/20270102_1752/`, log `logs/E17.21/E17.21_20270102_1752.log`. The smoke run of the code and its check passed.
- R0: the classifier of the transformer on chip 0 equals the record of E14.12. R2 PASS. R4 PASS.
- R3 (`e1721_check.py`): PASS. Its first report (`independent_check_first.txt`) failed one item: 101 of 1 966 080 window sums of the first layer differed. In all of them a sum lies within 1e-5 steps of the edge between two codes. The inputs of this layer come from images and differ by one rounding of 32 bits between the two programs, and the check allowed 1e-9 steps. With the 1e-5 steps of the check of E14.12 none differs. No record and no table changed.

| P (`quarter`, largest of the ages, minus 1 %; Holm over the four) | estimate (points) | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 `conv1`, `median` | +0.31 | -0.32 to 2.43 | 0.412 |
| P2 `linear`, `law` | +1.95 | 0.60 to 4.45 | 0.008 |
| P3 `patch_embed.proj`, `law` | -0.79 | -0.91 to -0.44 | 0.008 |
| P4 `head`, `law` | +6.37 | 4.62 to 9.33 | 0.008 |

| healthy windows reported (%), `quarter` | t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|
| first layer, `median` | 1.31 (0.62 to 3.32) | 1.18 (0.57 to 3.11) | 0.68 (0.29 to 2.02) |
| first layer, `law` | 1.31 (0.62 to 3.32) | 1.62 (0.83 to 3.99) | 1.31 (0.64 to 3.39) |
| first layer, `constant` | 0.98 (0.50 to 3.34) | 0.31 (0.14 to 1.21) | 0.42 (0.17 to 1.39) |
| classifier, ResNet-18, `law` | 0.26 (0.01 to 0.88) | 2.35 (1.25 to 3.99) | 2.95 (1.44 to 5.45) |
| classifier, ResNet-18, `median` | 0.26 (0.01 to 0.88) | 1.01 (0.25 to 2.24) | 0.33 (0.03 to 1.10) |
| classifier, ResNet-18, `constant` | 0.61 (0.01 to 2.04) | 69.99 (64.22 to 75.96) | 89.64 (85.42 to 93.87) |
| patch embedding, `law` | 0.18 (0.06 to 0.47) | 0.21 (0.08 to 0.56) | 0.09 (0.03 to 0.31) |
| patch embedding, `median` | 0.18 (0.06 to 0.47) | 0.09 (0.03 to 0.31) | 0.04 (0.01 to 0.13) |
| patch embedding, `constant` | 0.16 (0.03 to 0.47) | 0.37 (0.07 to 0.91) | 0.58 (0.12 to 1.21) |
| classifier, transformer, `law` | 0.25 (0.13 to 0.53) | 2.04 (1.26 to 3.81) | 7.37 (5.62 to 10.33) |
| classifier, transformer, `median` | 0.25 (0.13 to 0.53) | 2.03 (1.29 to 3.84) | 7.63 (5.76 to 10.66) |
| classifier, transformer, `constant` | 0.26 (0.13 to 0.56) | 0.00 (0.00 to 0.00) | 0.04 (0.00 to 0.14) |

- **Both classifiers report more than 1 % of their healthy windows at late ages (P2, P4), the one of the ResNet-18 3.0 % and the one of the transformer 7.4 % at 10^6 t0.** E14.12 had 0.1 % and 3.1 % at 10^4 t0 on 32 and 16 arrays; here it is 2.3 % and 2.0 %.
- The first layer stays near 1 % with the median width: 1.31 % at its largest (0.68 to 3.43). P1 does not decide. With `law` it is 1.6 % at 10^4 t0, less than the 4.0 % of E14.12, and above the median at 10^4 and 10^6 t0.
- The patch embedding stays far below 1 % (P3).
- The classifiers have 4 of the 284 676 and 14 of the 210 542 group checks of an image, so the rates of the networks do not change.
- Calculation after the run (`E17_21_own_growth.py`, `own_growth.csv`): in the classifier of the ResNet-18 5 % of the groups raise 99 % of the reports at 10^6 t0, and their residual has grown 1.8 times as much as the law says. An array has one group there, so the median width is the growth of the group itself, and with it the rate is 1.0 % at 10^4 t0 and 0.3 % at 10^6 t0. In the transformer the groups with many reports have grown 1.2 times as much as the law says, and with their own growth as the width 5.2 % of the windows are still reported at 10^6 t0. The rest was not explained.
- A constant width fails in the classifier of the ResNet-18 (70 % at 10^4 t0, 90 % at 10^6 t0) and not in the other three.
