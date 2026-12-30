# E17.17 protocol: the recommended setting as a whole, on chips and images that no earlier run used

Plan: `experiments/E17.17/E17_17_config.py`; code: `experiments/E17.17/E17_17_whole_setting.py`; independent check: `experiments/E17.17/independent/e1717_check.py`.

## Why
- Every part of the setting was tested alone, with the others as they were before: a quarter of the share (E16.5, E17.13), the ages between two renewals (E17.14), 32 test inferences and the comparison with known products (E17.15), tiles that are not full and the median for the first layer (E17.16). 32 test inferences were never used just after a renewal, on tiles that are not full or in the first layer, and the variance law always took all 768 stored inputs of a renewal.
- The quarter, the number of test inferences, the median for the first layer and the comparison with the products were chosen after results on the chips 4 to 23 and 0 to 7 had been seen. Here the setting is fixed first, and chips, images and positions are new. The tiles are new where a matrix has enough of them: 44 of the 70 full tiles of the ResNet-18, and those of `fc1` and `fc2` in the transformer. All full tiles of the first stage are among the development tiles, so the limits there come from other devices of the same weights; so do those of `proj`, and `qkv` has the tiles of E18.

## Definitions
- **Networks, devices, converters, windows, faults, reads**: those of E17.14 and E17.16. Read states 1 + 2i at the i-th renewal and 2 + 2i in use, the same at the three positions.
- **Chips**: ResNet-18 24 to 31, transformer 8 to 15 (devices of the network from the seeds of E17 and E18, `[.., 9, 1, chip]`). For the first layer of the ResNet-18 also the chips 32 to 63: its inputs are the images, so no pass through a chip is needed (R1).
- **Images**: ResNet-18, those from position 9628 on of the permutation of E17: the first 128 stored for the renewals, the other 244 in use. In the last stage 244 images have 3904 positions for the 8000 inferences of a tile, so windows share inputs. Transformer, positions 3384 to 3511 and 3512 to 4011 of the permutation of E18.
- **Tiles**: full tiles, four per matrix of the ResNet-18 (fewer if it has fewer) and two per matrix of the transformer, drawn with `SeedSequence([20261470, 0, matrix])` from those that neither the development arrays nor the earlier evaluation had; if fewer are left, from those that the development arrays did not have, else from all: with the tiles that are left in the order of rows, then columns, the first k of a permutation, sorted. The matrices are counted in the order of the network without the first layer and the classifier. All tiles that are not full as in E17.16; in the transformer one of every shape of every matrix, `integers(n)` of the n of that shape in the order of rows, then columns. Full tiles come first in the list, then those that are not full, by matrix, in the transformer 128 x 64, 64 x 128, 64 x 64; the place in this list is the number of a tile in the seeds. The classifiers and the patch embedding are left out.
- **Arrays** as in E17.16, seeds with 20261470: arrays 1, noise of renewals and use 2, sites 3 (transformer: seed 20261471), stored positions 4, laws 5, design positions 6, positions in use 7.
- **Renewals** at 1, 5 x 10^3 and 5 x 10^5 t0, the next one at twice the age. **Positions** 1.0, 1.5 and 2.0 times the age of the last renewal; nine ages from t0 to 10^6 t0.
- **Policies**. `recommended`: centre of the probe; width of a group from the first 32 test inferences of the renewal at t0, times the growth of the variance law, taken once at a renewal for the end of the interval: the root of the variance at twice the age of the renewal, from the inputs of its 32 test inferences only, over the variance at t0 from the inputs of the 32 test inferences of the renewal at t0; in the first layer times the median growth of its groups. `median`: the median growth in every tile, from the 32 test inferences of t0 and of the last renewal. `fixed`: centre of the probe, width of t0 from 32 test inferences. `constant`: centre zero, width of t0 from 256 test inferences, as in the experiments before.
  The width of t0 is the root of the mean of the mean square of the group and that of its array.
- **Limits** from the development arrays of E17 and E18 at t0 for the part (stage, or kind of matrix; the first layer has those of the first stage), over widths from the same number of test inferences: `quarter`, 0.125 % of their healthy windows above the running sum and 0.125 % above the sum of squares; `full`, 0.5 % each. With a third limit on the largest single inference of a window: 0.025 and 0.1 %. `matched`: the two limits `full` times one factor (squared for the sum of squares) per part and age, so that 1 % of the healthy windows of the part are reported, its tiles weighted by the group checks they stand for (smallest level of a window at which the summed weight reaches 99 %; 10^-9 of the sum is allowed for rounding).
- **Rates** (`rates.csv`, `chips.csv`): share of the healthy windows of 100 inferences above a limit. Mean over chips and tiles of a part and shape, then over the shapes and parts with their group checks per image. `full`: full tiles only, the parts then with the group checks of their full tiles (E17.16 took all checks of a part); `all`: every tile.
- **Detection** (`detection.csv`, `nine.csv`): windows of one group with a fault that comes after the last renewal, nine faults (open data line, converter bits 7 to 4 stuck at 0 and at 1), mean over the tiles, each with the number of tiles of its matrix and shape over the number measured; `nine` is their mean.
- **Comparison of the test inferences with their products** (`check.csv`): that of E17.15 with 32 test inferences, for the fault present at the renewal; the tolerance leaves 0.1 % of the healthy groups of the development arrays of the part at t0. `healthy` with the group checks as weights, the 13 faults of E17.15 and `nine` with those of the detection, `not full` over the tiles that are not full alike.
- `kept.csv`: largest rate of the network (`all`) over the nine ages, taken in every replicate, and what it is (`largest_is`; `kept`: upper end of the interval at most 1 %; `exceeded`: lower end above 1 %; else `open`). `first_layer.csv`: the first layer on its 40 chips.
- **Records** (`records/<network>_<chip>_<renewal>.npz`, per tile): `healthy` (positions, windows, groups, three statistics) and `faulty` (positions, windows, faults, three statistics) with the centre of the probe, `zero` and `faulty_zero` with the centre zero (two statistics), all over the width of the same renewal, not yet over that in use; `ms`, `ms_zero` mean squares of the 32 and 256 test inferences; `level`, `level_f` errors of the columns; `law`, `law_t0` variances of the law for the end of the interval and for t0, each from the inputs of the 32 test inferences and from all 768; `right`, images classified right at the three positions. The 32 test inferences are the first of the 256 that follow the 512 other stored ones.
- **Intervals**: percentile, 1000 replicates. Development tiles within every part with the limits set again (`SeedSequence([20261470, 11, network, 0])`), tiles in use within every part and shape (`.., 1]`), chips (`.., 2]`), the chips of the first layer (`.., 3]`). So they cover the draw of tiles and of chips.

## Primary claims (limits `quarter` with two sums; Holm over the eight)
- P1 (ResNet-18), P2 (transformer): largest rate of healthy windows of the network over the nine ages with `recommended`, minus 1 %.
- P3, P4: `nine`, `matched`, 10^4 t0, `recommended` minus `constant`.
- P5, P6: `nine` present at the renewal at 5 x 10^3 t0 and found by the comparison of its 32 test inferences, minus 0.9.
- P7: as P1 with `constant` in the ResNet-18.
- P8: largest rate of the first layer over the nine ages with `recommended` (there the median width), 40 chips, minus 1 %.

## Checks
- R1: the inputs of the first layer with and without a pass through a chip are equal. R2: a further chip of the first layer and a chip of the transformer computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- With one part changed at a time the largest rates were 0.60 % (0.42 to 0.95) in the ResNet-18 and 0.34 % (0.22 to 0.63) in the transformer (E17.14, E17.16), those of the first layer with the median 0.35 to 0.92 % on 16 chips. `nine` at 10^4 t0 with `quarter` was 0.56 and 0.33 with 32 test inferences on full tiles (E17.15), and the comparison found 0.99 of it.
- `constant` with `quarter` reported 0.23, 0.26, 1.20 and 2.61 % in the ResNet-18 and at most 0.16 % in the transformer at the ends of the intervals (E17.13).
- Smoke run (one chip per network, three of the first layer, the renewals at 1 and 5 x 10^3 t0, two blocks of the transformer): the code runs, R1, R2 and R4 hold; its rates say nothing about the networks.

## Record
- Formal run `20261230_2024` (frozen at commit 085a0f9), one segment, 2650 s: 77 tiles of the ResNet-18 and 180 of the transformer on eight new chips each, the first layer on 40. Outputs in `results/E17.17/20261230_2024/`, log `logs/E17.17/E17.17_20261230_2024.log`. The smoke run of the code and its check passed.
- R1 PASS. R2 PASS. R4 PASS. R3 (`e1717_check.py`): PASS.

| P (limits `quarter`; Holm over the eight) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, largest rate of healthy windows over the nine ages, `recommended`, minus 1 % | -0.48 points | -0.62 to -0.01 | 0.10 |
| P2 transformer, the same | -0.71 points | -0.81 to -0.41 | 0.016 |
| P3 ResNet-18, `nine`, `matched`, 10^4 t0, `recommended` minus `constant` | +0.173 | 0.138 to 0.210 | 0.016 |
| P4 transformer, the same | +0.030 | 0.017 to 0.041 | 0.016 |
| P5 ResNet-18, `nine` present at the renewal found by the comparison of 32 test inferences, minus 0.9 | +0.093 | 0.089 to 0.097 | 0.016 |
| P6 transformer, the same | +0.073 | 0.067 to 0.087 | 0.016 |
| P7 ResNet-18, largest rate, `constant`, minus 1 % | +0.95 points | 0.10 to 2.74 | 0.096 |
| P8 first layer, largest rate, `recommended`, 40 chips, minus 1 % | +0.23 points | -0.51 to 2.57 | 0.54 |

Healthy windows of the network reported (%), all tiles, `quarter`, two sums, just after the renewal / in the middle / just before the next one:

| last renewal | 1 t0 | 5 x 10^3 t0 | 5 x 10^5 t0 | largest (95 % interval) |
|---|---|---|---|---|
| ResNet-18, `recommended` | 0.40 / 0.31 / 0.28 | 0.37 / 0.35 / 0.34 | 0.52 / 0.48 / 0.46 | 0.52 (0.38 to 0.99) |
| `median` | 0.30 / 0.24 / 0.21 | 0.36 / 0.34 / 0.33 | 0.51 / 0.47 / 0.45 | 0.51 (0.38 to 0.90) |
| `fixed` | 0.30 / 0.24 / 0.21 | 0.13 / 0.12 / 0.12 | 0.22 / 0.21 / 0.20 | 0.30 (0.16 to 0.77) |
| `constant` | 0.24 / 0.18 / 0.15 | 0.75 / 0.78 / 0.80 | 1.95 / 1.91 / 1.90 | 1.95 (1.10 to 3.74) |
| transformer, `recommended` | 0.22 / 0.15 / 0.11 | 0.21 / 0.18 / 0.17 | 0.29 / 0.29 / 0.28 | 0.29 (0.19 to 0.59) |
| `median` | 0.14 / 0.10 / 0.07 | 0.24 / 0.22 / 0.21 | 0.33 / 0.32 / 0.31 | 0.33 (0.20 to 0.67) |
| `fixed` | 0.14 / 0.10 / 0.07 | 0.01 / 0.01 / 0.01 | 0.03 / 0.02 / 0.02 | 0.14 (0.10 to 0.30) |
| `constant` | 0.18 / 0.12 / 0.09 | 0.03 / 0.02 / 0.02 | 0.05 / 0.04 / 0.04 | 0.18 (0.12 to 0.36) |

| `nine`, 10^4 t0 | `recommended` | `median` | `fixed` | `constant` |
|---|---|---|---|---|
| ResNet-18, `quarter`; `matched` | 0.568; 0.646 | 0.561; 0.636 | 0.455; 0.638 | 0.427; 0.473 |
| transformer, `quarter`; `matched` | 0.323; 0.421 | 0.319; 0.414 | 0.182; 0.406 | 0.188; 0.391 |

| comparison of the 32 test inferences with their products | t0 | 5 x 10^3 t0 | 5 x 10^5 t0 |
|---|---|---|---|
| ResNet-18, healthy groups that fail (%) | 0.12 (0.00 to 0.79) | 1.2 (0.7 to 3.3) | 2.8 (1.9 to 6.1) |
| `nine`; on tiles that are not full | 0.994; 0.911 | 0.993; 0.889 | 0.984; 0.865 |
| transformer, healthy groups that fail (%) | 0.22 (0.09 to 1.81) | 1.8 (1.0 to 4.8) | 2.6 (1.8 to 7.4) |
| `nine`; on tiles that are not full | 0.976; 0.952 | 0.973; 0.958 | 0.945; 0.927 |
| open data line; open checksum line | 0.94; 0.35 | 0.80; 0.27 | 0.57; 0.17 |

- **As a whole and on new chips and images the setting does what its parts did.** The largest rate is 0.52 % in the ResNet-18 and 0.29 % in the transformer, below the 0.60 and 0.34 % found with one part changed at a time, and `nine` at 10^4 t0 is 0.57 and 0.32 (0.56 and 0.33 in E17.15). The intervals, which cover the draw of tiles and of chips here, end below 1 % in both networks. For the ResNet-18 the interval ends at 0.99 %, and the claim does not hold after the correction for eight claims.
- With the third limit the rate of the ResNet-18 is 0.62 % (0.47 to 1.13), so 1 % stays open there; in the transformer it is 0.34 % (0.25 to 0.65).
- A constant tolerance around zero reports 1.95 % of the healthy windows of the ResNet-18 at 5 x 10^5 t0 and finds less at equal rates in both networks (P3, P4). In the transformer it does not report too much, but too little. That it exceeds 1 % in the ResNet-18 (P7) does not hold after the correction either.
- **Centre and width have different parts in this.** At equal rates and 10^4 t0 `constant`, `fixed` and `recommended` find 0.473, 0.638 and 0.646 in the ResNet-18: the lead comes from the centre. In the transformer it is 0.391, 0.406 and 0.421, half from the centre and half from the width, and at 10^6 t0 0.371, 0.387 and 0.419, two thirds from the width. `recommended` minus `fixed` has no interval in the tables. With the limits in use `fixed` finds 0.11 and 0.14 less, because its width is too large for the residual after t0. The moving width keeps the reports from falling.
- **The first layer is not shown to keep 1 %.** On 40 chips the median width reports 1.0 to 1.2 % of its healthy windows from 5 x 10^3 t0 on, and the largest of the nine ages is 1.23 % (0.49 to 3.57). `fixed` and `constant` reach 0.98 and 0.90 % there. The estimates of E17.16, 0.35 to 0.92 %, are lower, with intervals up to 1.9 %. The layer has 1.4 % of the group checks. Among the parts the third stage has most, 0.79 % (upper end 1.31).
- The factor of the law from the inputs of 32 test inferences differs from that of all 768 stored inputs by 1 % in the middle and by at most 18 %.
- The comparison with the products was set to fail 0.1 % of the healthy groups at t0 and fails 1.2 to 2.8 % from 5 x 10^3 t0 on, so a group that fails needs a second look. It misses more of the open data lines of the transformer with the age (0.94 to 0.57).
- Single chips lie between 0.18 and 0.82 % in the ResNet-18 and between 0.07 and 0.35 % in the transformer.
- Limits: 26 of the 70 full tiles of the ResNet-18 and those of `qkv` and `proj` in the transformer were seen before. The classifiers and the patch embedding are not in it. At 10^6 t0 the transformer classifies 0.54 of the images right.
