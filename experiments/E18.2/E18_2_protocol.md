# E18.2 protocol: what the sign of the inputs does to a constant width and to the detection of an open line

Plan: `experiments/E18.2/E18_2_config.py`; code: `experiments/E18.2/E18_2_input_signs.py`; independent check: `experiments/E18.2/independent/e182_check.py`. Stored values and input codes are those of the runs E17.2 (ResNet-18, chips 8 to 15, 61 tiles) and E18 (vision transformer, eight chips, 84 tiles). The arrays are simulated anew.

## Why
- A width kept from t0 with the centre at zero reports too much in the ResNet-18 (E17.2) and too little in the transformer (E18). An open data line is found in 0.40 of the windows there and in 0.014 here. The two networks differ in many ways. One is that the inputs of the ResNet-18 are never negative. This experiment changes the inputs and leaves stored values, devices, read noise and fault sites as they are, and it exchanges inputs and stored values of the two networks.
- Many designs apply an input with a sign in two steps, first the positive and then the negative part. One arm shows what the check sees in the first of them.

## Arms
| arm | stored values | inputs |
|---|---|---|
| `resnet` | ResNet-18 | as they are |
| `resnet_signs` | ResNet-18 | a random sign for every input, new in every inference |
| `resnet_row_signs` | ResNet-18 | one random sign per row of a tile, the same in every inference and on every chip |
| `resnet_on_vit_magnitudes` | ResNet-18 | those of the transformer without their signs |
| `vit` | transformer | as they are |
| `vit_magnitudes` | transformer | without their signs |
| `vit_positive` | transformer | the positive ones, zero in place of the others |
| `vit_on_resnet_inputs` | transformer | those of the ResNet-18 |

- With the inputs of the other network, tile i takes those of its tile i modulo the number of its tiles, chip c those of its chip c.

## Definitions
- **Arrays**: per tile and chip the array of E17 with devices of its own (`hermes1`, m = 16, renewal at half the age, correlation 0.65 between the probe and the test inferences). Converter step and probe are set for every arm from its first 512 stored inputs of the first chip at t0: 1.1 times the largest sum over 128, and the mean input with its signs in 127 steps per sign, lower if a sum would exceed 0.9 of the full scale. The probe factor is that of E18, sum_i sign(p_i) x_i / sum_i |p_i|. The converter step therefore differs between the arms, so only quantities in widths or in shares are compared between them.
- **Rules**: `constant`, centre zero and width of t0 (root of the mean of the mean squares of the array and of the group, 256 test inferences at the renewal of t0). `probe_t0`, centre of the probe and width of t0. `law_zero`, centre zero and width of the variance law. `law`, centre of the probe and width of the law. Limits: running sum and sum of squares of 100 inferences, each with 0.5 % of the healthy windows of t0 above it, per stage (ResNet-18) or kind of matrix (transformer), set on the evaluated arrays themselves. The rates at t0 are therefore fixed by construction, and their change with the age counts. They cannot be compared digit by digit with E17.2 and E18, where other tiles set the limits.
- **Detection**: windows with a fault reported, group with the fault, limits of t0. The arms are compared at unequal shares of false reports (`rates.csv` beside it).
- `vit_positive` is one of the two steps alone, with a range and a probe of its own. A design that applies both parts gets two readings, which this arm does not combine.

## Tables
- `parts.csv`, 8000 inferences in use. `residual_steps`, `mean_steps`, `code_steps`: root of the mean over the arrays of the mean square of the residual around zero, of the squared mean of a group over the inferences, and of the squared data codes, in steps of the converter. `over_t0`: the first over that of t0. `share_of_the_mean`: squared mean over mean square, mean of the ratios of the arrays. `left_with_the_probe`: mean square around the probe over that around zero, ratio of the means. `width_of_the_law_steps`: width of the rule `law`.
- `shifts.csv`: change of the residual by a fault around the probe, over the width of the law: root mean square and size of the mean over the inferences, median over the arrays.
- `rates.csv`: healthy windows reported. `detection.csv`: every fault of E15 and `nine`. Every tile counts once.
- **Intervals**: percentile, 1000 replicates, tiles drawn anew within every stage or kind with the limits set again (`SeedSequence([20261390, 11, network])`, network of the stored values). Two-sided p from the replicates, at least 2 / 1000.

## Draws
- `SeedSequence([20261390, 1, network, tile, chip])` devices (E15's array). `[.., 2, tile, chip, age, part]` signs of every input (part 0 the stored inputs, 1 those in use) and `[.., 2, tile, 99]` signs of the rows, 0 for minus. `[.., 3, network, tile, chip, age]` three draws for all columns: read noise at the renewal, own part of the test inferences, read noise in use. `[.., 5, network, arm, tile, array]` 16 modelled arrays of the law. Network 0 is the ResNet-18; arms count within a network, chips from 0, also for the chips 8 to 15 of E17.2. Fault sites: `sites` of E14.2 with this seed.

## Primary claims (Holm over the seven)
- Healthy windows reported with `constant`, 10^6 t0 minus t0. P1: `resnet` minus `resnet_signs`, above zero if inputs of one sign are needed for too many reports. P2: `vit_magnitudes` minus `vit`, above zero if they are enough. P3: `resnet_on_vit_magnitudes` minus `vit_magnitudes`, the part of the stored values (the first arm has the inputs of the tiles 0 to 60 of the transformer, the second those of all 84).
- P4: healthy windows reported with `probe_t0`, `resnet`, 10^6 t0 minus t0: below zero if the width of t0 is too wide in the ResNet-18 as well, once the probe has taken the mean away.
- Open data line found by `law` at 10^4 t0. P5: `resnet` minus `resnet_signs`. P6: `vit_magnitudes` minus `vit`. P7: `vit_positive` minus `vit`.

## Checks
- R2: one tile computed again, every record equal. R3: the independent check rebuilds arrays of all arms from the draws and computes every table from the records. R4: the input files, those with the input codes included, are unchanged at the end of the run.

## Known before the run
- A rebuild of the arrays of E17 and E18: the mean of a group is 25, 28, 34 and 39 % of the mean square around zero in the ResNet-18 at the four ages, 7, 8, 12 and 17 % in the transformer.
- Short runs with the seed 20261399 (every ninth tile, two chips), after which arms, rules and claims were extended: P1 +4.6 points, P2 +0.5 (-0.3 to +0.7), P3 +8.3, P4 -0.2 (-0.6 to +1.5), P5 +0.43, P6 +0.74, P7 +0.38. In them the signs of the rows differed from chip to chip, which the probe of the first chip could not fit; they are now those of the tile. The change by an open data line fell from 1.0 to 0.3 widths with the random signs.
- An exploration with the check's own code on 15 and 21 other tiles, two chips, point values: `constant` from t0 to 10^6 t0 0.72 to 2.20 % (`resnet`), 0.93 to 0.20 (`resnet_signs`), 0.64 to 4.45 (`resnet_on_vit_magnitudes`), 0.74 to 0.17 (`vit`), 0.57 to 0.73 (`vit_magnitudes`), 0.62 to 0.09 (`vit_positive`), 0.64 to 0.29 (`vit_on_resnet_inputs`). Open line found by `law` at 10^4 t0: 0.43, 0.014, 0.66, 0.014, 0.84, 0.50, 0.26.
