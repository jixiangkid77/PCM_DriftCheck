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

## Record
- Formal run `20261228_0516` (frozen at commit 45f734c), 1442 s. Outputs in `results/E18.2/20261228_0516/`, log `logs/E18.2/E18.2_20261228_0516.log`. The short run of the code and its check passed. `equal_shares.csv` was added after the run from its records (`E18_2_equal_shares.py`): one factor per stage or kind on both limits, so that 1 % of the healthy windows are reported at 10^4 t0. A second calculation gave the same values.
- R2 PASS. R4 PASS. R3 (`e182_check.py`): every record, table, interval and claim agrees, PASS after one tolerance was changed. In its first report (`independent_check_first.txt`) 41 of 18560 widths of the law, all in arms with inputs of one sign, differ by more than 1e-4 from the check's own integration, at most by 1.7e-4. The check of E14.8 had met the same (1.2e-4) and allows 2e-4, which this one now does too. The tables are computed from the widths in the records, so none of them changes.
- **Primary claims** (Holm over seven, p at most). Healthy windows with `constant`, 10^6 t0 minus t0, in points: P1 `resnet` minus `resnet_signs` +4.62 (+3.14 to +6.50), p 0.014. P2 `vit_magnitudes` minus `vit` +0.16 (+0.05 to +0.32), p 0.014. P3 `resnet_on_vit_magnitudes` minus `vit_magnitudes` +6.23 (+3.67 to +9.48), p 0.014. P4 `probe_t0`, `resnet` -0.28 (-0.44 to +0.02), p 0.06: not decided. Open data line, `law`, 10^4 t0: P5 +0.353 (+0.309 to +0.409), P6 +0.735 (+0.680 to +0.780), P7 +0.346 (+0.304 to +0.396), each p 0.014.

| arm | share of the mean in the residual around zero (%), t0; 10^2; 10^4; 10^6 t0 | healthy windows (%), `constant` | `probe_t0` | `law_zero` | `law` | open line found by `law`, t0; 10^4 t0 | its change of the residual at 10^4 t0, in widths: rms; mean |
|---|---|---|---|---|---|---|---|
| `resnet` | 23; 28; 32; 35 | 0.75; 0.61; 2.42; 4.64 | 0.76; 0.33; 0.30; 0.48 | 0.75; 1.74; 3.49; 4.46 | 0.76; 1.05; 1.28; 1.57 | 0.541; 0.367 | 1.00; 0.88 |
| `resnet_signs` | 0; 0; 0; 0 | 0.95; 0.11; 0.12; 0.22 | 0.95; 0.10; 0.13; 0.23 | 0.95; 0.87; 1.22; 1.50 | 0.95; 0.86; 1.20; 1.49 | 0.019; 0.014 | 0.34; 0.00 |
| `resnet_row_signs` | 23; 23; 23; 23 | 0.76; 0.15; 0.21; 0.32 | 0.80; 0.21; 0.18; 0.20 | 0.76; 1.10; 1.64; 2.15 | 0.80; 0.95; 1.09; 1.23 | 0.020; 0.016 | 0.36; 0.10 |
| `resnet_on_vit_magnitudes` | 55; 61; 68; 73 | 0.61; 1.08; 3.71; 6.44 | 0.60; 0.22; 0.11; 0.15 | 0.61; 2.43; 4.86; 6.27 | 0.60; 0.97; 0.92; 0.97 | 0.825; 0.690 | 2.34; 2.31 |
| `vit` | 7; 8; 11; 16 | 0.72; 0.11; 0.10; 0.15 | 0.73; 0.09; 0.06; 0.07 | 0.72; 0.81; 1.17; 1.80 | 0.73; 0.67; 0.91; 1.28 | 0.015; 0.017 | 0.35; 0.11 |
| `vit_magnitudes` | 54; 54; 54; 55 | 0.61; 0.06; 0.12; 0.20 | 0.62; 0.13; 0.04; 0.03 | 0.61; 0.86; 2.08; 3.09 | 0.62; 0.80; 0.73; 0.74 | 0.869; 0.752 | 2.47; 2.45 |
| `vit_positive` | 27; 28; 29; 30 | 0.66; 0.06; 0.05; 0.07 | 0.69; 0.09; 0.04; 0.05 | 0.66; 0.72; 1.23; 1.64 | 0.69; 0.70; 0.75; 0.87 | 0.518; 0.363 | 1.35; 1.31 |
| `vit_on_resnet_inputs` | 29; 29; 28; 27 | 0.62; 0.15; 0.17; 0.16 | 0.67; 0.22; 0.13; 0.11 | 0.62; 0.80; 1.37; 1.80 | 0.67; 0.75; 0.77; 0.84 | 0.330; 0.216 | 1.16; 1.06 |

- **An open data line is found where the inputs have one sign.** What the line no longer carries then adds up to an offset of 0.9 to 2.5 widths, and `law` finds it in 0.22 to 0.75 of the windows at 10^4 t0. With inputs of both signs the parts cancel, the mean is at most 0.11 widths, and it is found in 0.014 to 0.017. This holds with the stored values of either network. What counts is one sign across the rows: with one sign per row the mean is 23 % of the residual, as in `resnet`, and the line is found in 0.016. At equal shares of false reports the picture is the same, 0.24 to 0.79 with inputs of one sign and 0.012 to 0.023 with both. The differences of P5 to P7 are then +0.344 (+0.296 to +0.400), +0.763 (+0.718 to +0.801) and +0.365 (+0.326 to +0.405).
- **This is the larger part of the difference between the two networks, not all of it.** With the inputs of the ResNet-18 the transformer finds the line in 0.216 (0.176 to 0.269), `resnet` in 0.367 (0.324 to 0.423); at equal shares the difference is -0.116 (-0.183 to -0.049).
- **The first of two steps finds the open line about half as often as the magnitudes.** With the positive parts alone it is found in 0.363 of the windows at 10^4 t0, against 0.752 with the magnitudes and 0.017 with both signs in one step. `resnet` finds it in 0.367. The step with the negative parts and a rule for the two readings were not simulated.
- **A constant width reports too much only with the stored values of the ResNet-18 and inputs of one sign.** With random signs or one sign per row it reports 0.22 and 0.32 % at 10^6 t0. With the stored values of the transformer it reports 0.07 to 0.20 % there, whatever the inputs. P2 is above zero, but not because the width reports too much: `vit_magnitudes` and `vit` report 0.20 and 0.15 % at 10^6 t0, both less than at t0 (0.61 and 0.72 %). Of its 0.16 points, 0.11 are the difference at t0, which the limits fix. In `resnet` and `resnet_on_vit_magnitudes` the mean of the groups is 0.77, 0.71, 0.81, 0.92 and 1.78, 1.59, 1.71, 1.90 steps at the four ages, while the rest of the residual falls from 1.36 to 1.14 and from 1.47 to 0.97. In `vit_magnitudes` the mean falls with the rest (2.70 to 1.74, rest 2.18 to 1.38).
- **In the other six arms the constant width becomes too wide**: 0.05 to 0.32 % of the healthy windows from 10^2 t0 on. The residual around zero falls to 0.63 to 0.81 of that of t0 in these arms. Around the probe the width of t0 reports 0.03 to 0.48 % after t0 in all eight arms (`probe_t0`). In `resnet` the fall is not decided at 10^6 t0 (P4).
- **`law` reports 0.67 to 1.57 % after t0 in all eight arms**, whichever way the constant width fails. At t0 the limits fix the rate (0.60 to 0.95 %). At 10^6 t0 it is 1.2 to 2.1 times that of t0 and exceeds 1 % in four arms: `resnet` 1.57 (1.40 to 1.87), `resnet_signs` 1.49 (1.30 to 1.71), `resnet_row_signs` 1.23 (1.06 to 1.54), `vit` 1.28 (1.12 to 1.56). At equal shares of false reports it finds more of the nine faults than `constant` in every arm (`vit` 0.377 against 0.339, `resnet` 0.554 against 0.360, `resnet_signs` 0.764 against 0.755).
- The share of the open line falls with the age, to 0.16 to 0.65 at 10^6 t0 in the five arms with one sign.
- Bits of the converter are found most often with a new random sign in every inference (bit 5 at 0: 0.98, against 0.52 in `resnet` and 0.21 with one sign per row). The limit of the running sum lies at 0.31 to 0.34 widths of t0 there and at 0.71 to 2.4 in the other two arms (from the records). Shares of these faults cannot be compared between arms.
