# E17.19 protocol: the scale of the checksum column

Plan: `experiments/E17.19/E17_19_config.py`; code: `experiments/E17.19/E17_19_checksum_scale.py`; independent check: `experiments/E17.19/independent/e1719_check.py`. Networks, tiles, chips, inputs, draws and sites are those of E17.2 and E17.6 (ResNet-18, 61 tiles, chips 8 to 23, 976 arrays) and E18 (transformer, 84 tiles, chips 0 to 7, 672 arrays).

## Why
- The checksum column stores c / m times the sum of its m = 16 data columns. All experiments with the networks have c = 1, the mean of the columns. On single arrays c = 3 finds more (E10.2): a deviation of a data column enters the residual times c, while the error of the checksum devices and the rounding of their converter grow less or not at all. The checksum column costs the same for every c.
- A larger c has two limits. Values beyond the range of the devices are clipped, so that the checksum no longer agrees with its columns, and the outputs of the column fill more of the range of its converter. This experiment measures what is gained and lost in the networks, with limits set for every c.

## Definitions
- **Scale** c = 1, 2, 3, 4. Stored checksum value of a row: c / 16 times the sum over the 16 stored values, clipped to -1 to 1. Residual: output of the checksum column minus c / 16 times the sum of the converted outputs of its data columns.
- **Arrays**: for every c the data devices, the read noise and the normal draws of the checksum devices are those of c = 1, the arrays of E17.2, E17.6 and E18; the checksum devices have other targets. Step q of the data converters, probe input and inputs of the tiles are those of c = 1.
- **Range of the checksum converter**: 10 bits, step q / 4, full scale 128 q, that of the data columns, if the range allows it. It is multiplied, and the step with it, by the largest of 1, 1.1 max |checksum output| / (128 q) over 512 design inputs of the tile, and max |checksum output for the probe| / (0.9 x 128 q), both with the clipped target values and over the checksum columns of the tile. One factor per tile, known before the devices are programmed. The design inputs are those of E17 (`design.npz`) and, for the transformer, 512 single tokens per tile from the 128 calibration images in the network without devices (`runs` of E14.1: 512 independent draws `integers(0, 128 x 65)` of image and token, `SeedSequence([20261519, 6, set, tile])`, set 0 development, 1 evaluation).
- **Width**: `law`, the variance law of the tile with this c, the clipped checksum values (a clipped value gives a mean residual that the law contains; since this part decays with the conductances, the factor can fall below that of c = 1) and the rounding of this checksum converter, (step^2 + (c / 16)^2 16 q^2) / 12; 16 modelled arrays, draws of E17.2 and E18, over the ages 1, 10^2, 10^4, 10^6 t0. `median`, median over the groups of the tile of the growth of the root mean square of the 256 test inferences. Centre at the scaled probe read of the last renewal. The width of t0 is measured for every c.
- **Limits** for every c, per stage (ResNet-18) or kind of matrix (transformer), from the development arrays of E17 (70 tiles) and E18 (84 tiles) with this c, eight chips, at t0: `full`, 0.5 % of the healthy windows above each of the two sums, `quarter`, 0.125 %. `matched`: both limits `full` times one factor per part, width and age (the second one its square), so that 1 % of the healthy windows are reported.
- **Faults**, new after the renewal, in the group of the site: the 13 of E15; `data_device_stuck`, one data device at the far end of its range; `checksum_pair_open`; `ckadc_9_1` to `ckadc_6_1`, bits 9 to 6 of the checksum converter stuck at 1 (E14.2). `nine`: mean over the nine data column faults of E15.
- Ages in use 1, 10^4 and 10^6 t0, renewal at half the age, 80 windows of 100 inferences per group.
- **Tables**: `rates.csv`, healthy windows reported per part and over the network (tiles alike within a part, parts by their group checks per image). `detection.csv`, `nine.csv`: windows of the group with the fault, tiles weighted by the tiles of their layer or matrix. `range.csv`, per part, tiles of the evaluation: share of the checksum values that are clipped (mean over the tiles, largest tile), share of the tiles with a wider range and the largest factor, share of the checksum codes at -512 or 511 for the probe, the test inferences and in use. `limits.csv`.
- **Intervals**: percentile, 1000 replicates of the tiles within every part, limits and factors set again (`SeedSequence([20261519, 11, network, 0])` for the development tiles, `[20261519, 11, network, 1]`; network 0 the ResNet-18, 1 the transformer), the same draws for every c.

## Primary claims (`law`; Holm over the eight)
- P1 (ResNet-18), P2 (transformer): `nine`, `matched`, 10^4 t0, c = 2 minus c = 1. P3, P4: c = 3 minus c = 1.
- P5, P6: healthy windows reported over the network, `quarter`, c = 3, largest of the three ages, minus 1 %.
- P7, P8: `checksum_device_stuck`, `matched`, 10^4 t0, c = 2 minus c = 1. `nine` holds faults of the data columns only, which enter the residual times c; a fault of the checksum column does not and is hidden by the wider residual.

## Checks
- R0: with c = 1 the windows, with and without a fault, the mean squares, the factors of the law and the development arrays of one tile equal the records of E17, E17.2, E17.6 and E18. R2: one tile with c = 3 computed again. R3: the independent check rebuilds arrays of every c with and without a fault, the ranges, the laws, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E10.2, arrays with drawn weights and the devices `hermes1`, one read: an offset of one device by the full range is found in 0.08 (t0) and 0.32 (10^6 t0) with c = 1 and in 0.27 and 0.63 with c = 3.
- c = 1: `nine` at 10^4 t0 with `law` and `matched` 0.639 (ResNet-18, E17.15) and 0.445 (transformer, E18).
- From the stored values: with c = 2 at most 0.06 % of the checksum values of a stage or kind are clipped, with c = 3 0.6 to 1.3 % in the ResNet-18 and 0.1 to 0.4 % in the transformer, with c = 4 3.5 to 5.0 % and 1.1 to 2.3 %. The probe would leave the range of the data converters in some tiles of the ResNet-18 with c = 3, by up to 1.3 times. The range is widened by the probe term, not by the design inputs, and in no tile of the transformer.
- Smoke run (every tenth tile, one chip), 10^4 t0: `nine` with `matched` 0.67, 0.73, 0.71 and 0.74 for c = 1 to 4 in the ResNet-18, 0.43, 0.52, 0.55 and 0.55 in the transformer. A stuck checksum device falls from 0.67 to 0.46, 0.25 and 0.17 and from 0.70 to 0.36, 0.17 and 0.12, so P7 and P8 are expected below zero.

## Record
- Formal run `20261230_2108` (frozen at commit f0f133f), one segment, 1445 s. Outputs in `results/E17.19/20261230_2108/`, log `logs/E17.19/E17.19_20261230_2108.log`. The smoke run of the code and its check passed.
- R0: with c = 1 the windows, with and without a fault, the mean squares and the development arrays equal E17, E17.2, E17.6 and E18; the factors of the law to 4.4e-16. R2 PASS. R4 PASS.
- R3 (`e1719_check.py`): PASS. Its first report (`independent_check_first.txt`) failed one item: the range of one of 672 tiles and scales (transformer, c = 4) was 1.0017 of that of the data columns in the run and 1 in the check. The largest of the 512 design inputs decides this, and it moves by up to 1.8 % between two orders of summation; the check had measured this scatter after raising the range to 1, where it is zero. No record and no table changed.

| P (`law`; Holm over the eight) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, `nine`, `matched`, 10^4 t0, c = 2 minus 1 | +0.064 | 0.059 to 0.072 | 0.016 |
| P2 transformer, the same | +0.074 | 0.070 to 0.078 | 0.016 |
| P3 ResNet-18, c = 3 minus 1 | +0.093 | 0.083 to 0.103 | 0.016 |
| P4 transformer, the same | +0.102 | 0.097 to 0.107 | 0.016 |
| P5 ResNet-18, healthy windows reported, `quarter`, c = 3, largest of the ages, minus 1 % | -0.62 points | -0.76 to -0.32 | 0.016 |
| P6 transformer, the same | -0.67 points | -0.79 to -0.41 | 0.016 |
| P7 ResNet-18, `checksum_device_stuck`, `matched`, 10^4 t0, c = 2 minus 1 | -0.296 | -0.315 to -0.277 | 0.016 |
| P8 transformer, the same | -0.406 | -0.428 to -0.377 | 0.016 |

| `law`: ResNet-18; transformer | c = 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| healthy windows reported (%), `quarter`, t0 | 0.26; 0.14 | 0.24; 0.14 | 0.24; 0.13 | 0.22; 0.16 |
| 10^4 t0 | 0.42; 0.20 | 0.33; 0.20 | 0.27; 0.21 | 0.21; 0.22 |
| 10^6 t0 | 0.54; 0.36 | 0.43; 0.33 | 0.38; 0.33 | 0.30; 0.34 |
| `nine`, `quarter`, 10^4 t0 | 0.587; 0.342 | 0.639; 0.423 | 0.659; 0.451 | 0.648; 0.462 |
| `nine`, `matched`, 10^4 t0 | 0.639; 0.445 | 0.703; 0.519 | 0.732; 0.547 | 0.738; 0.556 |
| bit 6 at 1, `quarter` | 0.87; 0.51 | 0.93; 0.77 | 0.93; 0.84 | 0.89; 0.87 |
| bit 5 at 1, `quarter` | 0.42; 0.06 | 0.55; 0.14 | 0.59; 0.18 | 0.56; 0.21 |
| data line open, `quarter` | 0.28; 0.00 | 0.35; 0.00 | 0.41; 0.01 | 0.42; 0.01 |
| checksum line open, `quarter` | 1.00; 0.44 | 0.99; 0.57 | 0.99; 0.64 | 0.99; 0.67 |
| checksum device stuck, `quarter` | 0.65; 0.56 | 0.32; 0.18 | 0.11; 0.06 | 0.02; 0.02 |
| one data device stuck, `matched` | 0.01; 0.01 | 0.01; 0.01 | 0.01; 0.01 | 0.01; 0.01 |
| checksum values clipped (%), largest part | 0; 0 | 0.06; 0.02 | 1.3; 0.4 | 5.0; 2.3 |
| tiles with a wider range (%), largest part | 0; 0 | 0; 0 | 40; 0 | 85; 4 |

- **A checksum column that stores twice the mean finds more faults of the data columns at every age and in both networks, and reports no more healthy windows with `law`.** It costs nothing in the array: with c = 2 at most 0.06 % of the checksum values of a part are clipped and no converter needs a wider range.
- With c = 3 the gain is larger, and c = 4 adds little, with the limits `quarter` nothing in the ResNet-18: 5 % of the values are clipped in the ResNet-18, and most of its tiles need a wider range.
- The price is a stuck device of the checksum column. From 10^4 t0 on it is found 0.50 to 0.59 times as often with c = 2 as with c = 1 in the ResNet-18 and 0.31 to 0.47 times in the transformer. It does not change an output of the network. An open checksum line and stuck bits of its converter are found as before or more often.
- One data device stays hidden at every scale.
- All other experiments with the networks have c = 1. Their shares of detected faults of the data columns are therefore on the low side of what the checksum column can do, for the windows reported on these arrays. The time until a fault is found, tiles that are not full and the first layer were not run with a larger scale.
- `median` behaves the same (`rates.csv`, `nine.csv`); its rates with c = 2 to 4 are at or below those with `law` in the ResNet-18. In the transformer they are 0.19 to 0.21 % at 10^4 t0 against 0.17 % with c = 1.
