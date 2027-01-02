# E16.6 protocol: drift that leaves the fitted power law after the first day

Plan: `experiments/E16.6/E16_6_config.py`; code: `experiments/E16.6/E16_6_late_drift.py`; independent check: `experiments/E16.6/independent/e166_check.py`. ResNet-18: the 549 arrays of E16.5 (61 tiles, chips 4 to 12), with its inputs, read states, sites, limits and tables. Transformer: the 672 arrays of E18.7 (84 tiles, chips 0 to 7), likewise.

## Why
- The published measurements behind the device statistics cover about one day. All ages beyond it extrapolate the fitted power law, and the width of the band is computed from that law. E16.5 and E18.7 changed the device model as a whole. No run asked what happens if the drift follows the fit during the first day and something else afterwards.

## Definitions
- **Drift**: G(t) = g_p (t/t0)^(-nu) up to the end of the first day, t = T t0 with T = 432 (86 400 s at t0 = 200 s), and G(t) = g_p T^(-nu) (t/(T t0))^(-nu') after it, with nu' in double precision. The change holds for every device of the array, checksum columns included. Programming error, read noise (relative to the drifted conductance) and its growth are unchanged.
- **Conditions**: `base`, nu' = nu. `stops`, nu' = 0. `faster`, nu' = 1.5 nu. `new`, nu' is drawn again for every device from the fitted distribution of its target and is independent of nu.
- **What the checker knows**: nothing of the change. The width `law` is that of the fitted power law at the age, as in E16.5 and E18.7, and the limits come from the development arrays at t0. `median` is the median over the groups of the array of the measured growth; `constant` has the width of t0 and no probe.
- **Inputs** of an array in use and stored: those of the network on the chip without the change, as for the conditions of E16.5 and E18.7 that change an array.
- **Draws of `new`**: the first draw after the gain errors of the array from its generator for departures, `standard_normal((2, rows, columns + checksum columns))`, positive devices first; nu' = |mu(g) + sigma(g) z| with the target g of the device. The generator is `SeedSequence([20261522, 1, tile, chip, j])` in both networks, j the position of the condition (0 `base` to 3 `new`), tile and chip numbered as in E16.5 and E18.7. Arrays with the same numbers therefore share it in the two networks, which are not compared with each other. All other draws that enter the results are those of the condition `base` of these two runs.
- **Ages** in use 1, 10^2, 10^4, 10^6 t0, renewal at half the age; the first two lie before the end of the first day, so there every condition equals `base`.
- **Limits** `full` and `quarter` (0.5 % and 0.125 % of the healthy windows of the development arrays at t0 above each of the two limits) and **intervals** as in E16.5 and E18.7, with replicates from `SeedSequence([20261522, 11, 0])` and `[20261522, 11, 1]`. `kept.csv`: `largest_rate`, largest of the four ages in every replicate. `matched` in `nine.csv` and `detection.csv`: transformer only. **Tables**: `rates.csv`, `kept.csv`, `detection.csv`, `nine.csv` and `primary.csv`, with the definitions of E16.5 and E18.7 and the network in the first column.
- **Records**: `resnet/records/tile_*.npz` and `vit/records/tile_*.npz` with the fields of E16.5 and E18.7; the first axis of the windows, shares and mean squares is the condition. Settings of `faulty` in the ResNet-18: `law`, `median`, `constant`, each with `full` and `quarter`. `vit/records` also holds the limits and the replicates per condition.

## Primary claims (largest over the four ages of the healthy windows reported over the network, `median`, `quarter`, minus 1 %; Holm over the six, two-sided)
- P1 to P3: ResNet-18, `stops`, `faster`, `new`. P4 to P6: transformer, the same.

## Checks
- R0: `base` equals the condition `base` of E16.5 and E18.7, windows of the healthy groups and mean squares. R2: the first tile of each network computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- E16.5 and E18.7, `base` with `quarter`, largest of the four ages: `law` 0.53 % and 0.36 %, `median` 0.47 % and 0.34 %, `constant` 2.87 % and 0.16 %.
- Smoke run (two tiles of every stage and two chips, every tenth tile of the transformer and one chip, t0 and 10^4 t0): R0 and R2 pass.

## Record
- Formal run `20270102_1918` (frozen at commit e677fc7), one segment, 626 s. Outputs in `results/E16.6/20270102_1918/`, log `logs/E16.6/E16.6_20270102_1918.log`. The smoke run of the code and its check passed. The first trial had read states of a renewal without the correlation of E16.1, which R0 showed; no formal run was made with it.
- R0: `base` equals E16.5 and E18.7 exactly. R2 PASS. R4 PASS. R3 (`e166_check.py`): PASS.

| P (largest of the four ages, `median`, `quarter`, minus 1 %; Holm over the six) | estimate (points) | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, `stops` | -0.50 | -0.66 to -0.23 | 0.012 |
| P2 ResNet-18, `faster` | -0.52 | -0.66 to -0.24 | 0.012 |
| P3 ResNet-18, `new` | -0.43 | -0.60 to -0.11 | 0.012 |
| P4 transformer, `stops` | -0.64 | -0.76 to -0.36 | 0.012 |
| P5 transformer, `faster` | -0.65 | -0.78 to -0.35 | 0.012 |
| P6 transformer, `new` | -0.62 | -0.75 to -0.33 | 0.012 |

| healthy windows of the network reported (%), `quarter`, largest of the four ages | `law` | `median` | `constant` |
|---|---|---|---|
| ResNet-18, `base` | 0.53 (0.36 to 0.84), kept | 0.47 (0.33 to 0.74), kept | 2.87 (1.59 to 5.38), exceeded |
| ResNet-18, `stops` | 1.01 (0.69 to 1.56), open | 0.50 (0.34 to 0.77), kept | 0.86 (0.50 to 1.77), open |
| ResNet-18, `faster` | 0.49 (0.32 to 0.79), kept | 0.48 (0.34 to 0.76), kept | 3.56 (2.00 to 6.41), exceeded |
| ResNet-18, `new` | 0.39 (0.26 to 0.70), kept | 0.57 (0.40 to 0.89), kept | 2.32 (1.20 to 4.59), exceeded |
| transformer, `base` | 0.36 (0.23 to 0.65), kept | 0.34 (0.22 to 0.63), kept | 0.16 (0.11 to 0.29), kept |
| transformer, `stops` | 1.13 (0.79 to 1.85), open | 0.36 (0.24 to 0.64), kept | 0.16 (0.11 to 0.29), kept |
| transformer, `faster` | 0.26 (0.16 to 0.49), kept | 0.35 (0.22 to 0.65), kept | 0.16 (0.11 to 0.29), kept |
| transformer, `new` | 0.17 (0.12 to 0.35), kept | 0.38 (0.25 to 0.67), kept | 0.16 (0.11 to 0.29), kept |

| `nine`, `quarter`, 10^4 t0; 10^6 t0 | `law` | `median` | `constant` |
|---|---|---|---|
| ResNet-18, `base` | 0.590; 0.589 | 0.587; 0.587 | 0.431; 0.442 |
| ResNet-18, `stops` | 0.607; 0.626 | 0.579; 0.574 | 0.429; 0.437 |
| ResNet-18, `faster` | 0.584; 0.578 | 0.588; 0.586 | 0.433; 0.443 |
| ResNet-18, `new` | 0.585; 0.580 | 0.603; 0.616 | 0.425; 0.434 |
| transformer, `base` | 0.342; 0.363 | 0.337; 0.362 | 0.200; 0.197 |
| transformer, `stops` | 0.350; 0.381 | 0.315; 0.312 | 0.203; 0.203 |
| transformer, `faster` | 0.340; 0.360 | 0.346; 0.378 | 0.199; 0.196 |
| transformer, `new` | 0.336; 0.354 | 0.354; 0.397 | 0.197; 0.193 |

- **With the median width the band keeps 1 % in both networks under all three changes (P1 to P6).** Its largest rate is 0.57 %, against 0.47 % without a change.
- With the width of the fitted law the rate roughly doubles in the ResNet-18 and triples in the transformer if the drift stops, to 1.0 % and 1.1 %, and it falls or stays under the other two changes. If the drift stops, the residual no longer shrinks with the outputs, and the law computes too narrow a width.
- The detection of the nine faults changes by at most 0.05 with the median width and by at most 0.04 with the law.
- Limits: one change, the same for every device of an array, at one time. The inputs are those of the network without the change, and its accuracy was not measured.
