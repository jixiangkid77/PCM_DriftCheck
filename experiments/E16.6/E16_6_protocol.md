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
