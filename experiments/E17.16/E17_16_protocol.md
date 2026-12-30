# E17.16 protocol: tiles that a matrix does not fill

Plan: `experiments/E17.16/E17_16_config.py`; code: `experiments/E17.16/E17_16_partial_tiles.py`; independent check: `experiments/E17.16/independent/e1716_check.py`. Networks and chips are those of E17.2 and E17.6 (ResNet-18, chips 8 to 23) and E18 (transformer, chips 0 to 5).

## Why
- The rates of the networks in E17 to E18.4 are averages over tiles with 128 rows, and 128 columns (in the first stage of the ResNet-18 all 64 of the matrix). Tiles at the end of a matrix have fewer. They took the rate of the full tiles of their part without a measurement, and the limits come from full tiles only. In the transformer, whose matrices are 192 wide, more than a third of the group checks per image are on such tiles.

## Definitions
- **Tiles that are not full**: in the ResNet-18 those with fewer than 128 rows, all seven: the first layer (27 rows, inputs with signs), the last 64 rows of the four matrices of the first stage and of the first matrix of the second one, and the first shortcut. The classifier (10 columns, 4 of 284 676 group checks per image) is left out. In the transformer those with fewer than 128 rows or columns: one tile of every shape of every matrix of the twelve blocks (64 x 128, 128 x 64, 64 x 64), drawn with `SeedSequence([20261460, 0, matrix, rows, columns])`; 96 tiles.
- **Arrays**: rows that are missing hold no value and get no input. Groups of 16 columns, checksum column, converters, probe, renewal at half the age, 256 test inferences, 80 windows of 100 inferences as before. ResNet-18: own devices for every tile and chip, converter step and probe from 512 inputs of the calibration images, as in E17. Transformer: the data columns are the devices of the chip, as in E18. Inputs from the running network on the chip with the factors of the renewal. Seeds: `SeedSequence([20261460, k, ..])` with k of the configuration.
- **Width** `law` (variance law of the tile) and `median` (over its 8 or 4 groups). **Limits** of the part (stage or kind of matrix) from the development arrays of the full tiles, `full` and `quarter`.
- `rates.csv`: healthy windows per part for the full tiles (records of E17.2, E17.6 and E18), for every other shape, and for `all`, both weighted by their group checks per image; for the network the same, and `all minus full`. The first layer counts as part of the first stage, as in the weights of E17. `nine.csv`: open data line and stuck bits 7 to 4 in one group, mean over the nine; tiles that are not full alike, against the full tiles of the same parts.
- **Intervals**: percentile, 1000 replicates of the tiles within every part and shape, limits set again (`SeedSequence([20261460, 11, network, k])`, k 0 development tiles, 1 full tiles, 2 the others). The first layer has one tile and is not drawn anew.

## Primary claims (`law`, limits `quarter`; Holm over the six)
- P1 (ResNet-18), P2 (transformer): healthy windows of the network at 10^4 t0, `all minus full`.
- P3, P4: healthy windows of the network with all tiles, largest of the four ages, minus 1 %.
- P5, P6: `nine` at 10^4 t0, tiles that are not full minus the full tiles of the same parts.

## Checks
- R2: one chip of the ResNet-18 at t0 computed again. R3: the independent check carries one chip per network through a network of its own at two ages, rebuilds its tiles, and computes every table again. R4: the input files are unchanged at the end of the run.

## Known before the run
- A trial on the transformer at 10^6 t0 with the limits `quarter`: 0.89 % of the healthy windows on tiles of the matrices for query, key and value that are not full against 0.55 % on the full ones, and 0.38 % against 0.36 % in the network.
- Smoke run (one chip, t0 and 10^4 t0, two blocks of the transformer): with all tiles 0.02 (ResNet-18) and 0.03 points (transformer) more than with the full tiles; `nine` 0.04 lower on the tiles that are not full in both networks.

## Record
- Formal run `20261230_0129` (frozen at commit 5ee67cf), 4373 s. Outputs in `results/E17.16/20261230_0129/`, log `logs/E17.16/E17.16_20261230_0129.log`. The smoke run of the code and its check passed.
- R2 PASS. R4 PASS. R3 (`e1716_check.py`): PASS. Its first report (`independent_check_first.txt`, stopped after part B) asked for equal inputs in the second stage of the ResNet-18, where some input codes at an edge fall to the other side in a network with another order of summation: the windows differed by 1e-4 to 2e-4 of their size. The check now allows a hundredth of the difference to the same tiles at another age, and it keeps the inputs of one pass at a time in single precision. No record and no table changed.
- 8.6 % of the group checks per image of the ResNet-18 lie on tiles that are not full, and 48.5 % of those of the transformer.

| P (`law`, `quarter`; Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, healthy windows of the network, 10^4 t0, all tiles minus full tiles | +0.05 points | 0.02 to 0.12 | 0.040 |
| P2 transformer, the same | +0.02 points | -0.07 to 0.16 | 0.80 |
| P3 ResNet-18, all tiles, largest of the four ages, minus 1 % | -0.40 points | -0.57 to -0.04 | 0.10 |
| P4 transformer, the same | -0.66 points | -0.78 to -0.38 | 0.012 |
| P5 ResNet-18, `nine`, not full minus full tiles of the same parts | -0.035 | -0.061 to 0.000 | 0.10 |
| P6 transformer, the same | -0.051 | -0.076 to -0.027 | 0.012 |

| healthy windows reported (%), `quarter` | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| ResNet-18, `law`, full tiles; all tiles | 0.26; 0.27 | 0.35; 0.39 | 0.42; 0.48 | 0.54; 0.60 |
| `median`, full tiles; all tiles | 0.26; 0.27 | 0.28; 0.30 | 0.40; 0.43 | 0.52; 0.54 |
| first layer (27 rows), `law`; `median` | 0.25; 0.25 | 2.09; 0.35 | 2.36; 0.92 | 3.48; 0.57 |
| last 64 rows of the first stage, `law`; `median` | 0.28; 0.28 | 0.52; 0.37 | 0.70; 0.57 | 0.44; 0.38 |
| transformer, `law`, full tiles; all tiles | 0.14; 0.13 | 0.17; 0.16 | 0.20; 0.22 | 0.36; 0.34 |
| `median`, full tiles; all tiles | 0.14; 0.13 | 0.13; 0.12 | 0.17; 0.19 | 0.34; 0.30 |

- With the limits of the full tiles and all tiles of the networks the largest rate is 0.60 % in the ResNet-18 (0.43 to 0.95) and 0.34 % in the transformer (0.22 to 0.62). For the ResNet-18 the interval ends below 1 %, but the test (P3) does not hold after the correction for six claims.
- The first layer is the exception. With the computed width 2.1 to 3.5 % of its healthy windows are reported from 10^2 t0 on. The growth of its groups since t0 is up to six times that of the law, whose value is right for the middle of the groups. The tile has 27 rows, so few devices in a group, and it is also the only one of this network with signed inputs; the two were not told apart. With the median width the estimates stay below 1 % (0.35, 0.92 and 0.57 %); the intervals reach 1.7 to 1.9 %, from one tile on 16 chips. The layer has 1.4 % of the group checks.
- The tiles of `qkv` with 64 rows, 12 % of the checks of the transformer, have 0.59 % (0.08 to 1.86) and 0.73 % (0.19 to 1.96) at 10^4 and 10^6 t0 against 0.25 and 0.55 % on full tiles.
- With the same limits `nine` is 0.04 to 0.05 lower on tiles that are not full (P5, P6), told from zero in the transformer only.
- E17.13 multiplied the rates of the full tiles by all 2847 group windows of an image of the ResNet-18 and gave 7.3, 9.9, 12.1 and 15.5 false reports per image. With the rates of all tiles it is 7.6, 11.1, 13.6 and 17.1.
