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
- Pending.
