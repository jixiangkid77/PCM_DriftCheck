# E18.4 protocol: how often the band has to be renewed in the transformer

Plan: `experiments/E18.4/E18_4_config.py`; code: `experiments/E18.4/E18_4_renewal_interval.py`; independent check: `experiments/E18.4/independent/e184_check.py`. Network, chips, devices, draws, sites, windows and development arrays are those of E18 (chips 0 to 7, 84 tiles, 672 arrays).

## Why
- E17.10 asks in the ResNet-18 what happens when the band is renewed less often than at every doubling of the age. The answer depends on how fast the mean of the residual moves away from the probe read, and with inputs of both signs that mean is small (E18.2). The same question is therefore asked in the second network.

## Definitions
- **Interval, renewal, read states, width, limits `full` and `quarter`, `matched`, `full_running_sum`, `full_squares`, `accuracy.csv`** as in E17.10, with a kind of matrix in place of a stage. The age in use is r = 2, 4, 10 or 100 times the age of the last renewal, or the only renewal is that of t0 (`0`). Rates and accuracy are those at the end of an interval, where they are worst. For every interval the network takes the factors of its layers from that renewal, and the inputs of the tiles are those of that network. The draws of an array at an age are those of E18 for every interval.
- **Arrays** are those of E18: the tile on the devices of its chip, with converter step, probe input and read states of the chip, and checksum devices of its own. Centre at the probe with the factor of E18.
- **Limits** per kind of matrix from the development arrays of E18 at t0. **Averages** as in E18: healthy windows, tiles alike within a kind and kinds by their group checks per image; faults, tiles weighted by the full tiles of their matrix.
- **Kept**: per chip and age the window statistics of every tile and interval, the mean squares, the factors of the law and the classes of the 500 images in use (`records/chip_<chip>_<age>.npz`). The input codes are not kept.
- **Intervals of the estimates**: percentile, 1000 replicates of the tiles within every kind with the limits set again (`SeedSequence([20261400, 11, 0])` for the development tiles, `[20261400, 11, 1]`).

## Primary claims (`law`, 10^4 t0; Holm over the eight)
- P1 to P4: healthy windows reported over the network with the limits `full`, interval 4, 10, 100 and none after t0, each minus interval 2.
- P5 to P8: `nine`, `matched`, the same differences.

## Checks
- R0: with interval 2 the classes of the images, the windows and the factors of the law equal those of E18. R2: chip 0 at the first age computed again, every record equal. R3: the independent check computes the inputs of some tiles with a network of its own for a long interval, rebuilds arrays and the law, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E18, interval 2. The smoke run of E17.10: with an interval of 100 the ResNet-18 loses 11 points of accuracy at 10^4 t0 on one chip and reports twice as many healthy windows.
- Smoke run (12 tiles, all of `qkv`, chip 0, 10^4 t0, intervals 2 and 100): healthy windows reported with `law` 1.1 % and 2.5 % with the limits `full`, 0.2 % and 1.0 % with `quarter`; `nine` at 1 % of the healthy windows 0.39 and 0.27; accuracy 0.720 and 0.212.

## Record
