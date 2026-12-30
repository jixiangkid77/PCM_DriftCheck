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
- Formal run `20261229_0357` (frozen at commit d65aece), 2320 s. Outputs in `results/E18.4/20261229_0357/`, log `logs/E18.4/E18.4_20261229_0357.log`. The smoke run of the code and its check passed. `pairs.csv` was added after the run (`E18_4_pairs.py`): paired differences at every age with the limits and replicates of the run, and the differences in accuracy with the 500 images drawn anew.
- R0 PASS: with interval 2 none of 12 000 classes, no window and no factor of the law differs from E18. R2 PASS. R4 PASS. R3 (`e184_check.py`): PASS. Its first pass (`independent_check_first.txt`) allowed the inputs of a tile to depart from those of E18 by 2.0 of 127 steps on average; two of 168 sets of inputs, one stored and one in use, departed by more, by up to 2.29. The check sums in another order, and its own two orders of summation differ by up to 2.15. The bound is now twice that difference and 0.05 for every set, as in the check of E18, which found up to 2.32 at this age. The check does not cover `pairs.csv`. No record and no table changed.

| P (`law`, 10^4 t0) | minus interval 2 | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 healthy windows, `full`, interval 4 | 0.00 points | -0.05 to 0.05 | 1.0 |
| P2 interval 10 | +0.08 points | -0.03 to 0.22 | 0.54 |
| P3 interval 100 | +0.84 points | 0.46 to 1.44 | 0.016 |
| P4 none after t0 | +2.65 points | 1.71 to 4.12 | 0.016 |
| P5 nine faults, `matched`, interval 4 | +0.001 | -0.002 to 0.005 | 1.0 |
| P6 interval 10 | -0.006 | -0.018 to 0.005 | 1.0 |
| P7 interval 100 | -0.066 | -0.097 to -0.034 | 0.016 |
| P8 none after t0 | -0.152 | -0.174 to -0.121 | 0.016 |

| `law`, 10^2 / 10^4 / 10^6 t0 | interval 2 | 4 | 10 | 100 | none after t0 |
|---|---|---|---|---|---|
| Renewals up to 10^6 t0 | 20 | 10 | 6 | 3 | 0 |
| Accuracy | 0.806 / 0.736 / 0.537 | 0.773 / 0.689 / 0.492 | 0.676 / 0.601 / 0.409 | 0.242 / 0.217 / 0.143 | 0.242 / 0.033 / 0.017 |
| Healthy windows, `full` (%) | 0.68 / 0.83 / 1.38 | 0.66 / 0.83 / 1.44 | 0.73 / 0.90 / 1.57 | 1.46 / 1.66 / 2.21 | 1.46 / 3.47 / 4.28 |
| Healthy windows, `quarter` (%) | 0.17 / 0.20 / 0.36 | 0.17 / 0.21 / 0.38 | 0.18 / 0.22 / 0.45 | 0.43 / 0.49 / 0.77 | 0.43 / 1.31 / 1.41 |
| Nine faults, `matched` | 0.416 / 0.445 / 0.436 | 0.418 / 0.446 / 0.435 | 0.412 / 0.439 / 0.427 | 0.349 / 0.379 / 0.383 | 0.349 / 0.293 / 0.296 |

- **In the transformer the network needs the renewals long before the band does.** With interval 4 it loses 3.3, 4.7 and 4.4 points of accuracy at 10^2, 10^4 and 10^6 t0 (every interval below zero, `pairs.csv`), with one renewal per decade 13 to 14 points. The band hardly changes at interval 4: healthy windows with `full` within 0.11 points, `nine` at equal shares within 0.007, and with the limits `full` 0.003 to 0.004 lower.
- With one renewal per decade the band is nearly as good as with one per doubling: `quarter` reports 0.18, 0.22 and 0.45 % of the healthy windows, `full` 0.19 points more than with interval 2 at 10^6 t0 (0.05 to 0.33), and `nine` loses 0.004 to 0.009. This is a mean over faults that move apart: bit 6 falls by 0.03 to 0.04 and bit 7 by 0.01 to 0.02 (a stuck checksum device, not among the nine, by 0.06 to 0.07), while the open data line rises from 0.01 to 0.03 to 0.02 to 0.06.
- With one renewal in two decades the network classifies 14 to 24 % of the images right. The band then reports 0.8 points more healthy windows at every age and `nine` falls by 0.05 to 0.07.
- `median` reports fewer healthy windows than `law` at every interval and age (`full`, 0.08 to 0.38 points with the intervals 2 to 10). With the limits of t0 it also finds less (`nine` with `full` at interval 10: 0.33, 0.39 and 0.43 against 0.37, 0.41 and 0.44); at equal shares the two are within 0.002 up to interval 10, and without a renewal after t0 `median` finds 0.014 less at 10^4 and 10^6 t0.
- As in E17.10 the running sum carries the excess (0.57 to 1.56 % alone at 10^4 t0 from interval 2 to 100, the sum of squares 0.45 to 0.55 %).
- Together with E17.10: the two networks differ. In the transformer interval 4 already costs 3.3 to 4.7 points of accuracy and leaves the band nearly as it was. In the ResNet-18 interval 4 costs no accuracy that is told from zero, but `nine` falls by 0.022 at 10^2 t0; one renewal per decade costs 2.0 points at that age, `nine` falls by 0.076, and `quarter` reports 0.67 % in place of 0.35 %. In the transformer `quarter` reports less than 1 % of the healthy windows up to one renewal per decade (at most 0.45 %, 0.29 to 0.81). In the ResNet-18 the estimate is below 1 % (at most 0.67 %) and its interval is not (0.35 to 1.17), so it stays open, as in the stage or kind of matrix with the most (last stage of the ResNet-18 1.07 %, 0.35 to 2.07; `qkv` 0.71 %, 0.33 to 1.46).
- Limits: as in E17.10. The layers take their factors from the same probe reads; a network that is kept accurate by other means was not simulated. 500 images, the same on every chip. The intervals of the accuracy draw the images anew, not the chips; at interval 4 every chip loses accuracy at every age.
