# E17.5 protocol: the terms of the variance law with a probe, and the product that it leaves out

Plan: `experiments/E17.5/E17_5_config.py`; code: `experiments/E17.5/E17_5_terms.py`; independent check: `experiments/E17.5/independent/e175_check.py`. Tiles, probes, converter steps and stored inputs are those of E17 (first chip, arm `timed`).

## Why
- With a probe the residual that the band judges has three parts: the row defects weighted by x - a p, the change of the probe residual since the renewal times a, and the rounding. The law of E17.2 adds their mean squares. The first two share devices, so twice their mean product is missing. This run measures how large it is.

## Definitions
- **Applied values** z = x - a p, a = sum(x) / sum(p), over the 768 stored inputs of a tile at the renewal of that age. **Change**: residual of the probe at the age t minus that at t/2 (at t0 for the first), each in its own read state.
- **Terms** (`terms.csv`), mean over the inputs, the groups of the tile and 64 modelled arrays per tile and age: `applied`, `read_state` (a^2 times the squared change), `rounding`, `product` (twice the mean product of the first two). `width_change`: root of one plus the product over the sum of the other three, minus one.
- **Summary** (`summary.csv`): shares of the three terms and the change of the width, mean over the 61 tiles with a percentile interval (1000 replicates of the tiles), and the tiles with the smallest and the largest change. Ages 1, 10^2, 10^4, 10^6 t0.

## Checks
- R2: the first tile computed again, every term equal. R3: the independent check rebuilds the terms of three tiles input by input and both tables with the intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- p is close to the mean input of the tile, so the applied values are nearly uncorrelated with a and the product should be small. A trial with 16 arrays on 21 tiles gave at most 5 % of the law on a single tile. The smoke run (four tiles, eight arrays) changed the width by -0.7 to +1.9 %.

## Record
- Formal run `20261225_1629` (frozen at commit df515ce), 76 s in one segment. Outputs in `results/E17.5/20261225_1629/`, log `logs/E17.5/E17.5_20261225_1629.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e175_check.py`): every item agrees, PASS. R4 PASS.

| t/t0 | share `applied` | share `read_state` | share `rounding` | change of the width by the product, mean of the tiles (%) | single tiles (%) |
|---|---|---|---|---|---|
| 1 | 0.896 | 0.095 | 0.008 | +0.06 (-0.04 to +0.16) | -0.8 to +2.3 |
| 10^2 | 0.891 | 0.098 | 0.011 | +0.04 (-0.05 to +0.14) | -0.9 to +1.6 |
| 10^4 | 0.915 | 0.074 | 0.012 | +0.07 (-0.01 to +0.15) | -0.7 to +0.9 |
| 10^6 | 0.935 | 0.054 | 0.011 | +0.02 (-0.06 to +0.10) | -1.0 to +0.6 |

- The product changes the width by less than 0.1 % on average and by at most 2.3 % on a single tile. It can be left out of the law.
