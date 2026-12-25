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
