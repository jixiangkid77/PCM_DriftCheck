# E17.13 protocol: groups, tiles, images and all fault classes with limits at a quarter of the share

Plan: `experiments/E17.13/E17_13_config.py`; code: `experiments/E17.13/E17_13_quarter_share.py`; independent check: `experiments/E17.13/independent/e1713_check.py`. No new device draws: the records are those of E17 (limits), E17.2 and E17.6 (ResNet-18, chips 8 to 23, 976 arrays), E17.9 (34 fault classes on the same chips) and E18 (transformer, 672 arrays). The shared converters of E17.8 are computed again on the chips 8 to 23, since their records hold the windows over the limits of the full share only.

## Why
- E16.5, E17.11 and E18 recommend limits that a quarter of the share of E17 exceeds. How the false reports spread over the groups, what a tile reports and what an image costs (E17.6, E14.3), the 34 fault classes (E17.3, E17.9) and the converters that many columns share (E17.8) are tabulated for the full or half share, or at equal shares of healthy windows, only.

## Definitions
- **Limits**: per stage of the ResNet-18 and per kind of matrix of the transformer, quantiles of the healthy windows of the development arrays at t0: 0.5 % (`full`), 0.25 % (`half`) or 0.125 % (`quarter`) of them above each of the two window sums, for the centre at the probe and at zero.
- **Widths**: `law`, `median`, `measured`, `t0` (all with the probe) and `constant` (centre at zero, width of t0), as in E17.2, E17.7 and E17.9. `capped` (shared converters): the median, at most the cap of E17.8 times the law.
- `rates.csv`, windows of 100 inferences without a fault at 1, 10^2, 10^4 and 10^6 t0: share reported by a group; share of the windows of a tile in which one of its groups reports, beside the value for independent groups of the same mean rate; per stage or kind and over the network (tiles alike within a part, parts by their group windows per image). `one_percent`: `kept` if the interval of the groups ends at or below 1 %, `exceeded` if it starts above, else `open`. Per image: the group windows of all tiles of the network times the rate (the first convolution counts to the first stage, the classifier to the last; in the transformer the matrices of the blocks); products of the verification: 8 inferences of the 16 x 128 weights of the group per report, over the products of the network (`network.csv`).
- `groups.csv` and `histogram.csv`: reports of every group in its 80 windows, limits of the sample.
- `detection.csv`, `nine.csv`: share of the windows of the group with the fault that are reported, 34 classes, for a fault that appears after the last renewal or was there before it (then the probe and the test inferences contain it), at 10^2, 10^4 and 10^6 t0 with the full and the quarter share; tiles weighted by the tiles of their layer; `nine`: mean over the nine faults of E15 (data line open, bits 7 to 4 at 0 and at 1). `constant` has no renewal.
- `shared.csv`: E17.8's cases with the quarter share: share of the windows reported by a group, and by a tile.
- **Intervals**: 95 %, 1000 resamples of the development tiles (limits) and of the evaluation tiles, within a part. Shared converters: evaluation tiles only, limits of the sample.
- Descriptive, no test: the rates of the network with the three shares are known from E17.6, E17.11 and E18.

## Checks
- R0: the rates of the full and half share equal those of E17.6 and E18, the detection with the full share those of E17.9. R2: first tile of the shared converters computed again. R3: the independent check computes limits, rates, distributions and detection from the records with code of its own, and windows of the shared converters of some tiles from the arrays. R4: the input files are unchanged at the end of the run.

## Known before the run
- From the records: 0.26, 0.35, 0.42 and 0.54 % of the healthy windows with `law` and the quarter share in the ResNet-18, 0.14 to 0.36 % in the transformer (E17.11, E18). At 10^4 t0 about 89 % of the groups of the ResNet-18 never report.

## Record
