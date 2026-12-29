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
Formal run `20261229_2102` (frozen at commit c7978fd), 933 s. Outputs in `results/E17.13/20261229_2102/`, log `logs/E17.13/E17.13_20261229_2102.log`. The pipeline check of the code and its check passed.

- R0: the 80 rates of the full and half share equal those of E17.6 and E18, the 408 detection rates with the full share those of E17.9. R2 PASS. R4 PASS. R3 (`e1713_check.py`): PASS.
- **Reported windows of a group without a fault** (% over the network, 95 % interval) with a quarter of the share:

| network | width | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|---|
| ResNet-18 | law | 0.26 (0.16 to 0.48) | 0.35 (0.22 to 0.66) | 0.42 (0.28 to 0.73) | 0.54 (0.38 to 0.87) |
| | median | 0.26 (0.16 to 0.48) | 0.28 (0.19 to 0.49) | 0.40 (0.28 to 0.64) | 0.52 (0.35 to 0.82) |
| | constant | 0.23 (0.17 to 0.42) | 0.26 (0.16 to 0.64) | 1.20 (0.71 to 2.42) | 2.61 (1.55 to 4.77) |
| transformer | law | 0.14 (0.10 to 0.28) | 0.17 (0.11 to 0.32) | 0.20 (0.13 to 0.37) | 0.36 (0.23 to 0.63) |
| | median | 0.14 (0.10 to 0.28) | 0.13 (0.08 to 0.24) | 0.17 (0.11 to 0.32) | 0.34 (0.21 to 0.61) |
| | constant | 0.16 (0.11 to 0.28) | 0.02 (0.01 to 0.05) | 0.02 (0.01 to 0.06) | 0.04 (0.02 to 0.09) |

  1 % is kept over the network at every age in both networks with the law, the median and the measured width. The constant tolerance exceeds it in the ResNet-18 at 10^6 t0 and leaves it open at 10^4 t0. This holds for the network as a whole: single stages of the ResNet-18 stay open (up to 0.80 %, 0.39 to 1.37, stage 3 at 10^6 t0), and so does `qkv` at 10^6 t0 (0.55 %, 0.22 to 1.13). With the full share the law exceeds 1 % in the ResNet-18 from 10^4 t0 on (1.42 and 1.62 %) and in the transformer at 10^6 t0 (1.38 %).
- **Tiles and images**, law and quarter share: a tile of the ResNet-18 reports in 1.75, 2.13, 2.65 and 3.36 % of its windows, one of the transformer in 1.05, 1.28, 1.47 and 2.72 %. Per image 7.3, 9.9, 12.1 and 15.5 false reports in the ResNet-18 (of 2847 group windows), 3.0, 3.6, 4.1 and 7.4 in the transformer (of 2059). Their verification takes at most 0.05 and 0.03 % of the products of the network.
- **Spread over the groups** (`groups.csv`), ResNet-18, law, quarter: 93, 92, 89 and 87 % of the 6784 groups never report in their 80 windows. At 10^4 t0 0.9 % of the groups report in more than a tenth of their windows and make 37 % of all reports; the largest share of one group is 0.58. In the transformer 90 to 92 % never report. A false report returns in the same few groups, so the mean rate describes the network and not a single group.
- **Fault classes** (`nine.csv`, `detection.csv`), ResNet-18, mean over the nine faults of E15 at 10^2, 10^4 and 10^6 t0:

| width | fault after the renewal, full share | quarter share | fault before the renewal, quarter share |
|---|---|---|---|
| law | 0.653, 0.660, 0.654 | 0.578, 0.587, 0.584 | 0.504, 0.526, 0.534 |
| median | 0.643, 0.657, 0.655 | 0.569, 0.584, 0.584 | 0.487, 0.513, 0.521 |
| measured | 0.644, 0.657, 0.653 | 0.571, 0.584, 0.583 | 0.182, 0.187, 0.192 |
| constant | 0.476, 0.485, 0.499 | 0.423, 0.431, 0.443 | no renewal |

  The smaller share costs the law 0.070 to 0.075 of detection. At 10^4 t0 bits 7 and 6 of a converter stay at 0.87 to 0.99 and the open checksum line at 0.997; the weak faults lose most: bit 5 at 1 from 0.56 to 0.42, an open data line from 0.41 to 0.28, bit 4 at 1 from 0.14 to 0.06. An open data line that was there before the renewal is reported in at most 0.003 of the windows at this age, no more often than a sound group, with every width. An open checksum line that was there before is reported in 0.37 of the windows, and lines and devices of low weight (`data_short`, `gain_5`, `word_line_open` and others) are not detected with either share.
- **Shared converters** (`shared.csv`, 976 arrays, quarter share), windows of a tile with at least one report, mean over the bits at 10^4 t0; windows of a group in brackets:

| columns on the converter | law, after | law, before | median, after | median, before | capped, after | capped, before |
|---|---|---|---|---|---|---|
| one of every group | 0.84 (0.63) | 0.80 (0.59) | 0.84 (0.62) | 0.46 (0.10) | 0.84 (0.62) | 0.74 (0.53) |
| all of the tile | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.82 (0.59) | 1.00 (1.00) | 1.00 (1.00) |
| all checksum columns | 1.00 (0.97) | 1.00 (0.98) | 1.00 (0.97) | 0.63 (0.12) | 1.00 (0.97) | 1.00 (0.98) |

  As in E17.8 the median alone takes a fault of all groups that was there before the renewal for the spread of the devices; the cap or the law prevents this. Bit 4 at 1 is seen by a tile in 0.27 to 0.35 of the windows with the law if the converter serves one column of every group.
- Limits: no new draws; the ResNet-18 has 16 chips, the transformer 8. The quarter was chosen in E16.5 after the rates on the chips 4 to 12 were known, five of which are among the 16 here; that Record gives the rates on the chips 16 to 23, which had no part in the choice (at most 0.52 % with the law). The intervals of the shared converters leave out the uncertainty of the limits.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
