# E17.8 protocol: a fault that reaches every group of a tile

Plan: `experiments/E17.8/E17_8_config.py`; code: `experiments/E17.8/E17_8_shared_converter.py`; independent check: `experiments/E17.8/independent/e178_check.py`. Arrays, inputs, renewals, read states, sites, windows and limits are those of E17.2 (chips 8 to 15, all 61 tiles, centre at the probe).

## Why
- E17.7 found that the median of the measured growth of the groups of a tile gives as good a width as the variance law, without a device model, as long as a fault sits in one group. Where many columns share one converter, a fault of the converter reaches several groups at once, or all of them. If it is there at the renewal, every measured spread contains it, and so does their median. A width that does not come from the renewal of the tile does not contain it: the law, the width of t0, or what other chips of the same age have shown. This experiment measures what that difference is worth, and whether a bound on the median from outside the tile keeps both properties.

## Definitions
- **Shared converter**: `across`, it serves one data column of every group (column j1 of E17.2's site, the same in every group). `tile`, it serves all data columns of the tile (64 in the first stage, 128 in the others). `checksum`, it serves all checksum columns of the tile (10 bits, a quarter of the step). A converter of 32 or 64 neighbouring columns reaches two or four whole groups (`tile` in `groups.csv`), one of up to 16 a single one, which is the case of E17.7; `across` is the layout with the columns of a converter spread over the groups. Data converters: bits 7 to 4 stuck at 0 or at 1 (`bits`: the mean over the eight), an offset of 8 steps (`offset_8`), a gain lower by 20 % (`gain_20`), an output of 0 (`data_dead`). Checksum converter: bits 9 to 6 stuck at 1 (`bits`: the mean over the four). The faults act as in E17.3, in every column that the converter serves.
- **Fault present** as in E17.3: `after` the last renewal, or `before` it, so that the probe read and the 256 test inferences contain it. `before` is a fault that is first met at a renewal, or one that was reported before it and stayed. The renewal is at half the age (10^2, 10^4, 10^6 t0). At t0 the arrays are without a fault in both cases; one that is there at t0 is not covered.
- **Width** over that of t0: `law`, `median` and `measured` as in E17.7. `t0`: 1. From the renewals of the chips 16 to 23 without a fault (E17.6), per stage, tiles alike (`references.csv`): `cap`, the smallest value of the median over the law that at most 1 % of them exceed, the three ages together; `typical` and `most`, the median of the median growth at the age, and the smallest value of it that at most 1 % exceed. `capped`: the smaller one of `median` and cap times `law`. `table`: `typical`, which needs no device model but chips that have aged as long. `capped_table`: the smaller one of `median` and `most`. In the second stage 1 % of the 56 renewals per age is none, and `most` is the largest value.
- **Windows** of 100 inferences: the larger one of the running sum over its limit and the root of the sum of squares over its limit, times the width of t0 over the width in use. Limits `t0`: those of E17 per stage, a window is reported above 1. A record holds the windows with the width of t0. `matched`, `matched_tile`: one factor per stage and age so that 1 % of the healthy windows of a group, or of a tile, are reported with this width on the chips 8 to 15 (E17.2, tiles alike); it stands in both columns of the row. `t0` and `table` are one number per stage and differ only with the limits of t0. `group`: share of the windows of a group, over all groups of the tile (all of them have the fault). `tile`: share of the windows in which at least one group is reported.
- `detection.csv`: tiles weighted by the tiles of their layer. `healthy.csv`: the same without a fault, over the network (tiles alike within a stage, stages by their group checks per image).
- `groups.csv`: the fault before the renewal in n of the K groups of a tile (K = 4 in the first stage, 8 in the others; `across` and `tile`), from the group of E17.2's site on, cyclic, the other groups without a fault: windows reported in the groups with the fault, `bits`, `matched`, tiles with that K weighted by the tiles of their layer. The mean over the tile that enters `measured` contains the groups with the fault. The median of an even number of groups is the mean of the two middle values, so half of the groups are already too many.
- **Comparison at the renewal** (`renewal.csv`): a tile is reported if the median exceeds cap times the law (`law`), or `most` (`table`). Share of the tiles, weighted as in `detection.csv`, for the chips 8 to 15 without a fault and with every fault (`bits`: the mean of the shares).
- **Changed conditions** (`conditions.csv`): the cases of E16.3 on chips 0 to 3 with every width and the limits of E17: healthy windows over the network, the nine faults of one column (new after the renewal), and the tiles that the comparison with the law reports, all 61 tiles, the last two weighted by the tiles of the layer. `cap`, `typical` and `most` stay those of the unchanged devices; at t0 there is no `table`. A shared converter under changed conditions is not covered.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage (`SeedSequence([20261340, 11, 0])`, changed conditions `[20261340, 12, 0]`), the matched factors set again in each, limits of E17 and the values of `references.csv` fixed. p values as in E12.8.

## Primary claims (10^4 t0, group windows, matched, fault before the renewal; Holm over the five)
- `law` minus `median`: P1 `across`, `bits`. P2 `tile`, `bits`. P3 `checksum`, `bits`.
- P4 `capped` minus `median`, `across`, `bits`. P5 `law`, `across`, `bits`, before minus after the renewal.

## Checks
- R0: in the group of E17.2's site a fault of `across` and of `checksum` gives the windows and mean squares of E17.3; the rows of `groups.csv` with the fault in every group give those of `detection.csv`; `law`, `median` and `measured` give the table of E17.7 under the changed conditions. R2: the first tile computed again, every record equal. R3: the independent check rebuilds all tiles on two of their chips with every case and age, and every table with its intervals. Smoke runs: two tiles per stage, 10^4 t0, 200 replicates, seed 20261349. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.7, 10^4 t0, matched, one group with the fault before the renewal, nine faults: 0.571 with the law, 0.559 with the median, 0.292 with the spread of the group.
- An exploration on 16 arrays (tiles 1, 6, 13, 18, 25, 36, 45, 55, chips 8 and 9) and smoke runs on 8 of the 61 tiles (chips 8 to 15). `capped`, the comparison at the renewal and the widths from other chips were added after the exploration and the first smoke run, so the claims confirm on all tiles what was seen on these. Last smoke run, 10^4 t0, `matched`, `bits`, fault before the renewal: `across` 0.64 with the law, 0.19 with the median, 0.58 capped, 0.18 measured, 0.64 with the table; `tile` 1.00, 0.71, 1.00, 0.76, 1.00; `checksum` 0.96, 0.16, 0.96, 0.09, 0.96. At matched limits the table is the width of t0, and it finds the same as the law. With the limits of t0 the width of t0 finds 0.57 of `across`, the table 0.68 and the law 0.67. The law needs no chips that have aged.
- The comparison with the law reported 0.94, 1.00 and 1.00 of the tiles with stuck bits and none without a fault, but 0.33 with an offset of 8 steps and 0.41 with a dead output in one column of every group, and none with a lower gain, which makes the spread smaller. On all 61 tiles without a fault it reports 0.7, 1.4 and 2.2 % at the three ages, the comparison with the table 1.4, 2.2 and 1.7 %.
- The table of the changed conditions does not depend on the tiles of the smoke run and is known. The comparison cannot tell a fault from devices or temperatures that depart from the law: at 10^4 t0 and without a fault it reports 0.61 of the tiles with the devices `pcmlike`, 0.47 after a renewal at 20 K below, 0.37 with noise of one step and 0.30 with the devices `hermes2`, against 0.001 without a change. Healthy windows with `hermes2` 3.55 % with the law, 1.56 % with the median, 1.65 % capped.

## Record
- Formal run `20261227_1406` (frozen at commit 78f93d2), 320 s. Outputs in `results/E17.8/20261227_1406/`, log `logs/E17.8/E17.8_20261227_1406.log`. The smoke run of the code and its check passed.
- R0 PASS (against the records of E17.3 a window differs by at most 1.5e-5, the rounding of 32 bits, and a mean square by 2e-15; `groups.csv` against `detection.csv` 3e-16; the table of E17.7 without a difference). R2 PASS. R4 PASS.
- R3 (`e178_check.py`, all 61 tiles): PASS after one amendment. The code of E17, which forms the window sums, ends them at 6e4, below the largest number of 16 bits. The protocol does not say so, and the check did not do it. Its first report, `independent_check_first.txt`, has 41 of the 99840 windows of one tile and no other difference. The check now ends its sums at the same value and counts them. In the run at most 1673 of 42 million windows can be touched, all more than 100 times over their limit: bit 9 of the checksum converter at 1 and bit 7 of the data converter, in five tiles. If all of them counted as reported with every width, no share in `detection.csv` would change by more than 0.0003, none of a mean over the bits by more than 0.0001. The windows without a fault are not touched.
- **Primary claims** (10^4 t0, group windows, matched, fault before the renewal, Holm over five, each p at most 0.010): `law` minus `median` P1 `across` +0.466 (+0.448 to +0.486), P2 `tile` +0.240 (+0.192 to +0.295), P3 `checksum` +0.804 (+0.772 to +0.834). P4 `capped` minus `median`, `across` +0.404 (+0.388 to +0.419). P5 `law`, `across`, before minus after the renewal -0.035 (-0.038 to -0.033).

| stuck bits, 10^4 t0, matched: group windows; tile windows | `law` | `median` | `capped` | `measured` | `t0`, `table` | `capped_table` |
|---|---|---|---|---|---|---|
| `across`, new | 0.679; 0.893 | 0.678; 0.892 | 0.677; 0.892 | 0.689; 0.901 | 0.672; 0.890 | 0.678; 0.892 |
| `across`, there before the renewal | 0.643; 0.863 | 0.177; 0.625 | 0.581; 0.805 | 0.177; 0.606 | 0.637; 0.858 | 0.552; 0.785 |
| `tile`, new | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 |
| `tile`, there before the renewal | 1.000; 1.000 | 0.760; 0.919 | 1.000; 1.000 | 0.810; 0.919 | 1.000; 1.000 | 1.000; 1.000 |
| `checksum`, new | 0.975; 1.000 | 0.975; 1.000 | 0.975; 1.000 | 0.975; 1.000 | 0.975; 1.000 | 0.975; 1.000 |
| `checksum`, there before the renewal | 0.980; 1.000 | 0.176; 0.747 | 0.979; 1.000 | 0.122; 0.539 | 0.980; 1.000 | 0.978; 1.000 |

| limits of t0, 10^4 t0: group windows | `law` | `median` | `capped` | `measured` | `t0` | `table` | `capped_table` |
|---|---|---|---|---|---|---|---|
| without a fault (%) | 1.45 | 1.34 | 1.34 | 0.92 | 0.58 | 1.76 | 1.35 |
| `across`, stuck bits, there before the renewal | 0.660 | 0.194 | 0.596 | 0.179 | 0.546 | 0.655 | 0.567 |
| `tile`, stuck bits, there before the renewal | 1.000 | 0.792 | 1.000 | 0.817 | 1.000 | 1.000 | 1.000 |
| `checksum`, stuck bits, there before the renewal | 0.980 | 0.191 | 0.979 | 0.124 | 0.979 | 0.980 | 0.978 |

| stuck bits, there before the renewal in n of the K groups, 10^4 t0, matched, n = 1 to K | `law` | `median` | `capped` |
|---|---|---|---|
| `across`, K = 4 | 0.45 0.45 0.44 0.44 | 0.42 0.10 0.01 0.00 | 0.42 0.33 0.31 0.31 |
| `across`, K = 8 | 0.65 0.65 0.65 0.65 0.65 0.65 0.65 0.65 | 0.63 0.62 0.60 0.45 0.27 0.23 0.20 0.18 | 0.63 0.62 0.61 0.59 0.59 0.59 0.59 0.59 |
| `tile`, K = 4 | 1.00 1.00 1.00 1.00 | 1.00 0.33 0.00 0.00 | 1.00 0.99 0.99 0.99 |
| `tile`, K = 8 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 0.99 0.88 0.84 0.80 0.78 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 |

| tiles reported by the comparison at the renewal | without a fault | `across` | `tile` | `checksum` |
|---|---|---|---|---|
| `law`, 10^2 t0 | 0.007 (0.000 to 0.023) | 0.929 | 1.000 | 1.000 |
| `law`, 10^4 t0 | 0.014 (0.000 to 0.034) | 0.923 | 1.000 | 1.000 |
| `law`, 10^6 t0 | 0.022 (0.004 to 0.052) | 0.925 | 1.000 | 1.000 |
| `table`, 10^2 t0 | 0.014 (0.001 to 0.041) | 0.901 | 1.000 | 1.000 |
| `table`, 10^4 t0 | 0.022 (0.003 to 0.049) | 0.839 | 1.000 | 1.000 |
| `table`, 10^6 t0 | 0.017 (0.001 to 0.043) | 0.794 | 1.000 | 1.000 |

- The other ages give the same picture (10^2 and 10^6 t0, computed from `records/`, every interval on the same side of zero): P1 +0.438 and +0.480, P2 +0.216 and +0.289, P3 +0.795 and +0.817, P4 +0.382 and +0.419, P5 -0.035 and -0.036.

| stuck bits, there before the renewal, 10^4 t0, matched, by stage (from `records/`) | groups per tile, tiles of the network | `across`: `law`; `median`; `capped` | `tile` | `checksum` |
|---|---|---|---|---|
| stage 1 | 4, 16 | 0.439; 0.004; 0.307 | 0.998; 0.000; 0.991 | 0.871; 0.022; 0.852 |
| stage 2 | 8, 31 | 0.470; 0.006; 0.380 | 1.000; 0.002; 1.000 | 0.922; 0.040; 0.918 |
| stage 3 | 8, 128 | 0.571; 0.051; 0.511 | 1.000; 0.342; 1.000 | 0.955; 0.113; 0.954 |
| stage 4 | 8, 512 | 0.678; 0.224; 0.619 | 1.000; 0.934; 1.000 | 0.993; 0.205; 0.992 |

- **The median loses a fault that reaches half of the groups or more.** A new fault is found equally well with every width. If the fault of a shared converter is there at the renewal, the median finds 0.177 of the windows of a group for a column of every group, where the law finds 0.643, and 0.176 against 0.980 for the checksum columns. Up to three of eight groups with the fault leave the median almost as it is. In the first stage a tile has four groups, and two are enough.
- **It is worst in the first two stages.** With the fault in all data columns the median finds 0.000 and 0.002 of the windows there, 0.342 in the third stage and 0.934 in the fourth, which has three quarters of the tiles and gives the mean of 0.760. The law finds 0.998 or more in every stage.
- **What is needed is a width that does not come from the renewal of the tile.** That holds at every age and in every stage. At equal healthy shares the law and the width of t0 find the same over the network: the difference for `across` is +0.001 (-0.004 to +0.004), +0.007 (-0.000 to +0.013) and +0.009 (-0.001 to +0.019) at the three ages. In the first two stages the law finds more: +0.038 (+0.013 to +0.069) and +0.029 (+0.008 to +0.045) at 10^4 t0, +0.070 (+0.008 to +0.123) and +0.038 (+0.013 to +0.051) at 10^6 t0 (from `records/`, not among the claims). With the limits of t0 the width of t0 is too wide after a renewal: it reports 0.43, 0.58 and 0.80 % of the healthy windows, 0.10 % in the fourth stage at 10^4 t0, and finds 0.546 of `across`. The law reports 1.17, 1.45 and 1.62 % and finds 0.660. A table of other chips of the same age finds 0.655 at 1.76 %. The law sets the width without chips that have aged as long.
- **The median capped by the law keeps most of both.** It finds 0.581, 1.000 and 0.979 of the three layouts, 0.307 against 0.439 of `across` in the first stage, and 0.670 against 0.827 of a dead output of all data columns. Under the changed conditions it stays near the median: healthy windows with `hermes2` 1.65 % (law 3.55, median 1.56), `cold_20_renewed` 1.90 % (4.78, 1.48), and at t0 `warm_20_renewed` 1.64 % (6.11, 0.90). A cap from other chips finds 0.552 of `across`. The cap was added after the exploration.
- **The centre comes from the renewal too.** A fault that is there at the renewal enters it with every width. A dead output of all data columns is found by the law in 0.991, 0.972 and 0.888 of the windows at the three ages if it is new, and in 0.951, 0.827 and 0.444 if it was there (median 0.017 at 10^4 t0). A lower gain in all data columns is found in 0.161 of the group windows and 0.585 of the tile windows if it is new, and in 0.002 and 0.016 if it was there. In one column of every group both stay hard to find: 0.070 and 0.009 new, 0.021 and 0.009 there before.
- **The comparison of the median with the law at the renewal** reports the tiles with stuck bits (0.923 of `across`, all of the other two) and a dead output of all data columns (1.000) at 1.4 % of the tiles without a fault. In one column of every group an offset of 8 steps is reported in 0.231 of the tiles and a dead output in 0.528, 0.204 and 0.082 at the three ages. A lower gain is not reported (0.002, 0.000). It cannot tell a fault from devices or temperatures that depart from the law. Without a fault it reports, at t0, 10^2 and 10^4 t0, 0.950, 0.706 and 0.074 of the tiles with `warm_20_renewed`, 0.000, 0.200 and 0.473 with `cold_20_renewed`, and at 10^4 t0 0.609 with `pcmlike`, 0.375 with `noise_1` and 0.298 with `hermes2`.
- Not covered: a converter that is faulty at t0, a shared converter under the changed conditions, and the loss of accuracy with a fault in every group.
- `records/*.npz` (windows and mean squares of every tile) are not in the history; they are attached to the releases of this repository.
