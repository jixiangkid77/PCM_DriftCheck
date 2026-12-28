# E18.1 protocol: what one fault costs in the vision transformer, and how much of it the check reports

Plan: `experiments/E18.1/E18_1_config.py`; code: `experiments/E18.1/E18_1_fault_cost.py`, which runs the network of `experiments/E18/E18_second_network.py`; independent check: `experiments/E18.1/independent/e181_check.py`. Network, chips, tiles, renewals, fault sites, windows and limits are those of the formal run of E18. No array is simulated again.

## Why
- E14.7 and E14.8 found that few single faults cost the ResNet-18 more than one point of accuracy, and that the band reports nearly all of these. A transformer has attention, only 65 tokens and one class token at the end. Which faults cost accuracy there, and does the band report them?

## Definitions
- **Faults**: the eight chips of the evaluation of E18, 84 tiles each, 10^4 t0 after the renewal at half the age, one fault at a time in the column that E18 gave to the tile on that chip. Bit 7, 6, 5 or 4 of the 8-bit two's complement code of the converter stuck at 0 or 1, or the data line of one polarity open (the devices of polarity `pol` no longer count: 0 the positive ones). 6048 cases.
- Two of these faults can be one. A bit stuck at 0 and the same bit stuck at 1 differ by a constant in the outputs of the column. In the columns of qkv that hold the keys such a constant falls out of the softmax, so both cost the same. This concerns 81 of the 192 sites in qkv, 324 pairs of cases.
- **Floor**: bit 0 stuck at 1 in the same columns, in every tile of chip 0 and in the tiles 0, 8, 16, .. of the others (161 cases). It moves about half of the codes of one column by one step and stands for a fault without any cost. Its losses show the scatter, and the offset of a chip: images whose two best scores are nearly equal change sides easily, and the pass without a fault is one draw among them.
- **Loss**: images right without the fault and wrong with it, minus the reverse, in points of accuracy. The sum of the two is the number of images changed.
- **First look**: the first 250 of the 500 images in use of E18, every case. **Second look**: 2000 further images, the next ones of E18's permutation. It is taken by every case that loses at least 2 of the 250 or lowers the lead of the right class by more than 0.03 on average, by every **hidden** case of the chips 0 and 1, and by the floor. Hidden is a case that `law` reports in less than half of its runs of 1000 inferences, with the limits of t0 or with `matched`.
- **Harmful**: a case that took the second look because of its loss or its lead and loses more than 20 of the 2000 images (one point). It is thus decided on images that had no part in selecting it, and what the check reports has no part in it either. A case that did not take the second look counts as not harmful, so the count is a lower one. `harmful_with_hidden` adds the harmful ones among the hidden cases of the chips 0 and 1, where every hidden case was measured.
- `harmful_by_chance`: how many of the cases would be called harmful if none had any cost: binomial in the number of images that each changed, with the share of the wrong side among the images that the floor changes on the chip (0 if it changes none). `harmful_sure`: loss minus 1.96 standard errors above 0.5 points, the standard error in images being the root of the images changed minus loss squared over 2000. The thresholds 0.5 and 2 points are given beside it.
- **Change of the lead**: the score of the right class minus the best of the others, with the fault minus without it, mean over the images of the first look. Every image counts in it, not only those that change sides.
- **Reports**: the windows of E18 for the same tile, chip and fault. A case is reported in the share of its 80 windows of 100 inferences above a limit, and in the share of its 8 runs of 1000 with one such window or more. Group with the fault only.
- **Rules**: `constant`, `law` (main) and `median` of E18. Limits `t0`: the limits `full` of E18 per kind of matrix. `matched`: one factor per kind on both limits so that 1 % of the healthy windows, or 5 % of the healthy runs of ten windows, are reported at this age (all eight chips of E18; the factor counts squared on the sum of squares). In the replicates it is set again over the limits of the sample.

## Tables
- `coverage.csv`: reports of the harmful, the other and all cases and of the healthy groups, every case counts once. `harmful_drawn_again`: harmful decided anew in every replicate. All these sets hold only cases selected by loss or lead, except `harmful_with_hidden`.
- `rest.csv`, chips 0 and 1: cases that a rule reports in less than half of their runs of 1000, how many of them are harmful, their largest and mean loss in the second look, beside the mean loss of the floor (mean of the two chips). For `constant` and `median` some of them did not take it (`hidden_on_further_images`). `left`, all chips and cases: the mean of the loss in the first look times one minus the share of runs with a report.
- In `rest.csv`, `faults.csv` and `kinds.csv` the counts of harmful cases take in every case that took the second look, for whatever reason.
- `faults.csv`, `kinds.csv`: per fault, with the floor, and per kind of matrix without it. Mean loss and change of the lead come from the first look, which every case took; the largest loss and the images changed from the second one. `cases.csv`: every case. `accuracy.csv`: per chip the images right without a fault, the mean loss of the floor in the second look and of all faults in the first.
- **Intervals**: percentile, 1000 replicates. Tiles drawn anew within every kind of matrix with the limits set again (`SeedSequence([20261380, 11, 0])` for development tiles, `[20261380, 11, 1]`), and for losses the images (multinomial, `[20261380, 12]`, first the 250, then the 2000, the same draw for every chip). Chips are not drawn anew; harmful and hidden cases are kept. Replicates without a case of a set are left out and counted (`undefined`); with more than 5 % of them no interval is given. Two-sided p from the replicates, at least 2 / 1000; differences are rounded to seven digits first, and one of zero counts on both sides.

## Primary claims (harmful cases, Holm over the four)
- P1: windows of 100, limits of t0, `law` minus `constant`. P2: the same with `matched`. P3: `matched`, `median` minus `law`.
- P4: `law`, limits of t0, windows of 100, harmful minus the other cases. This is a statement about the mix: faults of the high bits cost more and are seen more easily.

## Checks
- R0: the classes without a fault equal those of E18. R1: in every batch one case, in turn of another matrix, is run once more as a whole pass, and the scores equal those of the pass resumed at its block. R2: one batch computed again, every record equal. R4: the input files are unchanged at the end of the run.
- R3: the independent check carries cases of every kind and fault through a network of its own, compares classes and leads, and computes every table with its intervals from the records.

## Known before the run
- A pilot on chip 3 of the evaluation of E18 (one of the eight chips here), all 84 tiles and faults, on 200 of the further images: 0.72 of the images right without a fault. The floor changed 2 of the 200, bit 7 4 to 5, an open data line 2. Six faults lost more than 2 % of the images, all of bit 7 or 6 and three of them in one tile of block 0; 15 lost more than 1 %, where 54 would do so by chance if both sides were alike. The mean loss of every class of faults and of the floor was about -0.3 points, the offset of the chip.
- After it the first look was cut to 250 images and extended from three to eight chips, the lead was added to the selection, and hidden cases take the second look on two chips.
- From the records of E18 at 10^4 t0: `law` reports 0.40 of the 6048 cases in less than half of their runs of 1000 with the limits of t0, `constant` 0.63 (at equal shares 0.42 and 0.47). 655 cases of the chips 0 and 1 are hidden. `constant` misses about 0.4 of the cases with bit 6 stuck in this sense, `law` 0.01 to 0.02.
- Short runs with another run of E18 (blocks 0, 5 and 11, two chips, 100 images in each look) served to test code and check.

## Record
- Formal run `20261228_0551` (frozen at commit 100ce84), in four parts with `--resume`, 28 300 s together. Outputs in `results/E18.1/20261228_0551/`, log `logs/E18.1/E18.1_20261228_0551.log`. The short run of the code and its check passed.
- R0 PASS, all 2000 classes. R1 PASS, 360 of 360 batches. R2 PASS. R4 PASS. R3 (`e181_check.py`): PASS. It carried 743 cases on four chips through a network of its own and computed every table, interval and claim from the records.
- Without a fault 0.706 of the 2000 further images are right (0.694 to 0.722 over the chips). 2332 cases took the second look because of their loss or lead, 493 more as hidden cases of the chips 0 and 1.
- **Primary claims** (225 harmful cases, Holm over four, p at most): P1 windows of 100, limits of t0, `law` minus `constant` +0.136 (+0.109 to +0.165), p 0.008. P2 the same at equal healthy shares +0.024 (+0.011 to +0.043), p 0.008. P3 at equal shares, `median` minus `law` +0.002 (-0.005 to +0.010), p 0.60: no difference found. P4 `law`, limits of t0, harmful minus the other cases +0.508 (+0.468 to +0.546), p 0.008.

| one fault, 10^4 t0 | cases | second look | images changed, of 2000 | mean loss, first look (points) | harmful | by chance | sure | largest loss (points) | `law`, limits of t0: windows of 100; runs of 1000 |
|---|---|---|---|---|---|---|---|---|---|
| data line open | 672 | 313 | 27 | +0.28 | 0 | 0.5 | 0 | 0.60 | 0.014; 0.098 |
| bit 7 at 0 | 672 | 393 | 59 | +0.71 | 83 | 14.1 | 50 | 7.45 | 0.967; 0.999 |
| bit 7 at 1 | 672 | 350 | 59 | +0.67 | 72 | 12.5 | 51 | 10.60 | 0.974; 1.000 |
| bit 6 at 0 | 672 | 258 | 40 | +0.40 | 13 | 2.7 | 10 | 6.60 | 0.710; 0.966 |
| bit 6 at 1 | 672 | 315 | 47 | +0.52 | 38 | 5.7 | 26 | 4.90 | 0.708; 0.978 |
| bit 5 at 0 | 672 | 273 | 31 | +0.33 | 4 | 0.9 | 3 | 2.20 | 0.150; 0.527 |
| bit 5 at 1 | 672 | 304 | 35 | +0.36 | 12 | 1.7 | 6 | 2.75 | 0.146; 0.488 |
| bit 4 at 0 | 672 | 302 | 27 | +0.26 | 1 | 0.4 | 1 | 1.35 | 0.025; 0.151 |
| bit 4 at 1 | 672 | 317 | 28 | +0.29 | 2 | 0.5 | 0 | 1.15 | 0.025; 0.139 |
| floor, bit 0 at 1 | 161 | 161 | 20 | +0.24 | 0 | 0.0 | 0 | 0.70 |  |

| reported | `constant` | `law` | `median` |
|---|---|---|---|
| limits of t0, windows of 100: harmful cases (225) | 0.766 (0.719 to 0.813) | 0.903 (0.871 to 0.936) | 0.898 (0.867 to 0.930) |
| limits of t0, windows of 100: sure ones (147) | 0.808 (0.769 to 0.859) | 0.928 (0.908 to 0.953) | 0.927 (0.909 to 0.952) |
| limits of t0, windows of 100: loss above 2 points (77) | 0.876 (0.814 to 0.948) | 0.959 (0.919 to 0.993) | 0.962 (0.929 to 0.992) |
| limits of t0, windows of 100: other cases (5823) | 0.227 (0.211 to 0.249) | 0.394 (0.373 to 0.422) | 0.387 (0.368 to 0.415) |
| limits of t0, windows of 100: healthy groups | 0.001 (0.000 to 0.002) | 0.008 (0.006 to 0.012) | 0.007 (0.005 to 0.011) |
| limits of t0, runs of 1000: harmful cases (225) | 0.892 (0.862 to 0.928) | 0.984 (0.968 to 0.998) | 0.976 (0.960 to 0.993) |
| limits of t0, runs of 1000: sure ones (147) | 0.921 (0.889 to 0.953) | 0.997 (0.985 to 1.000) | 0.996 (0.988 to 1.000) |
| limits of t0, runs of 1000: loss above 2 points (77) | 0.968 (0.925 to 0.998) | 1.000 (0.998 to 1.000) | 1.000 (1.000 to 1.000) |
| limits of t0, runs of 1000: other cases (5823) | 0.347 (0.324 to 0.382) | 0.579 (0.548 to 0.621) | 0.569 (0.539 to 0.613) |
| limits of t0, runs of 1000: healthy groups | 0.007 (0.003 to 0.013) | 0.063 (0.047 to 0.093) | 0.058 (0.042 to 0.085) |
| equal healthy shares, windows of 100: harmful cases (225) | 0.884 (0.837 to 0.928) | 0.908 (0.871 to 0.945) | 0.910 (0.876 to 0.944) |
| equal healthy shares, windows of 100: sure ones (147) | 0.916 (0.876 to 0.953) | 0.933 (0.909 to 0.962) | 0.939 (0.917 to 0.965) |
| equal healthy shares, windows of 100: loss above 2 points (77) | 0.957 (0.897 to 0.992) | 0.962 (0.915 to 0.993) | 0.968 (0.932 to 0.993) |
| equal healthy shares, windows of 100: other cases (5823) | 0.374 (0.357 to 0.392) | 0.414 (0.401 to 0.429) | 0.414 (0.401 to 0.429) |
| equal healthy shares, runs of 1000: harmful cases (225) | 0.954 (0.930 to 0.982) | 0.979 (0.960 to 0.994) | 0.972 (0.954 to 0.990) |
| equal healthy shares, runs of 1000: sure ones (147) | 0.976 (0.952 to 0.998) | 0.992 (0.981 to 0.999) | 0.994 (0.984 to 1.000) |
| equal healthy shares, runs of 1000: loss above 2 points (77) | 0.998 (0.974 to 1.000) | 0.998 (0.989 to 1.000) | 1.000 (1.000 to 1.000) |
| equal healthy shares, runs of 1000: other cases (5823) | 0.521 (0.505 to 0.539) | 0.561 (0.551 to 0.576) | 0.564 (0.552 to 0.577) |

| chips 0 and 1, reported in less than half of the runs of 1000 | cases of 1512 | of these in the second look | harmful | largest loss (points) | mean loss (points) |
|---|---|---|---|---|---|
| `constant`, limits of t0 | 970 | 747 | 5 | 2.25 | -0.062 (-0.274 to +0.145) |
| `constant`, equal shares | 702 | 640 | 3 | 1.70 | -0.079 (-0.291 to +0.126) |
| `law`, limits of t0 | 612 | 612 | 1 | 1.15 | -0.088 (-0.299 to +0.123) |
| `law`, equal shares | 642 | 642 | 1 | 1.15 | -0.085 (-0.294 to +0.120) |
| `median`, limits of t0 | 628 | 615 | 1 | 1.15 | -0.084 (-0.292 to +0.124) |
| `median`, equal shares | 636 | 624 | 1 | 1.15 | -0.086 (-0.296 to +0.120) |

- **At least 225 of the 6048 cases lose more than one point on the 2000 further images.** They lie in 138 of the 672 columns. 155 are of bit 7, 51 of bit 6, 16 of bit 5 and three of bit 4. No open data line is among them. The worst case loses 10.6 points (bit 7 at 1, qkv of block 0). 13 lose more than five points.
- **77 cases lose more than two points**, where about one is expected by chance. At one point chance has a larger part. If no fault had any cost, about 39 of the measured cases would still be above it, 24 of them on chip 2 and 8 on chip 6, where the floor also changes more images from right to wrong. The images that the floor changes are few, so this number is rough: with both directions alike it would be 7. It is not the number of false cases among the 225. With the mean loss of the floor on the chip taken away it is 207 cases above one point and 77 above two. For 147 cases the loss is above half a point at the 95 % level, where 10 are expected by chance.
- **Most of them are in the first blocks**: 98 in block 0 (19 % of its cases), 69 in the blocks 1 to 3 (5 %), 58 in the blocks 4 to 11 (1.4 %). By kind of matrix it is 10 % of the cases in the projection after the attention and 2.5 to 3.0 % in the other three.
- **The band reports the harmful cases.** With the limits of t0 `law` reports them in 0.903 of the windows of 100 inferences and in 0.984 of the runs of 1000, 219 of the 225 in every run. The healthy groups are at 0.8 and 6.3 %. `constant` reports 0.766 and 0.892, 192 in every run, with healthy groups at 0.1 and 0.7 %. Of the runs with a case above two points `law` reports all, `constant` 0.968.
- These intervals keep the 225 cases. With the harmful cases decided anew in every replicate those of `law` are 0.780 to 0.927 and 0.885 to 0.994. At half a point (502 cases, 284 expected by chance) `law` reports 0.798 and 0.913.
- **At equal healthy shares the difference between the two is small.** It falls from +0.136 to +0.024 of the windows (P2) and from 0.092 to 0.025 of the runs. As in E18, the limits that `constant` keeps from t0 report only 0.1 % of the healthy windows at this age. They would have to be set again to find what the band finds.
- By bit, among the harmful cases, limits of t0: `law` reports 0.979, 0.858, 0.463 and 0.033 of the windows of 100 for the bits 7, 6, 5 and 4, and 1.000, 1.000, 0.922 and 0.208 of the runs of 1000. `constant` reports 1.000, 0.819, 0.242 and 0.000 of the runs.
- **What `law` does not report costs on average what the floor costs.** On the chips 0 and 1 it leaves 612 of the 1512 cases, all of them measured on the 2000 images. On chip 0 their mean loss is -0.15 points and their scatter 0.19, those of the 84 cases of the floor -0.13 and 0.19. On chip 1 it is -0.03 and 0.25, against -0.02 and 0.25 for 11 cases of the floor. One of the 612 is harmful (1.15 points), and the first look had already selected it. `constant` leaves 970; of the 747 that took the second look five are harmful, up to 2.25 points.
- On all chips three harmful cases are reported in less than half of the runs of 1000 by `law`, six by `median` and 23 by `constant`. The three lose 1.10 to 1.20 points, one of bit 5 and two of bit 4, all in block 0. On the chips 2 to 7 the first look did not select 1238 of the 1837 cases that `law` leaves, so their cost was not measured. On the chips 0 and 1 none of the 464 such cases was harmful.
- P4 is a statement about the mix. 206 of the 225 harmful cases are of bit 7 or 6, which `law` reports in 0.97 and 0.71 of all windows. Within one fault the difference is +0.065. No cause was tested.
- `left` in `rest.csv` holds the offset of the first look, where the floor alone loses 0.24 points. It is not used here.
