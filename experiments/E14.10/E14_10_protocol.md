# E14.10 protocol: faults that cost accuracy on twice as many chips, and their reports with smaller shares above the limits

Plan: `experiments/E14.10/E14_10_config.py`; code: `experiments/E14.10/E14_10_smaller_shares.py`, which runs the network of `experiments/E14.7/E14_7_accuracy_cost.py` and the own tiles of `experiments/E14.8/E14_8_same_devices.py`; independent check: `experiments/E14.10/independent/e1410_check.py`.

## Why
- E17.6 and E16.5 recommend limits at half or a quarter of the share, because the full share reports more than 1 % of the healthy windows at later ages. E14.8 and E18.1 gave the reports of the faults that cost accuracy only with the full share. The rate of false reports and the share of harmful faults that is reported have to be given for the same limits.
- In the ResNet-18 the harmful faults come from 488 arrays (E14.8), the faults of a row from 244 (E14.7). Chips are added for both.

## Definitions
- **ResNet-18**: chips 8 to 23, 61 tiles, 976 arrays, the nine faults of a column of E14.7 (8784 cases), 10^4 t0, new after the renewal, one at a time.
- **Losses**: chips 8 to 15 from E14.7 and E14.8. Chips 16 to 23 as in E14.7: every case on the 500 images in use, and every case that loses at least two of them on 2000 further images (positions 5628 to 7627 of E14's permutation). A fault is harmful above 1 point if it loses more than 20 of the 2000 further images, above 2 points if it loses more than 40. Applied to the chips 8 to 15 this rule finds 93 of the 100 faults above 1 point that E14.8 found, and 49 of the 50 above 2 points.
- On chip 16 every case also runs on the first 500 further images (the third look of E14.8) and goes on to all 2000 if it loses at least four of the 1000 images seen. On the chips 8 to 16 every case that `law` reports in less than half of its runs of 1000 inferences with the limits `quarter` runs on all 2000, so `rest.csv` has no selection on these nine chips.
- **Faults of a row** (word line open, bit 7 of an input code stuck at 1 or 0), which reach data and checksum columns alike: chips 8 to 11 from E14.7, 12 to 16 here with its first look and 2000 further images. `rows.csv`: mean loss on the images in use, the number above 1 and 2 points and the largest loss among those on all further images, 549 arrays. `row_cases.csv`: every case.
- **Reports in the ResNet-18**: the check on the tile of the chip itself (`own` of E14.8), 80 windows of 100 inferences in 8 runs. Rules `constant`, `law` (main) and `median` of E14.7.
- **Transformer**: faults and losses of E18.1 (84 tiles, chips 0 to 7, 6048 cases of the same nine faults), and the windows of E18 at 10^4 t0.
- **Limits** per stage or kind from the development arrays of that network at t0: `full`, 0.5 % of the healthy windows above each of the two limits, `half` 0.25 % and `quarter` 0.125 %. `matched`: one factor per stage or kind on the width, so that with the limits `full` 1 % of the healthy windows, or 5 % of the healthy runs of ten windows, are reported on the evaluated arrays; in a replicate the factor is set again on the limits of the sample.
- `coverage.csv`: share of the windows (100 inferences) or of the runs of ten windows (1000) with a report, mean over the harmful faults or over every fault, each case counting once. `every_time` and `less_than_half` count the faults that are reported in all, or in less than half, of their windows or runs. In the ResNet-18 also for the earlier and the new chips alone.
- `healthy.csv`: healthy windows, and runs of ten windows, with a report over the network, tiles alike within a stage or kind and these weighted by their group checks per image. A run of ten windows of one group.
- `rest.csv`: faults that are reported in less than half of their runs of 1000 (`hidden`): how many of them were run on further images and on all 2000, how many are above 1 and 2 points, the largest loss of those on all images, and their mean loss where every one of them was run on further images. In the ResNet-18 on the chips 8 to 16. For `constant` and `median`, and for faults of the transformer that are hidden with a smaller share only, not every hidden fault has all 2000 images, and the number above 1 point is a lower bound; where some have none, the mean is left out.
- `sizes.csv`: share reported with `half` and `quarter` minus that with `full`, for both networks, every rule and both lengths, faults above 1 and 2 points. These are sizes and no tests: the limits of a smaller share are never lower, so the difference cannot be positive.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage or kind with the limits set again (`SeedSequence([20261370, 11, network, 0])` for the development tiles, `[20261370, 11, network, 1]`; network 0 is the ResNet-18; faults of a row `[20261370, 11, 2]`). Which faults are harmful or hidden is kept. A replicate without a fault of the set is left out and counted (`undefined`); if there are more than 5 %, no interval is given.

## Primary claims (faults above 1 point, windows of 100, `law` minus `constant`; Holm over the four)
- P1 ResNet-18 and P2 transformer: `matched`, equal shares of the healthy windows.
- P3 ResNet-18 and P4 transformer: `quarter`. The two rules then report different shares of the healthy windows (`healthy.csv`).

## Checks
- R0: with the share `full` the reports of every case on the chips 8 to 15 equal `cases.csv` of E14.8, and those of the transformer equal `cases.csv` of E18.1; the losses of the harmful faults of E14.8 are the same. R1: in every batch one case is run once more as a whole pass. R2: three own tiles computed again, every record equal. R3: the independent check carries cases on two new chips through a network of its own, and computes every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.8 (chips 8 to 15, 100 harmful faults, `law`, `full`, own tile): 0.973 of the windows of the harmful faults, 0.98 and 0.90 over all faults with bit 7 at 0 and with bit 6 at 1; `matched`, `law` minus `constant` +0.173. E18.1 (225 harmful faults): 0.903 of the windows and 0.984 of the runs. E17.6, `law` at 10^4 t0: healthy windows 1.42 % with `full` and 0.78 % with `half`, the nine faults 0.66 and 0.62.
- Smoke run (11 tiles, one new chip, 100 further images in the ResNet-18). The transformer needs no new simulation and is complete in it, so its rows, P2 and P4 are known (100 replicates): at equal shares the band reports the 225 faults in 0.908 of the windows and the constant tolerance in 0.884 (+0.024, 0.012 to 0.045), with `quarter` in 0.840 and 0.671 (+0.168, 0.140 to 0.204); in runs of 1000 with `quarter` 0.942 and 0.848. On the 11 tiles of the ResNet-18, with faults above one image of 100, the shares with `quarter` were 0.05 below those with `full`. After it the claims were changed: the differences between the shares, which cannot be positive, moved to `sizes.csv`, and equal shares were added.

## Record
- Formal run `20261229_0444` (frozen at commit dae8334), in four segments (the first ended with the computer after 27 min, two of 7100 s, one of 5035 s; all but the first with `--resume`). Outputs in `results/E14.10/20261229_0444/`, log `logs/E14.10/E14.10_20261229_0444.log`. The smoke run of the code and its check passed.
- R0 PASS (reports with the full share as in E14.8 and E18.1 to 2.4e-8, no loss of a harmful fault of E14.8 differs). R1 PASS (890 of 890 batches). R2 PASS. R4 PASS. R3 (`e1410_check.py`): PASS. Every table with its intervals and the claims agree in both passes. In the first one (`independent_check_first.txt`) one of twelve kinds of fault was beyond its bound: with bit 6 at 0, two cases on each of two chips and 25 images each, the lead of the right class changed in the run by 0.937 of the change in the network of the check, where 1 within 0.059 was asked for. On all 500 images in use the same four cases give 0.990, so it was scatter of the rounding in a small sample. The check now judges a kind beyond its bound on all images in use. No record and no table changed.

| P (faults above 1 point, windows of 100, 10^4 t0) | `law` minus `constant` | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, 1 % of the healthy windows for both | +0.154 | 0.079 to 0.206 | 0.008 |
| P2 transformer, the same | +0.024 | 0.012 to 0.044 | 0.008 |
| P3 ResNet-18, limits `quarter` | +0.099 | 0.060 to 0.130 | 0.008 |
| P4 transformer, limits `quarter` | +0.168 | 0.136 to 0.204 | 0.008 |

P2 and P4 were known before the freeze, and P2 repeats P2 of E18.1 on the same records; their p values describe and do not test. Arrays that were not known enter P1 and P3 only, and half of those of P1 are the arrays of E14.8.

| reported, `law` | healthy windows (%), runs of 1000 (%) | above 1 point: windows; runs | above 2 points: windows; runs | every fault: windows; runs |
|---|---|---|---|---|
| ResNet-18, 976 arrays: faults | | 184 | 91 | 8784 |
| `full` | 1.33 (1.00 to 1.95), 7.6 | 0.971 (0.946 to 0.990); 0.997 | 0.995; 1.000 | 0.650; 0.802 |
| `half` | 0.74 (0.52 to 1.15), 4.6 | 0.958 (0.930 to 0.983); 0.986 | 0.991; 1.000 | 0.609; 0.755 |
| `quarter` | 0.40 (0.28 to 0.67), 2.6 | 0.947 (0.916 to 0.976); 0.976 (0.950 to 0.996) | 0.985; 1.000 | 0.573; 0.709 |
| `matched` | 1, 5 | 0.971 (0.950 to 0.990); 0.997 | 0.995; 1.000 | 0.633; 0.771 |
| transformer, 672 arrays: faults | | 225 | 77 | 6048 |
| `full` | 0.83 (0.59 to 1.30), 6.4 | 0.903 (0.872 to 0.936); 0.984 | 0.959; 1.000 | 0.413; 0.594 |
| `half` | 0.41 (0.28 to 0.70), 3.3 | 0.872 (0.835 to 0.910); 0.971 | 0.945; 0.997 | 0.372; 0.535 |
| `quarter` | 0.20 (0.13 to 0.38), 1.7 | 0.840 (0.800 to 0.883); 0.942 (0.913 to 0.971) | 0.929; 0.984 | 0.334; 0.484 |
| `matched` | 1, 5 | 0.908 (0.871 to 0.945); 0.979 | 0.962; 0.998 | 0.432; 0.576 |

| reported, `constant` | healthy windows (%), runs of 1000 (%) | above 1 point: windows; runs | above 2 points: windows; runs |
|---|---|---|---|
| ResNet-18, `full` | 2.95, 9.0 | 0.912; 0.949 | 0.957; 0.985 |
| ResNet-18, `quarter` | 1.11, 4.1 | 0.848; 0.897 | 0.895; 0.940 |
| ResNet-18, `matched` | 1, 5 | 0.817; 0.897 | 0.866; 0.937 |
| transformer, `full` | 0.10, 0.7 | 0.766; 0.892 | 0.876; 0.968 |
| transformer, `quarter` | 0.02, 0.2 | 0.671; 0.848 | 0.803; 0.938 |
| transformer, `matched` | 1, 5 | 0.884; 0.954 | 0.957; 0.998 |

| ResNet-18, chips 8 to 16: reported in less than half of the runs of 1000 | faults | on all 2000 images | above 1 point | largest loss (points) | mean loss (points) |
|---|---|---|---|---|---|
| `law`, `full` | 919 | 919 | 0 | 0.65 | -0.014 (-0.021 to -0.007) |
| `law`, `half` | 1168 | 1168 | 1 | 1.50 | -0.016 (-0.023 to -0.008) |
| `law`, `quarter` | 1397 | 1397 | 2 | 1.50 | -0.013 (-0.019 to -0.007) |
| `law`, `matched` | 1090 | 1090 | 0 | 0.65 | -0.017 (-0.023 to -0.010) |
| `constant`, `full` | 1849 | 1510 | 7 | 2.65 | -0.015 (-0.024 to -0.005) |
| `constant`, `quarter` | 2246 | 1733 | 11 | 2.90 | -0.013 (-0.023 to -0.002) |

| faults of a row, 549 arrays | mean loss on the images in use (points) | on all 2000 images | above 1 point | largest loss (points) |
|---|---|---|---|---|
| word line open | -0.008 (-0.017 to 0.003) | 17 | 0 | 0.30 |
| input bit 7 at 1 | 0.005 (-0.015 to 0.026) | 69 | 0 | 0.60 |
| input bit 7 at 0 | -0.012 (-0.019 to -0.005) | 2 | 0 | 0.00 |

The intervals of the mean losses in these two tables draw the tiles anew, not the images, and are too narrow for a statement on the accuracy. With the images drawn as well E14.8 found -0.017 (-0.057 to 0.023) for the hidden faults of eight of these chips. No mean loss here is told from zero.

- **On twice as many arrays the band reports the harmful faults as in E14.8**: 0.971 of the windows (0.973 on the chips 8 to 15, 0.969 on the new ones alone) and 0.997 of the runs of 1000 with `full`. At equal shares the lead over a constant tolerance is 0.154 (0.173 in E14.8); it is 0.148 on the new chips alone and 0.159 on the chips 8 to 15, since the factor is set on all 16.
- Most harmful faults are easy to see: 127 of the 184 are of bit 7, 43 of bit 6, 11 of bit 5 and 3 are open data lines; 119 lie in the first stage. In the transformer 155 of the 225 are of bit 7 and 51 of bit 6.
- **A quarter of the share costs little for bits 7 and 6 and much for bit 5.** The healthy windows reported fall from 1.33 to 0.40 % in the ResNet-18 and from 0.83 to 0.20 % in the transformer; of the harmful faults the band then reports 0.024 less of the windows (0.011 to 0.038) and 0.021 less of the runs in the ResNet-18, and 0.063 (0.046 to 0.080) and 0.042 less in the transformer. Of the faults above 2 points it reports 1.000 and 0.984 of the runs. The price is paid by bit 5: of the runs with a harmful fault of that bit the band reports 0.61 in place of 0.95 in the ResNet-18 (11 faults) and 0.52 in place of 0.92 in the transformer (16). Bit 7 stays at 1.00 in both networks, bit 6 at 1.00 and 0.95. The runs with a harmful fault and no report rise from 0.3 to 2.4 % and from 1.6 to 5.8 %. Over every fault, most of which cost nothing, the loss is 0.077 and 0.079 of the windows.
- In the ResNet-18 only `quarter` keeps the whole interval below 1 % of the healthy windows at this age, in the transformer `half` does as well.
- **What a quarter misses.** With `full` no fault that the band mostly misses costs more than 0.65 points on the nine chips where all of them ran on 2000 images. With `quarter` there are two above 1 point among 1397, up to 1.50 points. On all 16 chips four of the 184 harmful faults are reported in less than half of their runs of 1000 with `quarter`, none with `full`; all four are bit 5 stuck at 1 (1.05 to 1.50 points). In the transformer twelve of the 225 are, up to 2.75 points, eight of them in bit 5, three in bit 4 and one in bit 6; with `full` it is three, up to 1.20 points. With `median` one fault of 1.50 points is mostly missed already with `full`, three with `quarter`. Both counts are lower bounds: with `quarter` 1008 of the 1101 hidden faults on the chips 17 to 23 and 1677 of the 3129 in the transformer were not run on further images. For the same reason the shares with `quarter` are upper bounds. At the rate of the hidden faults that were measured (2 of 1397, 12 of 1452), which is too high for the others, the unmeasured ones hold one more harmful fault in the ResNet-18 and up to 14 in the transformer, where 0.942 of the runs would become 0.90.
- P3 and P4 compare unequal shares of healthy windows. In the ResNet-18 the constant tolerance reports more of them (1.11 against 0.40 %) and finds less; in the transformer it reports almost none (0.02 against 0.20 %), so most of P4 comes from the share, and P2, at equal shares, is the fair number. For the faults above 2 points the two rules are level in the transformer at equal shares (0.962 and 0.957 of the windows, 0.998 of the runs for both).
- `median` and `law` agree within 0.01 over all chips in every row of the harmful faults, limits and lengths but one (above 2 points in the transformer, `quarter`, runs: 0.997 against 0.984).
- **No fault of a row was found to cost more than 1 point.** 88 of the 1647 ran on all 2000 further images; the largest loss there is 0.60 points. The others lost at most one of the 500 images in use, or were looked at on 500 further images and dropped there.
- Limits: one age, one fault at a time, faults new after the renewal. The intervals keep the set of harmful faults; in E18.1 they became wider when it was decided anew (0.780 to 0.927 for `law`, `full`). Which faults are harmful is itself measured on 2000 images. In the transformer a part of the 225 are expected by chance (E18.1), those above 2 points hardly. On the chips 17 to 23 a harmful fault that lost fewer than two of the first 500 images was not looked for further. The factors of `matched` are set on the evaluated arrays.
