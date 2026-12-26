# E14.8 protocol: loss and report of a fault on the same devices, with every fault measured on further images

Plan: `experiments/E14.8/E14_8_config.py`; code: `experiments/E14.8/E14_8_same_devices.py`, which runs the network of `experiments/E14.7/E14_7_accuracy_cost.py`; independent check: `experiments/E14.8/independent/e148_check.py`. Faults, sites, chips, renewal, images and rules are those of E14.7.

## Why
- E14.7 found 93 of 4392 single faults that cost more than one point, and the band reports nearly all of them. Two things were left open. The loss of 3914 faults was measured only on the 500 images in use, among them 1020 of the 1077 faults that the band mostly misses, so nothing could be said about the largest loss among those. And the reports came from arrays with the weights and inputs of the tile but with other devices and another converter step than the chip on which the loss was measured.

## Definitions
- **Faults**: the 5124 cases of E14.7 (4392 of a column on chips 8 to 15, 732 of a row on chips 8 to 11), 10^4 t0, one at a time.
- **Loss**: images right without the fault and wrong with it, minus the reverse, on the 2000 further images of E14.7 (positions 5628 to 7627 of E14's permutation). The 524 cases of E14.7's second look have all of them. Every other case runs on the first 500 (**third look**). It goes on to all 2000 if it loses at least 0.4 % of the 1000 images seen so far (4 of the 500 in use and these 500), or if it is **hidden**, that is reported by `law` in less than half of its runs of 1000 inferences, with either limits, on either kind of array, or on the other arrays when the fault was there before the last renewal. A fault is **harmful** if it runs on all 2000 images and loses more than 20 of them (one point). A fault with a true cost of 1.2 points that is not hidden ends without all images in 2 to 8 % of the cases, depending on how many images it changes in both directions. A hidden fault always has all of them, so the count of harmful ones among the hidden faults is the more complete one. The thresholds 0.5 and 2 points are given beside it. The largest loss of many faults is the largest of noisy values: among 1100 faults without any cost it would be 0.35 to 0.75 points.
- **Arrays with the check** (`array`): `other`, those of E17.2 and E17.3, as in E14.7. `own`, the tile of the chip itself. Its data columns have the devices of the chip and, at the renewals (t0 and half the age) and in use, the read states of the chip (states 1, 5 and 6 of E17.2). Converter step and probe input are those of the network, one step per tile, one probe input per row of tiles, and the converter of the checksum column has a quarter of the step. The checksum devices and their read noise are those of the array of E17.2 with the same tile and chip. The read noise of the test inferences is, as in E17.2, 0.65 times that of the probe read plus sqrt(1 - 0.65^2) times an own draw of the array. The draws come in the order of E17.2: probe, own draw, use. Inputs, windows (80 of 100 inferences in 8 runs of 10), sites, statistics and the nine faults are those of E17.2.
- `before`: the other arrays with a fault that was already there at the last renewal (E17.3). The centre then contains the fault, and for `median` its mean square enters the width; `constant` takes nothing from the renewal.
- **Rules and limits**: `constant`, `law` (main) and `median` of E14.7. Limits `t0`: those of E17 per stage, set on development arrays with their own steps. The law takes step and probe input of the own tile; its 16 modelled arrays draw their noise at the four ages of E17.2 (`[20261277, 5, tile]`), of which two are used here. `matched`: one factor per stage on both limits so that 1 % of the healthy windows, or 5 % of the healthy runs of ten windows, are reported on the same kind of array at 10^4 t0.
- **Tables**: `coverage.csv`, `rest.csv` and `faults.csv` as in E14.7, with the kind of array; losses are means over the images on which a case ran, in a replicate over their resampled number. `largest_loss` and `largest_hidden` are taken over the cases with all 2000 images. For `before` the healthy groups and the factors of `matched` are those of `other`. `hidden_on_all_images`: how many of the hidden faults have all 2000 images. It is all of them for `law`; for `constant` and `median` the largest loss is that of those that have them. `tiles.csv`: converter steps, codes of the data columns on the own tile that differ from those in the network, and checksum codes at the end of the range. `before.csv`: the share of the harmful faults of this run that is reported on the other arrays when the fault is new and when it was there before the last renewal, limits of t0, for every class with a harmful fault.
- **Intervals**: percentile, 1000 replicates. Tiles are drawn anew within every stage with the limits set again (`SeedSequence([20261320, 11, 0])` for development tiles, `[20261320, 11, 1]`), and for losses the 2000 images (multinomial, `[20261320, 12]`, the same draw for every chip). Chips are not drawn anew; harmful and hidden faults are kept.

## Primary claims (harmful faults, every case counts once, Holm over the four)
- On the own tile: P1 windows of 100, `matched`, `law` minus `constant`. P2 the same, `median` minus `law`. P3 runs of 1000, `matched`, `law` minus `constant`.
- P4: `law`, limits of t0, windows of 100, own tile minus other arrays.

## Checks
- R0: the classes and leads without a fault on every batch equal those of E14.7 (the script fixes the code path of the matrix library, whose last digit decides sums at an edge). The codes of the data columns on the own tile equal those of the network for the same inputs, except where a sum lies at the edge between two codes. All faults alike on the other arrays give the values of E14.7.
- R1: in every batch one case is run once more as a whole pass, as in E14.7. R2: three own tiles computed again, every record equal.
- R3: the independent check rebuilds own tiles and cases with a network of its own, and every table with its intervals from the records and `partial/`. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.7: 93 harmful faults, reported by `law` with the limits of t0 in 0.946 of the windows and 0.984 of the runs, by `constant` at equal shares in 0.735 against 0.937 of the windows. 57 of the 1077 hidden faults were on all images, one of them harmful (1.05 points).
- From the records of E17.3 the same 93 faults, when they were there before the renewal, are reported in 0.926 of the windows and 0.962 of the runs; the two open data lines are then hardly reported.
- Smoke runs (11 tiles, 100 further images of the chips used here, 50 of them for the third look), before and after `before` was added to the hidden faults. The last: P1 +0.11 (0.00 to 0.23), P2 0.00 (-0.02 to 0.02), P3 +0.08 (0.00 to 0.20), P4 -0.01 (-0.03 to 0.04), with 25 faults over the threshold of one image. 43 of 77.8 million codes on the own tiles differ from those in the network.

## Record
- Formal run `20261227_0020` (frozen at commit a3135d2), in four segments (three of about 7100 s and one of 2284 s; all but the first with `--resume`). Outputs in `results/E14.8/20261227_0020/`, log `logs/E14.8/E14.8_20261227_0020.log`. The smoke run of the code and its check passed.
- R0 PASS (320 of 320 batches; 322 of 434 million codes on the own tiles differ from those in the network; the other arrays give the values of E14.7 to 5e-10). R1 PASS (320 of 320). R2 PASS. R4 PASS.
- R3 (`e148_check.py`): every table with its intervals and the claims agree, and so do the classes and leads with a fault (79 cases on two chips). PASS after part B of the check was changed; its first report is `independent_check_first.txt`. There 1 % of the mean squares and 2 % of the window sums on the own tiles differed. Two causes were found. (1) One probe input of layer3.1.conv1 lies at 83.4997 of its 8-bit steps in the check and just above 83.5 in the run, and one of layer3.1.conv2 falls to either side with the code path of the matrix library. One step in one of 128 probe inputs moves the centre a little on all eight chips. (2) A few test inferences at the renewals hold a sum within 2e-6 steps of the edge between two codes, and the width of t0 carries such a code into every window of the group. The check now takes the code path of the run and a probe input at an edge as in the run, compares the windows over the spread of the run, and asks for a sum within 1e-5 steps of an edge behind every value that still differs. It finds one for all of them (16 mean squares, 440 and 882 window sums). Two tolerances were set anew: the factor of the law 2e-4 (largest difference 1.2e-4), and one window of 351360 in the comparison with E14.7. Eleven errors planted in the records of the own tiles are found.
- **Primary claims** (own tile, 100 harmful faults, Holm over four, p at most): P1 windows of 100 at 1 % of the healthy windows, `law` minus `constant` +0.173 (+0.062 to +0.261), p 0.008. P2 `median` minus `law` -0.000 (-0.015 to +0.013), p 0.80: no difference found. P3 runs of 1000 at 5 % of the healthy runs, `law` minus `constant` +0.119 (+0.021 to +0.218), p 0.020. P4 `law`, limits of t0, windows of 100, own tile minus other arrays +0.036 (+0.015 to +0.060), p 0.008.

| one fault, 10^4 t0 | cases | on 2000 images | mean loss (points) | harmful | largest loss (points) | own tile, reported by `law`, 100 inferences | 1000 inferences | other arrays, 100; 1000 |
|---|---|---|---|---|---|---|---|---|
| bit 7 at 0 | 488 | 203 | 0.47 (0.29 to 0.68) | 71 | 17.35 | 0.98 | 0.99 | 0.97; 0.99 |
| bit 6 at 1 | 488 | 134 | 0.07 (-0.05 to 0.19) | 20 | 11.95 | 0.90 | 0.97 | 0.84; 0.94 |
| bit 5 at 1 | 488 | 264 | -0.02 (-0.08 to 0.05) | 5 | 2.80 | 0.59 | 0.82 | 0.43; 0.70 |
| data line open | 488 | 478 | 0.01 (-0.03 to 0.05) | 2 | 2.65 | 0.37 | 0.66 | 0.39; 0.63 |
| bit 7 at 1 | 488 | 63 | -0.04 (-0.12 to 0.03) | 2 | 1.85 | 0.95 | 0.98 | 0.94; 0.98 |
| bit 6 at 0 | 488 | 39 | -0.07 (-0.14 to -0.01) | 0 | 0.65 | 0.95 | 0.98 | 0.92; 0.98 |
| bit 5 at 0 | 488 | 157 | -0.05 (-0.11 to -0.01) | 0 | 0.40 | 0.75 | 0.90 | 0.63; 0.82 |
| bit 4 at 0 | 488 | 373 | -0.03 (-0.07 to 0.01) | 0 | 0.35 | 0.24 | 0.54 | 0.16; 0.43 |
| bit 4 at 1 | 488 | 429 | -0.02 (-0.06 to 0.02) | 0 | 0.60 | 0.14 | 0.39 | 0.08; 0.28 |
| word line open | 244 | 13 | -0.04 (-0.15 to 0.07) | 0 | 0.30 |  |  |  |
| input bit 7 at 1 | 244 | 37 | -0.01 (-0.15 to 0.13) | 0 | 0.60 |  |  |  |
| input bit 7 at 0 | 244 | 2 | 0.00 (-0.05 to 0.04) | 0 | 0.00 |  |  |  |

| reported, `constant`; `law`; `median` | healthy groups | harmful faults (100) | other faults (4292) |
|---|---|---|---|
| own tile, 100 inferences, limits of t0 | 0.029; 0.014; 0.012 | 0.906; 0.973; 0.966 | 0.499; 0.643; 0.638 |
| own tile, 1000 inferences, limits of t0 | 0.089; 0.078; 0.072 | 0.939; 0.996; 0.986 | 0.613; 0.798; 0.794 |
| own tile, 100 inferences, equal healthy share | 0.010; 0.010; 0.010 | 0.800; 0.973; 0.972 | 0.416; 0.623; 0.627 |
| own tile, 1000 inferences, equal healthy share | 0.050; 0.050; 0.050 | 0.880; 0.999; 0.990 | 0.546; 0.764; 0.771 |
| other arrays, 100 inferences, limits of t0 | 0.031; 0.014; 0.013 | 0.838; 0.937; 0.930 | 0.445; 0.587; 0.583 |
| other arrays, 1000 inferences, limits of t0 | 0.091; 0.082; 0.077 | 0.887; 0.975; 0.975 | 0.562; 0.744; 0.741 |
| other arrays, 100 inferences, equal healthy share | 0.010; 0.010; 0.010 | 0.734; 0.929; 0.932 | 0.360; 0.563; 0.568 |
| other arrays, 1000 inferences, equal healthy share | 0.050; 0.050; 0.050 | 0.834; 0.966; 0.979 | 0.492; 0.701; 0.711 |
| other arrays, fault there before the renewal, 100 inferences, limits of t0 | 0.031; 0.014; 0.013 | 0.838; 0.918; 0.890 | 0.445; 0.516; 0.494 |
| other arrays, fault there before the renewal, 1000 inferences, limits of t0 | 0.091; 0.082; 0.077 | 0.887; 0.955; 0.938 | 0.562; 0.654; 0.628 |

| hidden: reported in less than half of the runs of 1000 | faults | of these on 2000 images | harmful | largest loss (points) | mean loss (points) |
|---|---|---|---|---|---|
| own tile, limits of t0, `constant` | 1649 | 1339 | 6 | 2.65 | -0.019 (-0.058 to 0.022) |
| own tile, limits of t0, `law` | 812 | 812 | 0 | 0.65 | -0.017 (-0.057 to 0.023) |
| own tile, limits of t0, `median` | 833 | 820 | 1 | 1.50 | -0.016 (-0.059 to 0.025) |
| own tile, equal healthy share, `constant` | 1940 | 1519 | 12 | 2.90 | -0.016 (-0.058 to 0.027) |
| own tile, equal healthy share, `law` | 976 | 976 | 0 | 0.65 | -0.020 (-0.057 to 0.018) |
| own tile, equal healthy share, `median` | 940 | 922 | 1 | 1.50 | -0.017 (-0.055 to 0.021) |
| other arrays, limits of t0, `constant` | 1874 | 1451 | 12 | 6.80 | -0.010 (-0.054 to 0.033) |
| other arrays, limits of t0, `law` | 1077 | 1077 | 2 | 1.50 | -0.018 (-0.058 to 0.023) |
| other arrays, limits of t0, `median` | 1078 | 1062 | 2 | 1.50 | -0.018 (-0.059 to 0.023) |
| other arrays, there before the renewal, limits of t0, `constant` | 1874 | 1451 | 12 | 6.80 | -0.010 (-0.054 to 0.033) |
| other arrays, there before the renewal, limits of t0, `law` | 1463 | 1463 | 4 | 2.65 | -0.009 (-0.050 to 0.030) |
| other arrays, there before the renewal, limits of t0, `median` | 1588 | 1532 | 5 | 2.85 | -0.011 (-0.055 to 0.031) |

- **No fault that the band mostly misses was found to cost more than 0.65 points.** On the own tile 812 of the 4392 faults of a column are reported in less than half of the runs of 1000. All of them ran on 2000 images. None loses more than one point, their mean loss is -0.017 points (-0.057 to +0.023), and the largest lies in the range expected for as many faults without any cost. At equal healthy shares it is 976 faults with the same largest loss. `constant` leaves 1649 faults; of the 1339 that ran on all images six are harmful, up to 2.65 points. `median` leaves 833, one harmful, 1.50 points.
- **The band reports the harmful faults.** 100 faults of a column cost more than one point, the 93 of E14.7 and seven more (five of bit 7 at 0, two of bit 5 at 1); 65 are in the first stage, 19, 15 and 1 in the others. Weighted by the tiles of the network it is 0.3 % of the faults of a column. No fault of a row costs that much. `law` reports the 100 on the own tile in 0.973 (0.946 to 0.995) of the windows of 100 inferences and in 0.996 (0.977 to 1.000) of the runs of 1000, 97 of them in every run, at healthy shares of 0.014 and 0.078 per group. `constant` reports them in 0.906 and 0.939 at healthy shares of 0.029 and 0.089. With the threshold at 0.5 points it is 166 faults (`law` 0.940 and 0.972), with 2 points 50 (0.996 and 1.000).
- **The own tile is not worse than the other arrays**: 0.973 against 0.937. The converter step of the chip is 1.0 to 1.65 times that of the other arrays (median 1.19), and a stuck bit moves a column by a fixed number of steps.
- **A fault that was there before the renewal** is part of the centre. On the other arrays `law` then reports 0.918 of the windows and 0.955 of the runs with a harmful fault, and four harmful faults are hidden, up to 2.65 points, among them the two open data lines. With `median` it is 0.890, 0.938 and five.
- The number of harmful faults remains a lower one: a fault with a true cost of 1.2 points that is reported ends without all images in 2 to 8 % of the cases.
- `partial/*.npz` (classes and leads of every case) and `records/*.npz` (own tiles) are not in the history; they are attached to the releases of this repository.
