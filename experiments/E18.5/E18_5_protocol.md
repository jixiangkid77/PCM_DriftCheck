# E18.5 protocol: faults of a row in the vision transformer

Plan: `experiments/E18.5/E18_5_config.py`; code: `experiments/E18.5/E18_5_row_faults.py`, with the network of `experiments/E18/E18_second_network.py` and the counting of losses of `experiments/E18.1/E18_1_fault_cost.py`; independent check: `experiments/E18.5/independent/e185_check.py`. Network, chips, tiles, renewals, windows and limits are those of E18.

## Why
- E18.1 measured the cost of faults of a column. Faults of a row were run in the ResNet-18 only: there none of 732 cost more than one point (E14.7), the band does not see them (E17.3), and reads of single rows at a renewal find them (E14.6). The inputs of the ResNet-18 have no sign after the first layer. In the transformer the top bit of an input is its sign.

## Definitions
- **Faults**, one at a time, in the row that E18 gave to the tile on the chip, after the renewal for the losses and the reports: `word_line_open`, the row does not count; `dac_b_v`, bit b of the register of the row's input (8-bit two's complement code, -127 to 127) stuck at v, for the sign (bit 7) and the largest bit below it (bit 6). The driver has no level for the code -128 and gives that of -127. The sum of the inputs for the factor of the probe is taken from the same register, so it contains a stuck bit but not an open line. `dac_0_1` is the floor: it moves about half of the inputs of the row by one level and stands for a fault without a cost.
- **Losses** as in E18.1, 10^4 t0, chips 0 to 5 of E18, 84 tiles each: first look at 250 images, every fault in every tile, the floor in every eighth one; second look at 2000 further images for the cases that lose at least 2 of the 250 or lower the lead of the right class by more than 0.03, and for the floor. **Harmful**: chosen by the first look and more than 20 of the 2000 images lost (one point). `harmful_by_chance`, `harmful_sure` as in E18.1. `kinds.csv`: per kind of matrix and per block, without the floor.
- **Reports**: windows of 100 inferences of every group of the tile, on the 504 arrays of E18 at 1, 10^2, 10^4 and 10^6 t0; rules `law`, `median` and `constant` of E18, limits at the full share and at a quarter of it. `group_windows`: windows of a group reported; `tile_windows`: windows of the tile in which one of its groups reports; `tile_runs_of_1000`: runs of ten windows in which one of its groups reports. A fault of a row reaches every group. Limits and tiles are drawn anew in the intervals.
- **Row reads** at the renewal of every age, with the fault present: every row alone at the largest input, then every row alone at the smallest one, 128 reads each, in one read state of their own. As in E14.6 the value of an array is the largest deviation of the gain of a row (its data outputs regressed on the stored weights) from the median row, over its standard error; here one value per sign. The outputs are scaled by the probe, read in the same state. A bit stuck at 1 also acts on the rows that should be at zero. `positive`: the reads at the largest input alone, limit at the 99 % quantile of arrays without a fault; `both`: either sign above its 99.5 % quantile. Limits per kind and age from 48 new arrays on each of the 84 development tiles of E18.
- **Averages**: tiles weighted by the full tiles of their matrix. **Intervals**: percentile, 1000 replicates, tiles drawn anew within every kind (`SeedSequence([20261410, 11, 0])` development tiles, `[20261410, 11, 1]`), for losses of the first look the images too (`[20261410, 12]`); limits of the row reads fixed.

## Primary claims (10^4 t0, Holm over the four)
- P1: mean loss in the first look with the sign bit stuck (mean of both values) minus the floor. P2: windows of a group reported by `law` with limits at a quarter, sign bit stuck (mean of both) minus no fault. P3: arrays found by the row reads with the sign bit stuck at 0, `both` minus `positive`. P4: arrays without a fault reported by `both`, minus 1 %.

## Checks
- R0: windows without a fault equal those of E18, classes without a fault those of E18 and E18.1. R1: in every batch one case is run once more as a whole pass, the same scores. R2: first batch and first tile computed again. R3: the independent check carries cases through a network of its own, rebuilds windows and row reads of some arrays and recomputes every table. R4: the input files are unchanged at the end of the run.

## Known before the run
- A trial on chip 0 at 10^4 t0 with 28 tiles: the sign bit stuck cost up to 2.3 points on further images in block 0, and `law` with limits at a quarter reported 1.2 % (stuck at 0) and 0.4 % (stuck at 1) of the windows of a group. P1 and P2 are therefore expected.
- By construction a read at the largest input does not show a sign bit stuck at 0 or bit 6 stuck at 1.
- The pipeline check (12 tiles, one chip, 100 images in each look) served to test the code.

## Record
- Formal run `20261229_2217` (frozen at commit f6c0902), in two segments: 36 000 s up to the time limit of the first with 252 of the 270 batches of images, then resumed from the stored batches, 2891 s. Outputs in `results/E18.5/20261229_2217/`, log `logs/E18.5/E18.5_20261229_2217.log`. The smoke run of the code and its check passed.
- R0: no window without a fault and none of 13 500 classes without a fault differs from E18 and E18.1. R1: in all 270 batches one case as a whole pass gives the same scores. R2 PASS. R4 PASS.
- R3 (`e185_check.py`): PASS. Its first report (`independent_check_first.txt`) failed two items of part B, both a matter of how they were judged. 12 of 450 classes without a fault differed between its network and the run: in all of them the two best scores are closer than the scatter of rounding, which is now the test. The sum over the images did not tell the row of the protocol from the next one on one chip, since both lower the scores; the changes are now compared image by image, and their squared distance to the row of the protocol is at most 0.15 of that to the next row. No record and no table changed.

| P (10^4 t0; Holm over the four) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 mean loss with the sign bit stuck minus the floor, first look | +0.23 points | -0.05 to 0.50 | 0.11 |
| P2 windows of a group reported, `law`, limits at a quarter, sign bit stuck minus no fault | +0.68 points | 0.42 to 1.47 | 0.008 |
| P3 arrays found by the row reads, sign bit at 0, both signs minus the positive one | +0.995 | 0.988 to 1.000 | 0.008 |
| P4 arrays without a fault reported by the row reads of both signs, minus 1 % | -1.0 points | -1.0 to -1.0 | 0.008 |

| 504 arrays, 10^4 t0 | cases with more than 1 point lost on 2000 images | largest loss (points) | runs of 1000 inferences with a report in the tile, `law`, quarter | arrays found by the row reads of both signs |
|---|---|---|---|---|
| no fault | | | 0.107 | 0.000 |
| word line open | 0 | 0.75 | 0.104 | 1.000 |
| sign bit at 0 | 20 | 4.2 | 0.305 | 1.000 |
| sign bit at 1 | 14 | 11.75 | 0.187 | 1.000 |
| bit 6 at 0 | 2 | 1.4 | 0.156 | 1.000 |
| bit 6 at 1 | 3 | 2.4 | 0.128 | 1.000 |
| bit 0 at 1 (floor, 66 arrays) | 0 | 0.60 | | 0.001 |

- A fault of a row or of its input register seldom costs accuracy in this network: at least 39 of 2520 cases lose more than one point, 30 of them in the first block (1044 cases were measured on the 2000 images; about 8 would be expected without any cost, 27 are sure). The largest losses are in one tile of the first matrix for query, key and value.
- The checksum columns see the same wrong input as the data columns, so the band cannot see such a fault well: 0.32 to 0.44 of the runs of 1000 inferences report in the tiles where the stuck sign bit costs more than one point. Of the 39, `law` with `quarter` reports 25 in fewer than half of the runs of 1000 and 13 in none of the eight. The largest loss that is never reported is 4.2 points (sign bit at 0, `qkv` of the first block).
- One read of every row with an input of either sign at a renewal finds all of them, from 0.996 to 1.000 of the arrays at every age, and reports at most 0.25 % of the arrays without a fault. Reads with a positive input alone miss the sign bit stuck at 0 and bit 6 stuck at 1, so inputs with a sign need the second read.
- P3 was known by construction. In P4 none of the 504 arrays is reported and the limits are fixed, so no replicate differs and its interval and p carry no information.
- Limits: the reads have no noise of the conversions (with it bit 6 at 0 fell from 0.57 to 0.28 in E14.6); their limits were set per age, from 4032 development arrays of that age; a renewal takes 256 reads per tile.
