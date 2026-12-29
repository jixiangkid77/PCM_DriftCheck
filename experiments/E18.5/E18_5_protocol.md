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

