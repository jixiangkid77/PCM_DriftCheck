# E17.7 protocol: the width of the band from the median over the groups of a tile

Plan: `experiments/E17.7/E17_7_config.py`; code: `experiments/E17.7/E17_7_tile_median.py`; independent check: `experiments/E17.7/independent/e177_check.py`. Arrays, windows, faults, conditions and limits are those of the records of E17.2, E17.3, E17.6, E16.1, E16.2 and E16.3. No array is simulated again.

## Why
- The variance law gives a width that no fault enters, but it needs the statistics of the devices, their correlation and the temperature (E13, E16.3). The spread of the group itself needs none of this, but a fault that is present at the renewal enters it, and the detection of the nine faults falls from 0.66 to 0.29 (E17.3). A tile has four or eight groups that age alike. The median of their measured ratios should need no device model and should hardly follow a fault in one group. This experiment puts it beside the other two.

## Definitions
- **Width** of group k: its spread at t0, s0 (E15.1's `shrunk`, 256 test inferences), times a factor. `law`, the factor of E17.2. `measured`, the spread of the group at the last renewal over s0. `median` (main), the median over the groups of the tile of the root of the mean square of the 256 test inferences at the last renewal over that at t0. Centre: the probe of the last renewal. Decision: two window sums, limits of E17 per stage, set at t0.
- **Healthy groups** (`rates.csv`): windows reported on the chips 8 to 23, over all 61 tiles, and per stage over the tiles that did not set the limits (`other`, 39 in all). `groups.csv`: groups without a report, groups reported in more than a tenth of their 80 windows, and their part of all reports.
- **Faults** (`detection.csv`, `nine.csv`): the 34 classes of E17.3 on the chips 8 to 15, appearing after the last renewal or present before it. A fault that was there before enters the mean squares: those of its group, or of every group for a fault of a row. `matched`: one factor per stage on both limits so that 1 % of the healthy windows of these chips are reported at that age.
- **Changed conditions** (`conditions.csv`): the cases of E16.3 on four chips, limits of E17, healthy windows and the nine faults.
- **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage and the limits set again (network; the tiles of `other` among themselves), tiles drawn anew and limits fixed (changed conditions).

## Primary claims (Holm over the six)
- `median` minus `law`: P1 nine faults present before the renewal, 10^4 t0. P3 healthy windows over the network, 10^6 t0. P4 to P6 healthy windows at 10^4 t0 with the devices of another cell (`hermes2`), after a renewal at 20 K below (`cold_20_renewed`), and with a fifth of the variance shared by a column (`shared`).
- P2 `median` minus `measured`, nine faults present before the renewal, 10^4 t0.

## Checks
- R0: `law` and `measured` equal the tables of E17.6, E17.3 and E16.3. R3: the independent check computes every table from the records of the earlier runs, with intervals and claims. R4: the input files are unchanged at the end of the run. There is no draw to repeat.

## Known before the run
- An exploration on the same records: healthy windows on the chips 8 to 15 at the four ages 1.04, 0.93, 1.34, 1.47 % with the median against 1.04, 1.17, 1.45, 1.62 % with the law; the nine faults at 10^4 t0, matched, 0.642 against 0.644 when the fault is new and 0.559 against 0.571 (0.292 with the spread of the group) when it was there before. The smoke run (100 replicates) also showed the changed conditions, 10^4 t0, median against law: `hermes2` 1.6 against 3.6 %, `cold_20_renewed` 1.5 against 4.8 %, `shared` 1.5 against 2.1 %, `unconverged` 1.0 against 0.5 %, `noise_1` 0.2 against 0.8 %.
