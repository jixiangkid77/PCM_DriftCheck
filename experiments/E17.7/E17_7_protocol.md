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

## Record
- Formal run `20261225_1816` (frozen at commit e3f270e), 70 s. Outputs in `results/E17.7/20261225_1816/`, log `logs/E17.7/E17.7_20261225_1816.log`. The smoke run of the code and its check passed.
- R0 PASS (0 difference for `law` and `measured` against the tables of E17.6, E17.3 and E16.3). R3 (`e177_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (Holm over six, p at most), `median` minus `law`: P1 nine faults present before the renewal -0.012 (-0.019 to -0.007), p 0.012. P3 healthy windows at 10^6 t0 -0.10 (-0.30 to +0.03), p 0.17. P4 `hermes2` -1.99 (-2.58 to -1.57), P5 `cold_20_renewed` -3.30 (-4.09 to -2.67), P6 `shared` -0.53 (-0.70 to -0.39), each p 0.012 (points). `median` minus `measured`: P2 nine faults present before the renewal +0.268 (+0.245 to +0.290), p 0.012.

| 16 chips | healthy windows reported over the network (%), t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 | nine faults, matched, new; present before the renewal, 10^4 t0 |
|---|---|---|---|---|---|
| `law` | 1.00 | 1.22 | 1.42 | 1.62 | 0.644; 0.571 |
| `median` | 1.00 | 1.02 | 1.33 | 1.52 | 0.642; 0.559 |
| `measured` | 1.00 | 0.93 | 0.89 | 0.87 | 0.656; 0.292 |

| changed condition, 10^4 t0, healthy windows (%); nine faults | `law` | `median` | `measured` |
|---|---|---|---|
| `base` | 1.30; 0.664 | 1.17; 0.662 | 0.77; 0.652 |
| `hermes2` | 3.55; 0.792 | 1.56; 0.740 | 0.93; 0.732 |
| `shared` | 2.06; 0.703 | 1.53; 0.681 | 1.07; 0.674 |
| `unconverged` | 0.55; 0.543 | 1.00; 0.584 | 0.75; 0.600 |
| `cold_20_renewed`; `warm_20_renewed` | 4.78; 0.703, 1.54; 0.682 | 1.48; 0.623, 1.19; 0.649 | 0.72; 0.613, 0.92; 0.645 |
| `gain`; `line_10` | 1.28; 0.663, 0.95; 0.669 | 1.12; 0.661, 1.14; 0.678 | 0.77; 0.652, 0.78; 0.670 |
| `noise_1` | 0.77; 0.591 | 0.23; 0.527 | 0.17; 0.523 |
| `offset_05`; `offset_05_zero` | 8.05; 0.668, 1.43; 0.663 | 7.55; 0.655, 1.30; 0.660 | 7.30; 0.649, 0.92; 0.651 |
| `noisy` | 4.95; 0.652 | 4.82; 0.652 | 4.07; 0.642 |

- **The median does as well as the law.** The rates over six years agree within 0.2 points, a fault in one group that is present at the renewal costs 0.083 of the nine faults against 0.072 with the law and 0.364 with the spread of the group.
- **It needs no device model.** With the devices of another cell, a shared fifth of the variance, devices that did not converge and a renewal at another temperature it stays between 1.0 and 1.6 %, where the law gives 0.5 to 4.8 %. It needs the 256 test inferences at every renewal, and at least three groups per tile for the median to pass over one of them.
- **Neither width helps** against converter offsets that move without a read of the zero input or against images unlike the stored ones. With noise of one step in the converters both bands become too wide, the median more.
- The 39 tiles that did not set the limits report 1.20, 1.39 and 1.42 % of their healthy windows in the stages 2 to 4 at 10^4 t0 with the law (all tiles 1.79, 1.47 and 1.42 %). Every tile of the first stage served for the limits.
- With the law 3.6 % of the groups are reported in more than a tenth of their windows at 10^4 t0 and give 51 % of the reports; with the median 3.2 % and 50 %.
