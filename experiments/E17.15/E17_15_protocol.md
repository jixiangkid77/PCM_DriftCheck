# E17.15 protocol: how many test inferences, and faults that are there at a renewal or since t0

Plan: `experiments/E17.15/E17_15_config.py`; code: `experiments/E17.15/E17_15_test_inferences.py`; independent check: `experiments/E17.15/independent/e1715_check.py`. Networks, chips, devices, draws, sites, inputs and development arrays are those of E17.2 and E17.6 (ResNet-18, chips 8 to 23) and E18 (transformer, chips 0 to 7).

## Why
- Every experiment since E15.1 takes the width of the band from 256 test inferences. What fewer of them would do has not been measured, although they are the larger part of the inferences of a renewal.
- A fault that is there at a renewal enters the centre of the band. E17.3, E17.7 and E17.9 give the loss for the ResNet-18; for the transformer it has not been measured. A fault that is there at t0 also enters the width, and no experiment has looked at this.
- At a renewal the outputs of the test inferences can be compared with their products with the stored weights, which are known in advance. How many of the faults that are there this finds has not been measured.

## Definitions
- **Number of test inferences** n: 256, 128, 64, 32, 16 and 8, the first n of the 256 of every renewal, at t0 and later, in the development arrays too, so the limits are set again for every n. The width of t0 of a group is the root of half its own mean square and half that of its array. `law` needs the test inferences at t0 only; its factor is computed from the 768 stored inputs. `median` needs them at every renewal: median over the groups of the tile of the growth of the root mean square.
- **Fault present** (`fault_present`): `after`, it appears between the last renewal and the use; `before`, it is there at the last renewal (half the age) but not at t0; `since_t0`, it is there at t0 and at every renewal. The 13 faults of E15 in the same places. The centre of the group is the residual of the probe with the fault; for `since_t0` the width of the group at t0 is measured with it, and for `median` the growth of the group contains it. Windows of the ResNet-18 with a fault at the renewal are those of E17.9 (their centre holds the fault, their unit is the healthy width of t0), those of the transformer are computed here. 256 test inferences.
- **Limits** `full`, `quarter` and `matched`, windows, `nine` and averages as in E17.10 and E18.4. `matched` is set on the healthy windows, whose tiles are taken without the fault.
- **Check of the test inferences** (`check.csv`): for every column the root mean square, over the n test inferences of a renewal, of the output times one factor of the tile minus the product with the stored weights. The factor is the sum of the magnitudes of the expected outputs for the probe over that of the outputs read. A group fails if one of its 16 data columns is above a tolerance times the median of the data columns of the tile, or its checksum column above the same tolerance times the median of the checksum columns. Tolerance per stage and n: 0.1 % of the healthy groups of the development arrays at t0 fail. It needs nothing that was measured at t0, so it can be used at t0 as well. `healthy`: groups that fail without a fault; the faults: share of the arrays in which the group with the fault fails.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage with limits and tolerances set again (`SeedSequence([20261450, 11, network, 0])` for the development tiles, `[20261450, 11, network, 1]`; network 0 the ResNet-18, 1 the transformer).

## Primary claims (10^4 t0, `law`; Holm over the six)
- P1 (ResNet-18), P2 (transformer): healthy windows with the limits `quarter`, 32 test inferences minus 256.
- P3, P4: `nine`, `matched`, 32 test inferences minus 256.
- P5, P6: `nine` present at the renewal, found by the check of its 256 test inferences, minus 0.9.

## Checks
- R0: the mean squares of 256 test inferences equal those of E17.2, E17.6 and E18, and with a fault those of E17.9. R2: one array of the transformer computed again. R3: the independent check rebuilds renewals of both networks with every fault, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.13, 10^2 t0, limits `quarter`: `nine` after the renewal 0.578 (ResNet-18, `law`), before it 0.504 on the chips 8 to 23. A trial on the transformer: 0.340 after and 0.315 before with `law`, 0.335 and 0.302 with `median`.
- Smoke run (every tenth tile, two chips), 10^4 t0: with 8 test inferences `nine` is lower by 0.04 to 0.08 with the limits `quarter`; a fault there since t0 leaves `nine` at 0.27 (ResNet-18) and 0.07 (transformer) with `law` and `quarter`; the check of the 256 test inferences finds 0.98 or more of the nine faults at t0 and at 10^4 t0. The factor of the tile was at first computed with the fault only for the columns of its group; it now holds for the whole tile.

## Record
- Formal run `20261230_0054` (frozen at commit 43b9133), 2029 s. Outputs in `results/E17.15/20261230_0054/`, log `logs/E17.15/E17.15_20261230_0054.log`. The smoke run of the code and its check passed.
- R0: the mean squares equal those of E17.2, E17.6 and E18, and with a fault those of E17.9 (largest relative difference 2e-15). R2 PASS. R4 PASS. R3 (`e1715_check.py`): PASS.

| P (`law`, 10^4 t0; Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, healthy windows, `quarter`, 32 test inferences minus 256 | +0.01 points | -0.06 to 0.08 | 0.68 |
| P2 transformer, the same | -0.03 points | -0.06 to 0.01 | 0.29 |
| P3 ResNet-18, `nine`, `matched`, 32 minus 256 | -0.020 | -0.027 to -0.014 | 0.012 |
| P4 transformer, the same | -0.010 | -0.013 to -0.006 | 0.012 |
| P5 ResNet-18, `nine` present at a renewal, found by the check of its test inferences, minus 0.9 | +0.097 | 0.095 to 0.099 | 0.012 |
| P6 transformer, the same | +0.091 | 0.089 to 0.097 | 0.012 |

| 10^4 t0, `law`, number of test inferences | 256 | 128 | 64 | 32 | 16 | 8 |
|---|---|---|---|---|---|---|
| ResNet-18, healthy windows reported, `quarter` (%) | 0.42 | 0.40 | 0.40 | 0.44 | 0.36 | 0.37 |
| `nine`, `quarter`; `matched` | 0.587; 0.639 | 0.577; 0.635 | 0.570; 0.629 | 0.557; 0.619 | 0.538; 0.603 | 0.506; 0.579 |
| transformer, healthy windows reported, `quarter` (%) | 0.20 | 0.19 | 0.20 | 0.18 | 0.20 | 0.21 |
| `nine`, `quarter`; `matched` | 0.342; 0.445 | 0.337; 0.442 | 0.336; 0.438 | 0.328; 0.435 | 0.325; 0.424 | 0.300; 0.399 |

- `median` with fewer test inferences at every renewal behaves the same: healthy windows at 10^6 t0 between 0.46 and 0.56 % in the ResNet-18 and between 0.33 and 0.37 % in the transformer for all six numbers.

| `nine`, limits `quarter`, `law` (`median`) | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|
| ResNet-18, fault there at the last renewal | 0.504 (0.487) | 0.526 (0.513) | 0.534 (0.521) |
| ResNet-18, there since t0 | 0.262 (0.241) | 0.294 (0.279) | 0.304 (0.290) |
| transformer, there at the last renewal | 0.277 (0.258) | 0.317 (0.303) | 0.341 (0.328) |
| transformer, there since t0 | 0.022 (0.016) | 0.060 (0.050) | 0.100 (0.088) |

| check of the 256 test inferences of a renewal | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| ResNet-18, healthy groups that fail (%) | 0.22 | 0.36 | 1.70 | 3.41 |
| `nine` found | 0.999 | 0.999 | 0.997 | 0.994 |
| data line open; checksum line open | 1.00; 1.00 | 1.00; 1.00 | 0.99; 0.95 | 0.98; 0.80 |
| transformer, healthy groups that fail (%) | 0.04 | 0.24 | 0.96 | 2.02 |
| `nine` found | 0.997 | 0.998 | 0.991 | 0.969 |
| data line open; checksum line open | 0.99; 0.44 | 0.98; 0.45 | 0.92; 0.34 | 0.73; 0.20 |

- The width of the band does not need 256 test inferences. With limits set for that number the false reports stay with 32, and `nine` loses 0.01 to 0.02 at equal shares and 0.030 and 0.014 with `quarter`; with 8 it loses 0.05 to 0.06 and 0.082 and 0.042. The variance law took all 768 stored inputs of the renewal in every case; only the mean squares of the groups used fewer.
- A fault that is there since t0 widens the band of its own group, and the band then misses most of it: at 10^4 t0 (`law`, `quarter`) bit 7 is reported in 0.58 to 0.63 of the windows in the ResNet-18 and 0.17 to 0.21 in the transformer, against 0.95 to 0.99 when it comes after a renewal. The comparison of the test inferences with their products finds 0.99 of the nine faults at t0 and at 10^4 t0 in both networks, among them the open data line that the band misses, while 0.22 and 0.04 % (t0) and 1.70 and 0.96 % (10^4 t0) of the healthy groups fail it, and it needs no more reads than the renewal has. With 32 test inferences it finds 0.95 to 1.00 of the nine at every age.
- Its tolerance is set at t0. The share of healthy groups that fail grows with age, to 1 to 3 % from 10^4 t0 on, ten times and more the 0.1 % of the tolerance. An open checksum line in the transformer is found in 0.44 at t0 only, and the band reports it in 0.2 to 0.5 % of the windows.
- A single device at the end of its range (checksum device, eight cells of a group) is found in 0.10 to 0.61 of the arrays.
- Limits: nominal arrays only. The products with the stored weights are a cost that is not counted.
