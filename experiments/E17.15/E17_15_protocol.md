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
- E17.13, 10^4 t0, limits `quarter`: `nine` after the renewal 0.578 (ResNet-18, `law`), before it 0.504 on the chips 8 to 23. A trial on the transformer: 0.340 after and 0.315 before with `law`, 0.335 and 0.302 with `median`.
- Smoke run (every tenth tile, two chips), 10^4 t0: with 8 test inferences `nine` is lower by 0.04 to 0.08 with the limits `quarter`; a fault there since t0 leaves `nine` at 0.27 (ResNet-18) and 0.07 (transformer) with `law` and `quarter`; the check of the 256 test inferences finds 0.98 or more of the nine faults at t0 and at 10^4 t0. The factor of the tile was at first computed with the fault only for the columns of its group; it now holds for the whole tile.

## Record
- Pending.
