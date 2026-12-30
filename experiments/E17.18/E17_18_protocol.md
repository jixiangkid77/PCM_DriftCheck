# E17.18 protocol: the check of the test inferences when a converter that serves many columns fails

Plan: `experiments/E17.18/E17_18_config.py`; code: `experiments/E17.18/E17_18_shared_check.py`; independent check: `experiments/E17.18/independent/e1718_check.py`. Networks, chips, devices, draws, sites, inputs and development arrays are those of E17.15: ResNet-18, 61 tiles on the chips 8 to 23, and transformer, 84 tiles on the chips 0 to 7.

## Why
- A fault of a converter that serves several columns, if it is there at a renewal, is the case in which the width from the median over the groups fails (E17.8, E17.13): in the ResNet-18 at 10^4 t0 with `quarter` a tile reports a converter that serves one column of every group in 0.46 of the windows, with the variance law in 0.80. For the transformer it has not been measured, and neither network has been measured with such a fault since t0.
- E17.15 compares the outputs of the test inferences with their products and finds faults of one group at a renewal and since t0. It divides the error of a column by the median of the columns of its tile. A fault of many columns moves this median. This experiment runs the comparison on such faults with two other sizes to divide by: one from t0, which only a fault that was there at t0 can move, and one that is computed and that no fault can move.

## Definitions
- **Error of a column** as in E17.15. x_i are the 128 inputs of a test inference in units of the input range, v_ij the stored value of column j in row i (for a checksum column the mean of the 16 values of its group), g = 0.95 the output of the value 1, y_j the code of the output times its step (q for a data column, q/4 for a checksum column). e_j is the root of the mean of (k y_j - g sum_i x_i v_ij)^2 over the first n of the 256 test inferences of the renewal, n = 256 and 32. k = sum_j |g sum_i p_i v_ij| / sum_j |y_j(p)| over the data columns of the tile, p the probe read of the same renewal; the codes of the probe contain the fault. If all of them are 0, k is 1.
- **Size** S, one number for the data columns and one for the checksum columns of a tile, for every n (`form`):
  - `tile`: median (of an even number the mean of the two middle ones) of the errors e_j of the columns of the kind in the same renewal (E17.15).
  - `first`: the median of the errors at t0, kept from the renewal of t0, times L(now) / L(t0). Two numbers per tile are kept. One number per column cannot be used alone: at t0 every column would have its own error.
  - `law`: L(now). Nothing measured is kept.
- **Error of the variance law** L for a renewal at the age t' (1, 50, 5000, 5 10^5 t0): h(v) and w(v) are the mean and the variance of the difference of the two read conductances of a pair that stores v, from the device model (`Tables` and `Measured` of E10 with `hermes1`, g_min 0.05, read noise on, 4001 values of v and 1601 points of the integral; linear interpolation in v). k_L = sum_j |g sum_i p_i v_ij| / sum_j |sum_i p_i h(v_ij)| over the data columns. L^2 is the mean over the columns of the kind and over the same n inferences of (k_L sum_i x_i h(v_ij) - g sum_i x_i v_ij)^2 + k_L^2 sum_i x_i^2 w(v_ij), plus k_L^2 s^2 / 12 with the step s of the converter (q, or q/4 for a checksum column). It needs the stored weights, the inputs of the test inferences and the device model.
- **Level** of a group: the larger one of max e_j / S over its 16 data columns and e_j / S of its checksum column, each with the S of its kind. A group fails above the tolerance. **Tolerance** per stage (kind of matrix in the transformer), form and n: the smallest value with at least 99.9 % of the groups of the development arrays at t0 (healthy, eight chips) up to it. At t0 `first` is `tile`, so both have the same tolerance. A tile fails if one of its groups does.
- **Faults**: `one`: the 13 faults of E15 in one group, as in E17.15; `nine` is the mean over its nine. The converters of E17.8: `across` serves column j1 of every group (j1 of the site of tile and chip), `tile` all data columns, `checksum` all checksum columns; `bits` is the mean over bits 7 to 4 stuck at 0 and 1 (checksum converter: bits 9 to 6 stuck at 1); `offset_8`, `gain_20` and `data_dead` as there.
- **Fault present**: `before`, at the last renewal but not at t0; `since_t0`, at t0 and at every renewal. For `tile` and `law` both are the same comparison and have the same values. At t0 only `since_t0` exists.
- `check.csv`: share of the groups with the fault that fail (`groups`; the one group for `one`, all groups for the others) and of the tiles (`tiles`), tiles weighted by the tiles of their layer or matrix. Without a fault (`none`): share of all groups and of the tiles, tiles alike within a stage or kind, these by their group checks per image. Ages 1, 10^2, 10^4, 10^6 t0; the renewal is at half the age.
- `groups.csv`: `across` and `tile` in n of the K groups of a tile, from the group of the site on, cyclic; stuck bits, fault `before`, 10^4 t0; tiles with that K.
- `size.csv`, descriptive, arrays alike, no fault: 5, 50 and 95 % quantiles (smallest value with at least this share of the arrays up to it) of the median error over that of t0 (`over_t0`), of this ratio over L(now) / L(t0) (`over_t0_and_law`), and of the median error over L (`over_law`).
- `band.csv`: the band for the same shared converters: share of the windows of 100 inferences in use reported by a group and by a tile, fault `after` the last renewal, `before`, and `since_t0`; widths `law` and `median` with 256 test inferences, limits `quarter` of the sample (0.125 % of the healthy windows of the development arrays at t0 above each of the two sums), as in E17.13. For `since_t0` the width of t0 is measured with the fault, and so is the growth in `median`.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage or kind, tolerances set again (`SeedSequence([20261518, 11, network, 0])` for the development tiles, `[20261518, 11, network, 1]`; network 0 the ResNet-18, 1 the transformer). `band.csv`: limits fixed.
- **Records**: `level` (form, age, chip, n, group), `level_f` (`tile`, `first` before, `first` since t0, `law`; age, chip, n, fault, group; at t0 `first` before is kept too and not used), `level_g`, `size` (measured median, L), `ms_f` (mean squares of the 256 test inferences with a shared converter), `reported` (windows of groups and of tiles, counts).

## Primary claims (32 test inferences, 10^4 t0; Holm over the six)
- P1 (ResNet-18), P2 (transformer): converter of all checksum columns, stuck bits, there `before`, form `first`: share of the groups that fail, minus 0.9.
- P3, P4: the same fault there `since_t0`, form `law`: share of the groups that fail, minus 0.9. For `law` this is the comparison of the fault there `before`; what is new since t0 is the row of `first`, which such a fault moves.
- P5, P6: tiles without a fault that fail, form `law`, minus 5 %.
- Limits: devices of the model for which L is computed. No fault moves L, but an error of the model would; with other devices or temperatures healthy tiles may fail (E17.8 saw this for the width of the law). A tolerance at 0.1 % of 512 to 1280 development groups of a part is their largest or second largest value.
- The checksum converter was chosen because its groups were found least often in the smoke run. P5 and P6 count tiles, as one fault of a shared converter is a fault of a tile.

## Checks
- R0: the levels of `tile` equal those of E17.15, without a fault and with one in a group (the levels with a fault are kept in single precision); the mean squares with a shared converter equal those of E17.8; the reported windows equal those in the records of E17.13. R2: one tile of the transformer computed again. R3: the independent check rebuilds renewals of both networks with every fault, L, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.15, 32 test inferences, 10^4 t0: the nine faults of one group are found in 0.98 to 0.99 with the median of the tile, and 1.3 (ResNet-18) and 0.7 % (transformer) of the healthy groups fail.
- A trial on every fourth or fifth tile without a fault: the median error of the data columns grows to 1.7 (ResNet-18) and 1.4 times (transformer) that of t0 by 10^6 t0 and stays between 0.86 and 1.12 of the growth of the law; it is 0.7 to 1.0 of L.
- Smoke run (every tenth tile, two chips), 32 test inferences, 10^4 t0, stuck bits, there before: groups found with a converter of all data columns 0.00 (`tile`), 1.00 (`first`), 1.00 (`law`) in both networks; of all checksum columns 0.07, 0.93 and 0.93 (ResNet-18), 0.01, 0.95 and 0.95 (transformer); of one column of every group 0.99 with every form. There since t0: `first` 0.02 and 0.00 of the groups with a converter of all data columns, `law` 1.00. An error of 20 % in the gain of a shared converter is found by no form (0.00 to 0.07 of the groups), since the factor k takes it out. Tiles without a fault that fail with `law`: 5.8 and 6.1 %. In the transformer the band with `median` reports the shared converters that are there before the renewal in 0.01 to 0.09 of the windows of a tile, with `law` in 0.54 to 1.00. The form `law` was added after the trial.

## Record
- Formal run `20261230_2002` (frozen at commit f3b98ef), one segment, 1281 s. Outputs in `results/E17.18/20261230_2002/`, log `logs/E17.18/E17.18_20261230_2002.log`. The smoke run of the code and its check passed.
- R0: the levels of `tile` equal E17.15 (largest relative difference 6.6e-13, 5.9e-8 with a fault, which is kept in single precision), the mean squares with a shared converter equal E17.8, and none of 110 470 622 reports of the band differs from E17.13. R2 PASS. R4 PASS. R3 (`e1718_check.py`): PASS.

| P (32 test inferences, 10^4 t0; Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, converter of all checksum columns, there `before`, `first`, minus 0.9 | +0.027 | -0.000 to 0.050 | 0.18 |
| P2 transformer, the same | +0.090 | 0.083 to 0.097 | 0.012 |
| P3 ResNet-18, the same fault `since_t0`, `law`, minus 0.9 | +0.029 | 0.002 to 0.051 | 0.18 |
| P4 transformer, the same | +0.090 | 0.083 to 0.097 | 0.012 |
| P5 ResNet-18, tiles without a fault that fail, `law`, minus 5 % | +0.2 points | -1.0 to 6.5 | 0.56 |
| P6 transformer, the same | -0.5 points | -2.4 to 9.2 | 0.61 |

| groups found, stuck bits, 32 test inferences, 10^4 t0 (10^6 t0): ResNet-18; transformer | `tile` | `first` | `law` |
|---|---|---|---|
| all data columns, there `before` | 0.00 (0.00); 0.00 (0.00) | 1.00 (1.00); 1.00 (0.99) | 1.00 (1.00); 1.00 (1.00) |
| all data columns, `since_t0` | 0.00 (0.00); 0.00 (0.00) | 0.01 (0.01); 0.00 (0.00) | 1.00 (1.00); 1.00 (1.00) |
| all checksum columns, `before` | 0.03 (0.06); 0.01 (0.01) | 0.93 (0.93); 0.99 (0.99) | 0.93 (0.93); 0.99 (0.99) |
| all checksum columns, `since_t0` | 0.03 (0.06); 0.01 (0.01) | 0.03 (0.04); 0.01 (0.02) | 0.93 (0.93); 0.99 (0.99) |
| one column of every group, `before` | 0.99 (0.99); 0.99 (0.99) | 0.99 (0.99); 0.99 (0.99) | 1.00 (0.99); 1.00 (0.99) |
| `nine` of one group, `before` | 0.99 (0.99); 0.98 (0.95) | 0.99 (0.99); 0.98 (0.94) | 1.00 (0.99); 0.98 (0.95) |
| no fault, groups that fail (%) | 1.3 (2.5); 0.7 (1.3) | 0.8 (1.3); 0.5 (0.8) | 0.7 (1.1); 0.6 (0.9) |
| no fault, tiles that fail (%) | 8.7 (14.9); 5.4 (8.7) | 5.5 (9.2); 4.0 (6.2) | 5.2 (8.4); 4.5 (6.7) |

| windows of a tile reported by the band, stuck bits, `quarter`, 10^4 t0: ResNet-18; transformer | fault `after` the renewal | `before` | `since_t0` |
|---|---|---|---|
| one column of every group, `law` | 0.84; 0.58 | 0.80; 0.55 | 0.59; 0.10 |
| the same, `median` | 0.84; 0.57 | 0.46; 0.01 | 0.41; 0.01 |
| all data columns, `law` | 1.00; 1.00 | 1.00; 1.00 | 0.90; 0.48 |
| the same, `median` | 1.00; 1.00 | 0.82; 0.00 | 0.78; 0.00 |
| all checksum columns, `law` | 1.00; 1.00 | 1.00; 1.00 | 0.63; 0.29 |
| the same, `median` | 1.00; 1.00 | 0.63; 0.03 | 0.34; 0.01 |

- **The comparison with the median of the tile (E17.15) does not see a shared converter that serves every data or every checksum column.** Divided by a computed size it finds the stuck bits of such a converter in 0.93 or more of the groups at every age, also if the fault is there since t0, and the faults of one group as often as before. An offset of 8 codes in one column of every group is harder in the transformer: 0.78 of the groups, 0.71 with the median. No more healthy groups are reported than before (0.7 against 1.3 % and 0.6 against 0.7 % at 10^4 t0). The law follows the growth of the errors in part: at t0 0.1 % of the groups were set to fail.
- The median of the tile begins to fail before the converter serves half of the groups (`groups.csv`). Of 8 groups with 2, 3 and 4 on the converter 1.00, 1.00 and 0.80 are found in the ResNet-18 and 0.94, 0.77 and 0.20 in the transformer, with 5 or more at most 0.01. In tiles of 4 groups it is 0.98, 0.43 and 0.00 with 1, 2 and 3. With the law the number of groups makes no difference.
- The size kept from t0 (`first`) does the same for a fault that comes later, and is blind to stuck bits and offsets that were there at t0. It needs no more than two numbers per tile and the factor of the law.
- **In the transformer the median width is blind to a shared converter that is there at a renewal**: 0.00 to 0.03 of the windows of a tile at 10^4 t0, with the law 0.55 to 1.00. In the ResNet-18 it is 0.46 to 0.82 against 0.80 to 1.00. New after the renewal both widths find it alike. **If the converter is faulty since t0, the law misses it in the transformer as well**: 0.04 to 0.10 of the windows of a tile at 10^2 t0 and 0.10 to 0.48 at 10^4 t0 (ResNet-18 0.55 to 0.90). This case is left to the comparison with the products.
- An error of 20 % in the gain of a converter that serves all data columns is found by no form (with 32 test inferences at most 0.06 of the groups, with 256 0.12), since the factor of the probe takes most of it out. Whole tiles fail more often with it: with the law 0.34 of those of the ResNet-18 at t0, 0.10 at 10^4 and 0.20 at 10^6 t0, at most 0.07 in the transformer.
- With 32 test inferences and the law one tile in twenty without a fault fails at 10^4 t0 and one in twelve to fifteen at 10^6 t0, with 256 one in twelve to twenty and one in seven to ten; the intervals of P5 and P6 reach 11.5 and 14.2 %, so a tile that fails needs a second look before it is given up. P5 and P6 are not told from 5 %.
- Limits: the devices are those of the model for which the law is computed. In the ResNet-18 P1 and P3 do not hold after the correction for six claims.
