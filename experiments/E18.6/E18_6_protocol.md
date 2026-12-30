# E18.6 protocol: time and verifications until a fault is found, in the second network

Plan: `experiments/E18.6/E18_6_config.py`; code: `experiments/E18.6/E18_6_time_to_find.py`; independent check: `experiments/E18.6/independent/e186_check.py`. Network, chips, tiles, devices, draws, inputs and sites are those of E18 (672 arrays).

## Why
- E12.9 gives the inferences and the verifications until a fault is found, and the verifications without a fault, for the ResNet-18. For the transformer only the shares of the windows are known (E18, E17.13). Its inputs have signs and very different sizes, so the errors in the verification scatter more, and whether a report is confirmed is a question of its own.

## Definitions
- **Policies**: `constant` (centre at zero, width of t0), `law` (centre at the last probe read, width of the variance law), both with the limits at 0.5 % of the healthy windows of t0 above each of the two window sums; `quarter`, as `law` with 0.125 % (main); `median_quarter`, the same with the median growth of the groups of the tile; `band_quarter`, as `quarter` with the limit on one inference at a quarter of its share (0.025 % of the healthy windows of t0 have an inference above it); `constant_equal`, `law_equal`: one factor per kind of matrix on the limits, so that 1 % of the healthy windows of that age are reported (healthy windows of E18). Limits per kind of matrix from the development arrays.
- **Stream**: the 8000 inferences in use of E18 at t0, 10^2, 10^4 and 10^6 t0, renewal at half the age. A window sum reports at the inference at which it passes its limit, at most once per window of 100.
- **Verification**: after a report the next 8 inferences are recomputed from the stored weights. The outputs of the 17 columns of the group take the factor of the matrix from the renewal. The group fails if the root mean square error of a column over the 8 inferences is above the tolerance times its error in the 256 test inferences of the renewal (root of half its own mean square and half that of its kind of column, as in E12.2). Tolerance per kind of matrix: 0.1 % of the healthy groups of the development arrays at t0 fail. A report of the third limit is verified on that one inference with the same tolerance.
- **Faults**: open data line, stuck bits 7 to 4 of a data converter, open checksum line, checksum device at the far end of its range. They appear at an inference drawn from the first 1000 (`SeedSequence([20261440, 4, tile, chip])`). **Found**: end of the first verification that fails, counted from the onset. `costly`: mean of the four stuck bits 7 and 6, which are 206 of the 225 faults that cost more than one point in this network (E14.10). `nine`: open data line and the eight stuck bits. `verifications_up_to_the_catch`: over the arrays in which the fault is found within 7000 inferences.
- **Errors that end**: bit 7 or bit 6 of a data converter inverted for 1, 5, 10, 20, 50, 100 or 200 inferences, eight of each length, one in every thousand inferences (`SeedSequence([20261440, 5, tile, chip])`). Caught: a report that falls into its duration leads to a verification that fails.
- `cost.csv`: reports without a fault per group and 1000 inferences, each of which is a verification, and those that fail.
- **Averages** as in E18.4: faults over the arrays weighted by the tiles of their matrix, healthy groups by the group checks per image of the kinds of matrix. **Intervals**: percentile, 1000 replicates of the tiles within every kind (`SeedSequence([20261440, 11, 1])`), limits, factors and tolerances fixed.

## Primary claims (Holm over the four)
- P1 `costly`, P2 `nine`, found within 1000 inferences at 10^4 t0: `law_equal` minus `constant_equal`.
- P3: verifications without a fault per group and 1000 inferences, `quarter`, the largest of the four ages, minus 0.1.
- P4: `costly` found within 1000 inferences at 10^4 t0, `quarter` minus `law`.

## Checks
- R0: windows of the development arrays, of the healthy groups and with every fault that E18 has equal its records. R2: the first tile computed again, every record equal. R3: the independent check rebuilds every development array with all limits and tolerances, a fifth of the tiles under every policy, age, fault and error, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E12.9, ResNet-18, 10^4 t0: `quarter` 0.037 verifications without a fault per group and 1000 inferences, stuck bit 6 at 1 found in 60 inferences (median).
- Smoke run (every tenth tile, two chips, t0 and 10^4 t0): R0 and R2 hold. `costly` within 1000 inferences at 10^4 t0: 0.74 (`constant`), 0.94 (`law`), 0.92 (`quarter`). An open checksum line is reported in most arrays within 1000 inferences but confirmed in about half of them, since the current that is missing has either sign and is small in many inferences.

## Record
- Formal run `20261230_0035` (frozen at commit 43b9133), 1087 s. Outputs in `results/E18.6/20261230_0035/`, log `logs/E18.6/E18.6_20261230_0035.log`. The smoke run of the code and its check passed.
- R0: no window differs from E18, neither of the development arrays nor of the healthy groups nor with a fault. R2 PASS. R4 PASS. R3 (`e186_check.py`): PASS.

| P (Holm over the four) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 `costly` found within 1000 inferences, 10^4 t0, `law_equal` minus `constant_equal` | +0.027 | 0.019 to 0.035 | 0.008 |
| P2 `nine`, the same | +0.059 | 0.047 to 0.070 | 0.008 |
| P3 verifications without a fault per group and 1000 inferences, `quarter`, largest age, minus 0.1 | -0.064 | -0.073 to -0.054 | 0.008 |
| P4 `costly` within 1000 inferences, 10^4 t0, `quarter` minus `law` | -0.044 | -0.054 to -0.033 | 0.008 |

| 10^4 t0 | `constant` | `law` | `quarter` | `median_quarter` | `band_quarter` |
|---|---|---|---|---|---|
| `costly` found within 100; 1000; 7000 inferences | 0.41; 0.77; 0.89 | 0.73; 0.98; 1.00 | 0.61; 0.94; 0.99 | 0.60; 0.93; 0.98 | 0.65; 0.94; 0.99 |
| `nine` within 1000 | 0.36 | 0.57 | 0.48 | 0.46 | 0.48 |
| data line open within 1000 | 0.00 | 0.04 | 0.01 | 0.00 | 0.01 |
| checksum line open within 1000 | 0.29 | 0.41 | 0.37 | 0.35 | 0.69 |
| bit 7 inverted for 1; 10; 100 inferences, caught | 0.00; 0.06; 1.00 | 0.00; 0.35; 1.00 | 0.00; 0.16; 1.00 | 0.00; 0.15; 1.00 | 0.33; 0.68; 1.00 |

| median inferences until found, 10^4 t0 | `constant` | `law` | `quarter` |
|---|---|---|---|
| bit 7 at 0 | 69 (63 to 74) | 31 (28 to 32) | 42 (39 to 45) |
| bit 7 at 1 | 65 (59 to 73) | 30 (28 to 32) | 39 (36 to 43) |
| bit 6 at 0 | 653 (430 to 809) | 94 (83 to 105) | 153 (133 to 192) |
| bit 6 at 1 | 858 (569 to 1495) | 98 (89 to 116) | 166 (144 to 207) |

| verifications without a fault per group and 1000 inferences | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `constant` | 0.061 | 0.011 | 0.010 (0.004 to 0.017) | 0.017 (0.010 to 0.025) |
| `law` | 0.063 | 0.068 | 0.083 (0.064 to 0.103) | 0.138 (0.115 to 0.162) |
| `quarter` | 0.014 | 0.017 | 0.020 (0.014 to 0.027) | 0.036 (0.027 to 0.046) |
| `median_quarter` | 0.014 | 0.013 | 0.017 (0.012 to 0.023) | 0.034 (0.025 to 0.046) |
| `band_quarter` | 0.017 | 0.020 | 0.024 (0.017 to 0.031) | 0.043 (0.031 to 0.056) |

- `costly` is every array with bit 7 or 6 stuck. `quarter` finds it within 1000 inferences in 0.94 of the arrays at 10^4 and 10^6 t0, in 0.75 at t0 and 0.90 at 10^2 t0, with one verification without a fault in 28 000 inferences of a group or fewer. One report is enough in nearly every case: 1.02 to 1.05 verifications up to the catch for the stuck bits 7 and 6.
- With the same nominal limits the constant tolerance causes fewer verifications than the band from 10^2 t0 on, because its width is too large for the residual in this network (E18.2), and it finds less. So P4 of E12.9, fewer verifications with the band than with a constant tolerance, has the other sign here (0.083 against 0.010 at 10^4 t0). At equal shares of reported healthy windows the band is ahead, by less than in the ResNet-18: +0.027 within 1000 inferences (E12.9: +0.138) and +0.068 within 100 (E12.9: +0.253, where `costly` is bit 7 at 0 and bit 6 at 1).
- An open data line is hardly found. None of the 225 faults that cost more than one point in this network is one (E14.10).
- An open checksum line is confirmed in 0.37 of the arrays within 1000 inferences with `quarter`. It does not change the outputs of the network.
- At 10^4 t0 `quarter` finds bits 5 and 4, 19 of the 225 faults that cost accuracy, within 1000 inferences in 0.22 to 0.24 and 0.03 to 0.04 of the arrays, and bit 6 inverted for 1, 10 and 100 inferences in 0.00, 0.01 and 0.81. An open checksum line takes 5.9 verifications up to the catch (5.2 to 7.4 over the ages).
- A verification that fails counts a group as found here, and healthy groups fail some too (`cost.csv`): with `quarter` 0.0003 to 0.0006 per group and 1000 inferences, 1.8 to 3.5 % of its verifications, about one healthy group in 8 to 15 images; with `law` 1.0 to 2.1 %, with `band_quarter` 12 to 17 %. Its columns for single inferences and for the checksum line have to be read against this.
- Limits of this experiment: test reads as in E12.9 (`tests`) are not among the policies. The intervals hold limits, factors and tolerances fixed, and the factors of the equal shares come from the evaluated arrays.
