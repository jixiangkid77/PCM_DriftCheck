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
- Pending.
