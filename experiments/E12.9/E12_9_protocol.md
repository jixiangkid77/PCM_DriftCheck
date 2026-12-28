# E12.9 protocol: time, verifications and errors that end, on 976 arrays and with smaller shares above the limits

Plan: `experiments/E12.9/E12_9_config.py`; code: `experiments/E12.9/E12_9_more_arrays.py`; independent check: `experiments/E12.9/independent/e129_check.py`. Policies, faults, sites, renewals, read states, onsets, errors and test reads are those of E12.7 and E12.8.

## Why
- The time until a fault is found, the verifications up to then and the errors that end were measured on 244 arrays (chips 0 to 3 of E17). Here they are measured on 976, the chips 0 to 7 of E17 and 8 to 15 of E17.2.
- E12.7 and E12.8 used the limits at the full or half share. E17.6 and E16.5 recommend a quarter of it, and E17.7 the median of the groups in place of the law. The time and the verifications have to be given for these as well.

## Definitions
- **Policies**: the seven of E12.8 (`constant`, `sums` (main), `constant_equal`, `sums_equal`, `band`, `half`, `tests`), and `quarter`, as `sums` with both limits at 0.125 % of the healthy windows of t0 in place of 0.5 %; `median_quarter`, the same with the width of t0 times the median over the groups of the tile of the growth measured at the last renewal; `band_quarter`, as `quarter` with the third limit, on one inference, at a quarter of its share.
- **Whole images** without a fault as in E12.7 (`images.csv`): every tile watched on every position of 1000 images per chip, chips 0 to 8 (549 arrays), 1, 10^2 and 10^4 t0. `online_p1`, `band` and `half` of E12.7, and `quarter`, the band with all three limits at a quarter of the share (`band_quarter` above). `half` on the chips 0 to 7 is read from E12.7. Chip 8 sees the images of chip 0 and chip 4 again, in its own order of read states.
- **Limits** per stage from the development arrays of E17 at t0. The factors of `constant_equal` and `sums_equal` are those of E12.8 (1 % of the healthy windows of the chips 8 to 15 at that age); these chips are among the evaluated ones here.
- **Verification, time, `images`, `first_report`, counts, `costly`, averages** as in E12.8. **Errors that end** as in E12.7: bit 7 or bit 6 of a data converter inverted for 1, 5, 10, 20, 50, 100 or 200 inferences, eight of each length in 8000 inferences, one in every thousand. An error is **caught** if a report that falls into its duration leads to a verification that fails.
- Chips 4 to 15 take the draws that E12.7 has for their chip number. The variance law of a chip is that of E17 or E17.2.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage (`SeedSequence([20261352, 11, 0])`), limits and factors fixed.

## Primary claims
- The four of E12.8, tested again on all arrays (10^4 t0, Holm over the four): P1 `costly` caught within 100 inferences, `sums_equal` minus `constant_equal`. P2 data line open within 1000, the same. P3 `costly` within 100, `sums` minus `tests`. P4 verifications without a fault per group and 1000 inferences, `sums` minus `constant`.
- The rows for `quarter`, `median_quarter` and `band_quarter` are described without a test.

## Checks
- R0: on the chips 0 to 3 the times and counts of the first seven policies equal the records of E12.8, and the errors that end those of E12.7; on whole images the counts of `online_p1` and `band` on the chips 0 to 7 equal those of E12.7 but for single counts (its inputs were computed on another code path of the matrix library). R2: the first tile computed again, every record equal. R3: the independent check rebuilds arrays on chips that E12.8 did not have, with every policy and age, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E12.8, 10^4 t0: P1 +0.28, P2 +0.52, P3 -0.07, P4 -0.10. E12.7: bit 7 inverted for 10 inferences caught in 0.98 with `band` and 0.58 with `tests`.
- Smoke run (one tile per stage, chips 0 to 8, t0 and 10^4 t0): no value of the first seven policies differs from E12.8 and E12.7 on the chips 0 to 3. At 10^4 t0 `quarter` needs 0.04 verifications without a fault per group and 1000 inferences (`sums` 0.16), catches bit 6 at 1 within 100 inferences in 0.86 (0.86), and bit 7 inverted for 10 inferences in 0.96 (0.97).

## Record
