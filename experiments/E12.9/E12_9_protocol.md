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
- Formal run `20261229_0220` (frozen at commit 1e8042c), 5476 s. Outputs in `results/E12.9/20261229_0220/`, log `logs/E12.9/E12.9_20261229_0220.log`. The smoke run of the code and its check passed.
- R0: on the chips 0 to 3 none of 375 424 times and counts differs from E12.8 and none of 327 936 of the errors that end from E12.7. On whole images 1992 of 374 784 counts differ from E12.7, by at most four, since the inputs were computed on another code path of the matrix library. R2 PASS. R4 PASS. R3 (`e129_check.py`): PASS.

| P (10^4 t0) | 976 arrays | 95 % interval | 244 arrays (E12.8) | p (Holm) |
|---|---|---|---|---|
| P1 `costly` within 100 inferences, `sums_equal` minus `constant_equal` | +0.253 | 0.218 to 0.290 | +0.282 | 0.008 |
| P2 data line open within 1000, the same | +0.475 | 0.423 to 0.523 | +0.520 | 0.008 |
| P3 `costly` within 100, `sums` minus `tests` | -0.078 | -0.110 to -0.049 | -0.074 | 0.008 |
| P4 verifications without a fault, `sums` minus `constant` | -0.170 | -0.299 to -0.054 | -0.105 | 0.008 |

| 10^4 t0 | `constant` | `sums` | `quarter` | `median_quarter` | `band` | `band_quarter` | `tests` |
|---|---|---|---|---|---|---|---|
| median inferences, bit 7 at 0 | 23 (20 to 26) | 14 (13 to 15) | 17 (15 to 19) | 17 (15 to 19) | 3 (2 to 6) | 13 (7 to 15) | 23 (22 to 25) |
| bit 6 at 1 | 117 (91 to 146) | 47 (40 to 52) | 60 (52 to 67) | 60 (52 to 67) | 45 (39 to 51) | 60 (51 to 66) | 31 (29 to 33) |
| bit 5 at 1 | >7000 | 170 (132 to 232) | 341 (241 to 529) | 423 (243 to 753) | 169 (132 to 232) | 341 (238 to 529) | 26 (24 to 28) |
| data line open | >7000 | 276 (233 to 349) | 757 (533 to 981) | 691 (530 to 935) | 276 (232 to 349) | 745 (530 to 981) | 41 (39 to 45) |
| checksum line open | 34 (29 to 37) | 23 (20 to 28) | 26 (23 to 33) | 26 (23 to 31) | 11 (8 to 14) | 18 (14 to 22) | >7000 |
| `costly`, within 100; 1000 | 0.70; 0.91 | 0.89; 0.99 | 0.83; 0.97 | 0.83; 0.98 | 0.90; 0.99 | 0.84; 0.97 | 0.96; 1.00 |
| data line open, within 1000 | 0.26 | 0.71 | 0.55 | 0.56 | 0.71 | 0.55 | 0.99 |
| verifications up to the catch, mean: bit 7; bit 6; data line | 1.03; 1.13; 1.17 | 1.04; 1.11; 1.15 | 1.04; 1.09; 1.14 | 1.03; 1.11; 1.14 | 1.01; 1.10; 1.15 | 1.02; 1.09; 1.14 | 1.18; 1.30; 1.93 |

| verifications without a fault per group and 1000 inferences | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `constant` | 0.085 | 0.092 | 0.301 (0.181 to 0.438) | 0.549 (0.341 to 0.775) |
| `sums` | 0.093 | 0.124 | 0.132 (0.105 to 0.161) | 0.159 (0.128 to 0.192) |
| `quarter` | 0.025 | 0.037 | 0.037 (0.027 to 0.050) | 0.051 (0.038 to 0.067) |
| `median_quarter` | 0.025 | 0.031 | 0.036 (0.026 to 0.050) | 0.047 (0.035 to 0.063) |
| `band` | 0.108 | 0.150 | 0.178 (0.141 to 0.218) | 0.220 (0.174 to 0.269) |
| `band_quarter` | 0.029 | 0.047 | 0.057 (0.041 to 0.075) | 0.080 (0.060 to 0.102) |
| `tests` | 0.117 | 0.129 | 0.145 (0.053 to 0.264) | 0.109 (0.047 to 0.183) |

| caught, 10^4 t0, error of 1, 5, 10, 20, 50 inferences | `constant` | `sums` | `quarter` | `band` | `band_quarter` | `tests` |
|---|---|---|---|---|---|---|
| bit 7 inverted | 0, 0.10, 0.63, 0.97, 1.00 | 0, 0.53, 0.97, 1.00, 1.00 | 0, 0.34, 0.89, 1.00, 1.00 | 0.51, 0.75, 0.98, 1.00, 1.00 | 0.29, 0.49, 0.91, 1.00, 1.00 | 0, 0.25, 0.57, 1.00, 1.00 |
| bit 6 inverted | 0, 0, 0.02, 0.25, 0.84 | 0, 0.02, 0.22, 0.71, 0.99 | 0, 0, 0.09, 0.51, 0.97 | 0.01, 0.05, 0.23, 0.71, 0.99 | 0, 0.01, 0.10, 0.51, 0.97 | 0, 0.25, 0.57, 1.00, 1.00 |

| whole images without a fault, 549 arrays: groups reported per image; with a verification that fails | t0 | 10^2 t0 | 10^4 t0 | groups declared faulty of 3816 |
|---|---|---|---|---|
| `online_p1` | 26.7; 0.6 | 23.8; 0.6 | 23.5; 0.9 | 0, 1, 2 |
| `band` | 32.4; 3.4 | 37.2; 4.6 | 49.8; 7.5 | 0, 0, 1 |
| `half` | 16.9; 2.2 | 19.7; 3.2 | 29.3; 5.5 | 0, 0, 0 |
| `quarter` (three limits) | 9.0; 1.4 | 10.8; 2.2 | 17.3; 4.1 | 0, 0, 0 |

- **The four claims of E12.8 hold on 976 arrays**, each with its sign. The typical times stay: `sums` finds bit 7 at 0 after 14 inferences, bit 6 at 1 after 47 and the open data line after 276 (51 and 240 on 244 arrays).
- P1 and P2 are not at quite equal shares on these arrays: 0.089 verifications without a fault with `sums_equal`, 0.073 with `constant_equal`. The differences do not come from this: `quarter`, with 0.037, finds `costly` within 100 inferences in 0.83 against 0.61 and the open data line within 1000 in 0.55 against 0.18.
- P4 is a statement on aged devices: at t0 and 10^2 t0 `sums` causes no fewer verifications than `constant` (0.093 and 0.124 against 0.085 and 0.092). At 10^4 t0 the difference comes from the first stage (0.555 with `constant`, 0.099 with `sums`); in the other stages it is not told from zero.
- Single shares did move. Of 1428 shares of caught faults that E12.8 has too, 299 lie outside the interval of the larger sample, by at most 0.05, although the chips of E12.8 are among the new ones; the two values differ by up to 0.12. They are spread over all faults, but most of the largest moves belong to the weaker ones (bits 5 and 4, a dead line, an offset of 8 steps). 185 of the new values lie outside the interval that E12.8 gave. The tiles are the same, so its intervals, which do not cover the devices of a few chips, were too narrow. Those of this run do not cover the chips either; each of the 16 chips alone shows the sign of all four claims (from the records).
- **A quarter of the share costs time and saves verifications.** At 10^4 t0 `quarter` causes 0.037 verifications without a fault per group and 1000 inferences in place of 0.132, and at 10^6 t0 0.051 in place of 0.159. Bits 7 and 6 are found after 17 and 60 inferences in place of 14 and 47, `costly` within 100 inferences in 0.83 in place of 0.89 and within 1000 in 0.97 in place of 0.99. The open data line takes 757 inferences in place of 276 and is found within 1000 in 0.55 in place of 0.71. Bit 4 of a converter suffers more (stuck at 0, 3576 inferences in place of 786). Within 1000 inferences the open data line loses most with age (0.85 at t0 and 0.53 at 10^6 t0 with `sums`, 0.73 and 0.37 with `quarter`); its median is 144, 160, 276 and 763 inferences with `sums` at the four ages and 227, 270, 757 and 2739 with `quarter`. Within 7000 inferences `sums` leaves 15 % of the open data lines and 11 % of the faults with bit 5 at 1 unfound at 10^4 t0, `quarter` 26 % and 20 %; test reads find 90 % of them within 144 and 58 inferences.
- At t0 `quarter` finds `costly` as often within 100 inferences as `constant` with the full share (0.75 and 0.76), at later ages more often (0.81 to 0.83 against 0.70 to 0.72), with 29, 40, 12 and 9 % of its verifications at the four ages.
- `median_quarter` and `quarter` differ by at most 0.05 in any share of caught faults. At 10^2 t0 `median_quarter` causes fewer verifications (0.031 against 0.037) and finds the weaker faults a little less often (bit 5 at 0 within 100 inferences in 0.31 against 0.36); at the later ages the shares of caught faults show no such trend; at 10^6 t0 `median_quarter` still causes slightly fewer verifications (0.047 against 0.051).
- With the third limit an error of a single inference in bit 7 is caught at 10^4 t0 in 0.51 (`band`) and 0.29 (`band_quarter`) of the cases, at t0 only in 0.21 and 0.08. Without it such an error cannot be caught, since the verification after a window sum recomputes later inferences.
- **Test reads** find the faults of a data column sooner, bit 7 excepted, and miss those of the checksum column, as before. With `quarter` they are further ahead for `costly` within 100 inferences (0.96 against 0.83). For errors that end, the sums are ahead for bit 7 inverted for 10 inferences (with `quarter` not told apart at t0, 0.62 against 0.57), the test reads for bit 6 inverted for 5 to 50.
- **Whole images**: at 10^4 t0 `quarter` with three limits reports 17.3 healthy groups per image in place of 49.8, and 4.1 of them fail the first verification (7.5 with `band`, 0.9 with `online_p1`). A verification that fails does not prove a fault by itself; after the further ones `quarter` declared no group faulty (`band` one, `online_p1` two).
- Up to 10^4 t0 a stuck bit or an open data line needs 1.0 to 1.2 verifications on average with `sums` and `quarter` when it is caught, at 10^6 t0 up to 1.5 (open data line, `sums`). At 10^4 t0 an open checksum line needs 3.5 with `sums` when it is caught, and the 4 % that are not caught within 7000 inferences cause 70 each (10^6 t0: 5.5, 14 % and 69). A stuck checksum device needs 6.0, and the 7 % that are not caught cause 20 each. With the third limit (`band`) the 0.9 % of open checksum lines that are not caught cause 331 each, up to 3150.
- Limits: as in E12.8, one fault that is new after the renewal, one network. The factors of the equal shares come from the chips 8 to 15, which are half of the evaluated ones.
- The plan names E17.6 among the runs that recommend a quarter of the share. E17.6 has the full and the half share only; the quarter comes from E16.5 and E17.11.
