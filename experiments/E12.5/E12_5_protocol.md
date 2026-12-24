# E12.5 protocol: test reads at several intervals against the checksum, and errors that end

Plan: `experiments/E12.5/E12_5_config.py`; code: `experiments/E12.5/E12_5_intervals.py`; independent check: `experiments/E12.5/independent/e125_check.py`. Chips, tiles, inputs, renewals, rules and limits per stage are those of E17 (arm `timed`); arrays, read states, faults and onsets those of E12.3 and E12.4.

## Why
- E12.4 compared the checksum with three reads every 100 inferences, which cost half as many conversions as the checksum column. With another interval the result can be another one.
- A test sees an error only when it is there at the test. E12.4's shortest error lasted 50 inferences, and the limit of E17 on a single inference was not in the comparison.

## Definitions
- **Policies**: `online_p1` and `dig_p1`, E17's window sums with the checksum column and with the checksum formed in digital, a report checked on the next 8 inferences; `online_1` and `dig_1`, in addition E17's limit on |z| of one inference, an inference past it being itself recomputed with E12.3's tolerance for one inference; `tests_T`, E12.4's probe input and two converter references every T = 12, 24, 48, 100, 200 and 500 inferences, with its limits. At T = 48 the three reads take as many conversions as the checksum column of a group of 16.
- **Faults that stay**: E12.3's 16 with its onsets, 4 chips; caught within 100 and 1000 inferences of the onset, the check included.
- **Errors that end**: a data line open, bit 7 or 6 at 1, and bit 7, 6 or 5 of a data converter inverted, for 1, 5, 10, 20, 50, 100 and 200 inferences, eight of each length per array; caught when a report within them fails its check.
- **Cost** without a fault, 8 chips, per group and inference: conversions besides those of the data columns (the checksum column 1, tests 48 / T), digital products (3 for the statistic, 131 with the digital checksum, 17 x 128 for every recomputed inference); healthy groups reported and caught per image, stages weighted by their group checks per image.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; tiles weighted by the tiles of their layer; limits fixed.

## Primary claims (10^4 t0; Holm over the seven)
- Within 100 inferences, `tests_48` minus `online_p1`: P1 data line open, P2 bit 6 at 1, P3 bit 7 at 1. Errors that end, `online_1` minus tests: P4 bit 7 inverted for 10 inferences, `tests_48`; P5 the same, `tests_12`; P6 bit 6 inverted for 20 inferences, `tests_48`. P7 data line open for 50 inferences, `tests_48` minus `online_1`.

## Checks
- R0: the inference at which `online_p1` and `tests_100` catch a fault equals E12.4's. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the counts, faults and errors of two arrays under every policy, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E12.3's and E12.4's tables. A smoke run on E17's smoke run (18 development tiles, 1 chip, 2000 inferences): at 10^4 t0 `tests_48` caught the open line within 100 inferences more often than `online_p1` by 0.71 and bit 7 at 1 equally often.

## Record
- Formal run `20261225_0742` (frozen at commit b61d8e7), 401 s in one segment. Outputs in `results/E12.5/20261225_0742/`, log `logs/E12.5/E12.5_20261225_0742.log`. The smoke run of the code and its check passed.
- R0 PASS (23 424 cases, 0 differ). R2 PASS. R3 (`e125_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (10^4 t0, Holm over seven; each p 0.014): P1 +0.592 (0.505 to 0.689), P2 +0.215 (0.130 to 0.321), P3 +0.058 (0.019 to 0.099), P4 +0.783 (0.729 to 0.826), P5 +0.222 (0.172 to 0.268), P6 +0.315 (0.215 to 0.413), P7 +0.725 (0.663 to 0.782).

| 10^4 t0 | `online_p1` | `online_1` | `dig_1` | `tests_24` | `tests_48` | `tests_100` | `tests_200` |
|---|---|---|---|---|---|---|---|
| conversions per group and inference | 1 | 1 | 0 | 2 | 1 | 0.48 | 0.24 |
| digital products per group and inference | 4.4 | 4.4 | 133 | 12.8 | 6.4 | 3.1 | 1.5 |
| healthy groups per image reported; caught | 22.7; 1.08 | 28.4; 4.69 | 39.8; 1.41 | 210; 0.17 | 105; 0.08 | 50; 0.04 | 25; 0.01 |
| **stays**, caught within 100: data line open | 0.21 | 0.21 | 0.66 | 0.97 | 0.80 | 0.72 | 0.38 |
| data column gives 0 | 0.05 | 0.05 | 0.39 | 0.90 | 0.71 | 0.46 | 0.27 |
| bit 7 at 1 | 0.89 | 0.97 | 0.99 | 0.99 | 0.95 | 0.77 | 0.36 |
| bit 6 at 1 | 0.73 | 0.74 | 0.99 | 0.99 | 0.95 | 0.77 | 0.36 |
| bit 5 at 1 | 0.31 | 0.31 | 0.83 | 0.99 | 0.95 | 0.78 | 0.36 |
| checksum line open | 0.73 | 0.81 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| **ends**: bit 7 inverted for 1; 5; 10; 20 inferences | 0.00; 0.57; 0.96; 1.00 | 0.52; 0.76; 0.97; 1.00 | 1.00 at every length | 0; 0.17; 0.37; 0.80 | 0; 0.11; 0.18; 0.40 | 0; 0.04; 0.08; 0.19 | 0; 0.02; 0.04; 0.08 |
| bit 6 inverted for 5; 10; 20; 50 | 0.02; 0.21; 0.71; 1.00 | 0.05; 0.22; 0.71; 1.00 | 0.89; 0.99; 1.00; 1.00 | 0.17; 0.37; 0.80; 1.00 | 0.11; 0.18; 0.40; 1.00 | 0.04; 0.08; 0.19; 0.48 | 0.02; 0.04; 0.08; 0.24 |
| bit 5 inverted for 20; 50; 100 | 0.04; 0.44; 0.80 | 0.04; 0.44; 0.80 | 0.76; 0.99; 1.00 | 0.80; 1.00; 1.00 | 0.39; 1.00; 1.00 | 0.19; 0.48; 0.99 | 0.08; 0.24; 0.49 |
| data line open for 20; 50; 100 | 0.00; 0.04; 0.21 | 0.01; 0.04; 0.21 | 0.10; 0.36; 0.63 | 0.54; 0.89; 0.95 | 0.26; 0.77; 0.89 | 0.14; 0.34; 0.76 | 0.05; 0.18; 0.36 |

- **Faults that stay**. With as many conversions as the checksum column takes, test reads find every fault of the data columns within 100 inferences as often (bit 7 at 0: 0.98 against 0.99) or more often, and all but the top bits far more often. A checksum column is not the way to find such faults on a drifting array. At an interval of 100 inferences the checksum is ahead for bit 7 and for bit 6 at 0, at 200 also for bit 6 at 1 and bit 5 at 0.
- **Errors that end**. A test finds an error with the share of its interval that the error covers. The checksum finds an inverted bit 7 from 10 inferences on and bit 6 from 20 to 50 on; tests every 12 inferences, four times the conversions, are behind it for bit 7 up to 10 inferences and ahead of it for everything smaller. An error of a single inference needs the limit on |z|, which finds bit 7 in 0.52 and nothing below. So the checksum column pays for large errors that last for less than the interval of the tests, and for nothing else studied here.
- **Digital checksum**. At 131 products per group and inference, 6.4 % of those of the group, it finds an inverted bit 7 in one inference in every case, bit 6 in 0.68, and most faults that stay within 100 inferences without any conversion.
- **Without a fault** `online_1` catches 4.7 healthy groups per image, `online_p1` 1.1: the inferences past the limit on |z| are those with the largest errors, and 0.1 % of the healthy ones pass the tolerance of one inference.
- Tests interrupt the inferences, three reads each; conversions are counted for the 16 data columns of a group, and the references do not need the array.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
