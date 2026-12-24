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
