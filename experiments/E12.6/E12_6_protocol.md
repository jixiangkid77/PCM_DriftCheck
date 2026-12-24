# E12.6 protocol: the comparison of E12.5 with the best rule for the column, spread test reads, noise and limits set anew

Plan: `experiments/E12.6/E12_6_config.py`; code: `experiments/E12.6/E12_6_schedule.py`; independent check: `experiments/E12.6/independent/e126_check.py`. Chips, tiles, inputs, renewals and rules are those of E17 (arm `timed`); arrays, read states, faults, onsets and errors those of E12.5, with a fourth age, 10^6 t0.

## Why
- E12.5 represents the checksum column by the rule `p1_shrunk`. In E17 `rows_shrunk`, with a coefficient for every row, found more.
- The three test reads came together every T inferences. Each of them sees an error of a converter, so spread over the interval they cost the same and look three times as often.
- Neither side had noise in the conversions (E16.2), the limit of the tests was one for all ages, set on 0.75 % of the groups per read, and the tests reported more healthy groups than the rule. The last age was 10^4 t0.

## Definitions
- **Policies** with the limits of E12.5: `online_p1`, `online_1`, `tests_48`. With limits set anew on E17's development arrays under the noise at hand: `online_set`, `rows_set`, `dig_set`, window sums and the limit on |z| of one inference, for E17's offsets `p1`, `rows` and `dig_p1` (checksum formed in digital), quantiles as in E17 at t0; `spread_48`, `spread_96`, the three reads of `tests_48` and of every 96 inferences one at a time, one every 16 or 32 inferences in turn, with the limit of a probe column per stage and age at the share of 1 % x T / 100 of the healthy groups per probe read (4 read states per development array), so that the tests report about 1 % of the healthy groups per 100 inferences, like the rules.
- **Noise**: 0, 0.5 and 1 data step rms on every conversion of data and checksum columns, in use, at the renewal and in every test read, and on the voltage of the references. The noise belongs to a batch of reads: the test inferences of a renewal have the same noise in every quantity taken from them.
- **Faults, errors that end, checks, cost** as in E12.5; caught within 100 and 1000 inferences. A group without a fault is declared faulty when it fails both second checks of E12.4 (`twice`): events and groups concerned, 8 chips x 424 groups with one read state per age.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; tiles weighted by the tiles of their layer; limits fixed.

## Primary claims (10^4 t0; Holm over the seven)
- Within 100 inferences, `spread_48` minus `rows_set`: data line open and bit 6 at 1, without noise (P1, P2) and with a noise of 1 step (P3, P4). Errors that end: bit 7 inverted for 10 inferences, `online_set` minus `spread_48`, without noise (P5) and at 1 step (P6); bit 6 inverted for 20 inferences, `spread_48` minus `online_set`, without noise (P7).

## Checks
- R0: the limits set without noise equal E17's; without noise and at the ages of E12.5 the records of `online_p1`, `online_1`, `online_set`, `dig_set` and `tests_48` equal E12.5's. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds two development arrays, the limits, and the counts, faults and errors of two arrays under every policy, noise and age, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E12.5's tables and E16.2's. Smoke runs on E17's smoke run (18 development tiles, 1 chip, 2000 inferences): at 10^4 t0 an open line is caught within 100 inferences by `spread_48` more often than by `rows_set` by 0.88 without noise and 0.99 at 1 step; bit 7 inverted for 10 inferences by `online_set` in every case and by `spread_48` in about half. A first version scaled E17's limits by 0.8 instead of setting them anew and had no `rows_set`.

## Record
