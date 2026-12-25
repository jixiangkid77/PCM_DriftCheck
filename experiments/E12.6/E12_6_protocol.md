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
- Formal run `20261225_0833` (frozen at commit 81239b3), 3908 s in one segment. Outputs in `results/E12.6/20261225_0833/`, log `logs/E12.6/E12.6_20261225_0833.log`. The smoke run of the code and its check passed.
- R0 PASS (limits equal E17's; 1 440 960 values equal E12.5's, 0 differ). R2 PASS. R3 (`e126_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (10^4 t0, Holm over seven): P1 +0.471 (0.377 to 0.571), p 0.014. P2 +0.060 (-0.016 to +0.138), p 0.13. P3 +0.640 (0.581 to 0.708), p 0.014. P4 +0.174 (0.101 to 0.252), p 0.014. P5 +0.386 (0.326 to 0.445), p 0.014. P6 +0.344 (0.273 to 0.412), p 0.014. P7 +0.288 (0.202 to 0.379), p 0.014.
- Faults that stay, caught within 100 inferences, and errors that end, caught:

| 10^4 t0, noise 0 / 0.5 / 1 step | `online_set` | `rows_set` | `dig_set` | `tests_48` | `spread_48` | `spread_96` |
|---|---|---|---|---|---|---|
| data line open | 0.21 / 0.18 / 0.11 | 0.38 / 0.25 / 0.18 | 0.66 / 0.62 / 0.61 | 0.80 / 0.78 / 0.75 | 0.85 / 0.85 / 0.82 | 0.77 / 0.75 / 0.69 |
| data column gives 0 | 0.05 / 0.03 / 0.01 | 0.09 / 0.03 / 0.02 | 0.39 / 0.38 / 0.35 | 0.71 / 0.70 / 0.66 | 0.92 / 0.88 / 0.83 | 0.82 / 0.81 / 0.71 |
| bit 7 at 1 | 0.97 / 0.97 / 0.97 | 0.99 / 0.99 / 1.00 | 0.99 / 0.99 / 1.00 | 0.95 / 0.95 / 0.96 | 0.95 / 0.97 / 0.95 | 0.69 / 0.70 / 0.71 |
| bit 6 at 1 | 0.74 / 0.74 / 0.66 | 0.89 / 0.84 / 0.77 | 0.99 / 0.99 / 0.99 | 0.95 / 0.95 / 0.96 | 0.95 / 0.95 / 0.94 | 0.82 / 0.83 / 0.81 |
| bit 5 at 1 | 0.31 / 0.19 / 0.11 | 0.56 / 0.35 / 0.20 | 0.83 / 0.85 / 0.80 | 0.95 / 0.95 / 0.96 | 0.99 / 0.99 / 0.97 | 0.83 / 0.81 / 0.81 |
| checksum line open | 0.81 / 0.79 / 0.74 | 0.83 / 0.81 / 0.74 | 0.01 / 0.03 / 0.01 | 0.01 / 0.01 / 0.03 | 0.01 / 0.01 / 0.00 | 0.00 / 0.00 / 0.00 |
| bit 7 inverted for 1 | 0.52 / 0.45 / 0.22 | 0.99 / 0.98 / 0.60 | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| bit 7, 5 inferences | 0.76 / 0.73 / 0.63 | 1.00 / 1.00 / 0.98 | 1.00 / 1.00 / 1.00 | 0.11 / 0.11 / 0.11 | 0.26 / 0.26 / 0.26 | 0.10 / 0.10 / 0.10 |
| bit 7, 10 | 0.97 / 0.96 / 0.92 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.18 / 0.18 / 0.18 | 0.58 / 0.58 / 0.58 | 0.27 / 0.27 / 0.27 |
| bit 7, 20 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.40 / 0.40 / 0.40 | 1.00 / 1.00 / 1.00 | 0.59 / 0.59 / 0.59 |
| bit 6, 10 | 0.22 / 0.15 / 0.05 | 0.82 / 0.43 / 0.11 | 0.99 / 0.99 / 0.99 | 0.18 / 0.18 / 0.18 | 0.58 / 0.58 / 0.58 | 0.27 / 0.27 / 0.27 |
| bit 6, 20 | 0.71 / 0.65 / 0.41 | 0.99 / 0.97 / 0.75 | 1.00 / 1.00 / 1.00 | 0.40 / 0.40 / 0.40 | 1.00 / 1.00 / 1.00 | 0.59 / 0.59 / 0.59 |
| bit 5, 20 | 0.04 / 0.01 / 0.00 | 0.35 / 0.01 / 0.01 | 0.76 / 0.75 / 0.73 | 0.39 / 0.39 / 0.39 | 1.00 / 1.00 / 1.00 | 0.59 / 0.59 / 0.59 |

- Without a fault:

| healthy groups per image reported at t0 / 10^2 / 10^4 / 10^6 t0 | `online_set` | `rows_set` | `dig_set` | `tests_48` | `spread_48` | `spread_96` |
|---|---|---|---|---|---|---|
| noise 0 | 33 / 33 / 28 / 26 | 32 / 65 / 17 / 23 | 31 / 73 / 40 / 27 | 29 / 59 / 105 / 141 | 48 / 41 / 44 / 38 | 38 / 33 / 42 / 31 |
| noise 1 | 28 / 23 / 19 / 18 | 26 / 13 / 4 / 2 | 26 / 59 / 34 / 28 | 46 / 99 / 197 / 384 | 35 / 36 / 30 / 30 | 30 / 31 / 29 / 27 |
| products per group and inference, noise 0, 10^4 t0 | 4.4 | 131.9 | 133.2 | 6.4 | 2.7 | 2.6 |
| conversions per group and inference | 1 | 1 | 0 | 1 | 1 | 0.5 |

- **Faults that stay**. With as many conversions and about as many healthy groups reported, the spread test reads find an open line, a dead column and bits 6 to 4 of a converter within 100 inferences more often than the best rule for the column at every age up to 10^6 t0 and every level of noise; the exceptions are bit 6 at 0, behind by at most 0.02 without noise and level with it, and bit 6 at 1 at 10^6 t0 without noise (0.93 against 0.96; at 1 step 0.92 against 0.77). For bit 7 both are at 0.91 or more, the column ahead by up to 0.09. At half the conversions (`spread_96`) the tests are still far ahead for the line, the column and the lower bits. Noise lowers the detection of the rules and hardly that of the tests, whose signal is a full code of the probe or the reference.
- **Errors that end**. Spread over the interval, a test sees any inverted bit within 16 inferences. The advantage of the column is left for bit 7 inverted for fewer than 16 inferences, and there it does not depend on noise when the limits are set for it (10 inferences: 0.92 against 0.58 at 1 step). For bit 6 `online_set` is behind at 10 and 20 inferences; `rows_set` is ahead at 10 without noise and behind with 1 step.
- **Rules for the column**. `rows_set` finds more than `online_set`, at 128 digital products per inference and group, as many as the checksum formed in digital, which finds more than either and needs no column. So the rule with one probe is the only one for which the column saves work.
- **Limits**. The rate of healthy groups reported by `tests_48`, with its one limit for all ages, grows from 29 to 141 per image from t0 to 10^6 t0 (384 at 1 step); with a limit per age it stays at 38 to 48. The limits of the rules are set at t0 for every age: `rows_set` and `dig_set` report 65 and 73 at 10^2 t0 without noise, `rows_set` only 4 and 2 at 10^4 and 10^6 t0 with a noise of 1 step, fewer than the tests (30), which lowers its detection there; `online_set` reports 19 and 18 at the same points and finds the open line in 0.11 and 0.04. One healthy group of 3392 failed both second checks, in one of the 12 settings, under `tests_48`.
- Tests stop the inferences for their reads; the stored inferences and the row reads of the renewal are not part of this comparison.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
