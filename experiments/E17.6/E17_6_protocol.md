# E17.6 protocol: the rules of E17.2 on eight more chips, with the limits of E17 and with limits at half the share

Plan: `experiments/E17.6/E17_6_config.py`; code: `experiments/E17.6/E17_6_more_chips.py`; independent check: `experiments/E17.6/independent/e176_check.py`. Tiles, rules, faults, ages, renewals, stored inputs and the variance law are those of E17.2; chips 16 to 23 of the same seeds.

## Why
- E17.2 judged the band on 61 tiles of eight chips, 488 arrays. Eight more chips give 976 arrays and a sample on which nothing has been chosen.
- With limits at 1 % of the healthy windows of t0, the band reports up to 1.6 % of them after 10^6 t0. The law follows the mean spread, not that of every tile, so the rate grows a little with the age. Limits set at half the share leave room for this growth. This experiment tests on new chips whether the rate then stays below 1 % at every age, and what it costs in detection.

## Definitions
- **Rules** and statistics as in E17.2. **Limits** per stage from E17's development arrays at t0: `full`, 0.5 % of the healthy windows above each of the two limits (E17's), `half`, 0.25 % above each.
- **Chips**: `new`, 16 to 23; `all`, 8 to 23, with the records of E17.2.
- **Reported**: healthy windows per stage and over the network (`rates.csv`); detection of the 13 faults of E17.2 with these limits, and the mean over the nine (`detection.csv`, `nine.csv`); measured spread over that of the law (`spread.csv`); how evenly groups and tiles report (`groups.csv`); accuracy (`accuracy.csv`). **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage, the limits set again in each.

## Primary claims (chips 16 to 23; Holm over the four)
- P1 healthy windows of `probe_law` with the limits `half` at 10^6 t0 minus 1 %. P2 `zero_t0` minus `probe_law`, limits `full`, 10^6 t0. P3 the nine faults, `probe_law`, `half` minus `full`, 10^4 t0. P4 measured spread over that of the law minus 1, 10^4 t0.

## Checks
- R0: tile 0 on chip 8 equals the record of E17.2. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the predictions and the tile inputs of one new chip in the first images, the records of two tiles on one new chip each, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.2. With the limits `half` the chips of E17 (0 to 7) report 0.60, 0.49, 0.64 and 0.84 % of the healthy windows at the four ages and those of E17.2 (8 to 15) 0.50, 0.66, 0.80 and 0.94 %; the nine faults 0.62 against 0.66 at 10^4 t0. Half the share was chosen as the simplest value that stays below 1 % there.
- The smoke run of the code (chip 16 alone): 0.39, 0.64, 0.64 and 0.84 % with the limits `half`.

## Record
- Formal run `20261225_1704` (frozen at commit 1aa7f26), 1056 s in one segment. Outputs in `results/E17.6/20261225_1704/`, log `logs/E17.6/E17.6_20261225_1704.log`. The smoke run of the code and its check passed.
- R0 PASS. R2 PASS. R3 (`e176_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (chips 16 to 23; Holm over four, p at most): P1 `probe_law` with limits at half the share, minus 1 %, 10^6 t0: -0.08 (-0.36 to +0.38), p 0.81 (points). P2 `zero_t0` minus `probe_law`, 10^6 t0: +3.68 (+1.83 to +5.81), p 0.008 (points). P3 `nine` at 10^4 t0, half the share minus the full share: -0.037 (-0.047 to -0.032), p 0.008. P4 measured spread over that of the law, minus 1, 10^4 t0: +1.6 (+1.0 to +2.2), p 0.008 (%).
- The network classifies 0.925, 0.922, 0.903, 0.868 of the 500 images at the four ages on the 16 chips (0.926, 0.923, 0.908, 0.871 on the new ones).

| windows of healthy groups reported over the network (%), 16 chips (chips 16 to 23) | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `zero_t0` | 0.94 (0.89) | 0.93 (0.90) | 3.07 (2.83) | 5.59 (5.29) |
| `zero_law` | 0.94 (0.89) | 1.87 (1.95) | 3.40 (3.37) | 4.31 (4.20) |
| `probe_t0` | 1.00 (0.97) | 0.41 (0.40) | 0.50 (0.43) | 0.73 (0.67) |
| `probe_law_in0` | 1.00 (0.97) | 1.64 (1.67) | 2.92 (2.84) | 4.63 (4.72) |
| `probe_law` | 1.00 (0.97) | 1.22 (1.26) | 1.42 (1.40) | 1.62 (1.61) |
| `probe_measured` | 1.00 (0.97) | 0.93 (1.00) | 0.89 (0.86) | 0.87 (0.82) |
| `probe_law`, half the share | 0.51 (0.51) | 0.67 (0.67) | 0.78 (0.76) | 0.93 (0.92) |

| `nine`, limits of t0, 16 chips | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `zero_t0` | 0.513 | 0.476 | 0.485 | 0.499 |
| `probe_t0` | 0.604 | 0.559 | 0.544 | 0.538 |
| `probe_law` | 0.604 | 0.653 | 0.660 | 0.654 |
| `probe_measured` | 0.604 | 0.644 | 0.657 | 0.653 |
| `probe_law`, half the share | 0.563 | 0.615 | 0.623 | 0.618 |

- **The rates of E17.2 hold on eight new chips.** `probe_law` differs from E17.2 by at most 0.09 points at any age, `zero_t0` by at most 0.6.
- **Limits at half the share** bring the rate over the network below 1 % at every age on both sets of chips. At 10^6 t0 it is 0.93 % (0.68 to 1.39) on the 16 chips, so the interval still contains 1 %, and P1 is not shown. By stage at 10^6 t0: 0.52, 1.00, 1.19, 1.14 %. The price is 0.04 of `nine`.
- Healthy groups at 10^4 t0 on the 16 chips, `probe_law`: 75 % of the 6784 groups report nothing in 80 windows, a tenth of the groups gives 80 % of the reports, and a tile reports in 8.2 % of the windows against 9.3 % for independent groups.
