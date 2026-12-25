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
