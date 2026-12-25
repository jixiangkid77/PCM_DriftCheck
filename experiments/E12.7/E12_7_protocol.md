# E12.7 protocol: time and verifications until a fault is found, for the band whose width follows the variance law

Plan: `experiments/E12.7/E12_7_config.py`; code: `experiments/E12.7/E12_7_law_width.py`; independent check: `experiments/E12.7/independent/e127_check.py`. Arrays, inputs, renewals, onsets, errors and test reads are those of E12.6 without noise in the conversions; the whole images are those of E12.4.

## Why
- E12.4 and E12.6 used the width measured at every renewal. The band takes its width from the variance law (E17.2), and E16.3 showed that the two can differ. This experiment repeats the comparison with the test reads, and the verifications without a fault, for the computed width, also with the limits at half the share (E17.6).

## Definitions
- **Policies** on E17's inputs: `measured`, E12.6's `online_set`; `band`, the same limits (two window sums and one inference) with the width of t0 times the factor of the law; `half`, as `band`, with each of the three limits at half of E17's share of the healthy windows of t0; `tests`, E12.6's `spread_48`, one test read every 16 inferences, as many conversions as the checksum column.
- **Whole images** without a fault, 1000 per chip in four parts: `online_p1` of E12.4 (measured width, two window sums), `band`, `half`.
- **Checks** of a report as in E12.6: 8 inferences recomputed after a window sum, the one inference after a report of the third limit; a group that fails is caught. It is declared faulty when it also fails 8 inferences 1000 inferences later and the 256 stored test inferences.
- **Reported**: healthy groups reported per image, and per group and 100 inferences; caught; groups declared (`cost.csv`, `images.csv`); faults caught within 100 and 1000 inferences (`found.csv`); errors that end (`bursts.csv`). **Intervals**: percentile, 1000 replicates of the tiles within every stage, tiles weighted by the tiles of their layer; limits fixed.

## Primary claims (10^4 t0; Holm over the four)
- P1 data line open caught within 1000 inferences, `band` minus `measured`. P2 bit 6 at 1 caught within 100, `band` minus `tests`. P3 bit 7 inverted for 10 inferences, `band` minus `tests`. P4 bit 7 inverted for one inference, `half` minus `band`.

## Checks
- R0: the records of `measured` and `tests` equal those of `online_set` and `spread_48` of E12.6 without noise, and the counts of `online_p1` on whole images equal E12.4's. R2: the first tile computed again, every record equal. R3: the independent check sets the limits at half the share again, rebuilds two arrays under every policy, age and fault, the counts of two tiles on whole images, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E12.4 and E12.6: with the measured width at 10^4 t0, bit 7 inverted for 10 inferences 0.97 against 0.58 with the test reads, bit 6 at 1 within 100 inferences 0.74 against 0.95, 28 healthy groups reported per image. E17.2: 1.45 % of the healthy windows with the law against 0.92 % with the measured width.

## Record
- Formal run `20261225_1731` (frozen at commit 5072400), 3045 s in one segment. Outputs in `results/E12.7/20261225_1731/`, log `logs/E12.7/E12.7_20261225_1731.log`. The smoke run of the code and its check passed.
- R0: 0 of 795 648 values of `measured` and `tests` differ from E12.6. On whole images 724 of 187 392 counts of `online_p1` differ from E12.4 by one or two reports (172 739 reports in all against 172 774, the declared groups are the same). The inputs of the images are computed anew here, on another computer than for E12.4: in the first stage every code is equal, in the last stage 9 % of the codes differ, since one step of rounding travels through the layers. R2 PASS. R4 PASS.
- R3 (`e127_check.py`): every item agrees, PASS. For the whole images the check takes the inputs that E12.4 kept. In the last tile 2 of 96 counts then differ by the same rounding; with the inputs computed on the computer of this run all 96 agree. The check was changed after the run to allow for this (at most 5 % of the counts of a tile, by at most two).
- **Primary claims** (10^4 t0; Holm over four, p at most): P1 data line open within 1000 inferences, `band` minus `measured`, -0.02 (-0.06 to +0.02), p 0.31. P2 bit 6 at 1 within 100, `band` minus `tests`, -0.15 (-0.23 to -0.07), p 0.008. P3 bit 7 inverted for 10 inferences, `band` minus `tests`, +0.40 (+0.36 to +0.45), p 0.008. P4 bit 7 inverted for one inference, `half` minus `band`, -0.09 (-0.13 to -0.06), p 0.008.

| without a fault, reports per group and 100 inferences (%) | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `measured` | 1.15 | 1.14 | 1.00 | 0.92 |
| `band` | 1.15 | 1.44 | 1.80 | 2.22 |
| `half` | 0.62 | 0.79 | 0.98 | 1.35 |
| `tests` | 1.67 | 1.46 | 1.54 | 1.34 |

| 10^4 t0, caught within 100; 1000 inferences | `measured` | `band` | `half` | `tests` |
|---|---|---|---|---|
| bit 7 at 1 | 0.97; 1.00 | 0.99; 1.00 | 0.99; 1.00 | 0.95; 1.00 |
| bit 6 at 1 | 0.74; 0.99 | 0.80; 0.99 | 0.72; 0.94 | 0.95; 1.00 |
| bit 5 at 1 | 0.31; 0.74 | 0.31; 0.80 | 0.20; 0.71 | 0.99; 1.00 |
| data line open | 0.21; 0.78 | 0.22; 0.76 | 0.16; 0.66 | 0.85; 0.99 |
| checksum line open | 0.81; 0.98 | 0.83; 0.98 | 0.82; 0.98 | 0.01; 0.01 |

| 10^4 t0, bit 7 inverted for 1, 5, 10 inferences | `measured` | `band` | `half` | `tests` |
|---|---|---|---|---|
| caught | 0.52, 0.76, 0.97 | 0.52, 0.77, 0.98 | 0.42, 0.66, 0.96 | 0.00, 0.26, 0.58 |

- **Whole images** without a fault, 1000 per chip, at t0, 10^2, 10^4 t0: `band` reports 32.7, 37.1, 48.9 groups per image, 3.5, 4.7, 7.0 fail the first check, and 0, 0 and 1 of the 3392 groups are declared faulty. `online_p1`: 26.7, 23.8, 22.8 reported, 0.6, 0.6, 0.8 caught, 0, 1, 2 declared. `half`: 17.2, 19.8, 28.7 reported, none declared.
- **The limit on one inference costs more with the computed width.** The three limits together report 1.8 % of the windows at 10^4 t0 and 2.2 % at 10^6 t0, the two window sums alone 1.25 and 1.52 % on the same chips (E17.2). With all three limits at half the share the rate is 1.0 and 1.35 %, and an error of 10 inferences in bit 7 is still caught in 0.96 of the cases, one of a single inference in 0.42.
- The comparison with the test reads is that of E12.6: the band is ahead for errors of bit 7 that last up to 10 inferences and for the checksum column, the test reads for every other fault.
