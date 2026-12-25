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
