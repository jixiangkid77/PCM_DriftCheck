# E12.2 protocol: time to confirm a fault, and what it costs, against checks at regular intervals

Plan: `experiments/E12.2/E12_2_config.py`; code: `experiments/E12.2/E12_2_policies.py`; independent check: `experiments/E12.2/independent/e122_check.py`. Arrays, images, renewals, statistics and window decision are those of E15.1 (set `fresh`, the first 4 device draws, one read state per occasion), its limits, the fault sites and the comparison of probes of E14.2 with its limits.

## Why
- E12 and E12.1 compared ways to verify an alarm. The same products could instead recompute some columns at regular intervals without any checksum, a probe could be read more often than drift requires, and a converter with a stuck bit could be found by watching its bits. What the concurrent rule is worth shows only beside these at the same cost, for faults that stay and for faults that do not.

## Definitions
- **Column error** of an inference: the output of a column times kappa, the drift compensation of the renewal (E15), minus the products recomputed from the stored weights; its spread e, the root of the average of the column's own mean square and that of all columns of its kind over the 256 test inferences of the renewal.
- **Verification** after every report: the 16 data columns and the checksum column of the group for the next 8 inferences; confirmed when the root mean square error of a column passes c8 e. c8, and c1 for a single inference, are set on the healthy arrays of E15's development blocks (4 new draws, `SeedSequence([20261254, 2, block, draw])`, 10^2 and 10^4 t0): 0.1 % of the groups pass per check.
- **Policies**: `online_p1`, `online_rows`, the rules `p1_shrunk` and `rows_shrunk` of E15.1, report at the inference at which a limit is passed; `periodic`, one inference of every group recomputed every 441 inferences (4.6 products per inference and group, what `online_p1` needs with its verifications at a window rate of 1 %), report when a column passes c1 e; `periodic_quarter`, every 1764; `probe`, the probe read every 1000 inferences and compared with that of the last renewal (E14.2's `probe` and `column`); `bits`, a report when one of the bits 7 to 4 of a data converter keeps one value for 1000 inferences although its rarer value had at least the share p in the test inferences, p set so that 1 % of the healthy development arrays are reported per window; `probe+bits`, which uses no checksum between probes; `online_p1+probe`.
- **Stream**: 8 runs of 1000 inferences after the last renewal (t0, or half the age) at 1, 10^2 and 10^4 t0; the phases of the periodic policies are random. A fault that stays is present from the first inference; an intermittent one for 50, 100, 200 or 500 inferences at a random place in each run, and is confirmed only by a report within that time (never by the monitor of the bits, whose window is longer).
- **Reported**: share of the arrays in which the fault is confirmed within 100, 1000 and 8000 inferences, median time; per healthy group, reports per 1000 inferences, confirmations per 10^6 inferences and the share of groups confirmed at least once in 8000; products per inference and group (three for the statistic, the probe term and its square, the learned rows and the verifications included; 2048 analog products per inference and group for comparison). BCa intervals over the blocks (2000 replicates).

## Primary claims (10^4 t0; Holm over six)
- P1: bit 6 stuck at 1 confirmed within 100 inferences, `online_p1` minus `periodic`. P2: data line open within 8000, `online_p1` minus `periodic`. P3: the same, `online_p1+probe` minus `periodic`.
- P4: bit 6 stuck at 1 for 100 inferences, confirmed, `online_p1` minus `periodic`. P5: bit 5 stuck at 1 within 8000, `online_p1+probe` minus `online_p1`. P6: bit 6 stuck at 1 within 1000, `online_p1+probe` minus `probe+bits`.

## Checks
- R2: block 0 computed again, every record equal. R3: the independent check rebuilds the tolerances from all development arrays, every report and verification of some arrays inference by inference, and every value and interval of the tables. R4: every number in this Record traces to a table or the log.

## Known before the run
- Smoke run on 18 development blocks x 4 draws, 10^4 t0 (limits of E14.2's smoke run). Confirmed within 100 and 8000 inferences: bit 6 stuck at 1 `online_p1` 0.75 and 0.99, `periodic` 0.10 and 0.96, `probe+bits` 0.01 and 0.99; data line open `online_p1` 0.15 and 0.54, `periodic` 0.06 and 0.89, `probe+bits` 0.11 and 0.96, `online_p1+probe` 0.25 and 0.97. Bit 6 at 1 for 100 inferences: 0.77, 0.09, 0.03. So P2 is expected to come out negative: for a small fault that stays, column checks at the same cost find more than the rule alone.
- Two changes after earlier smoke runs: the reports of `bits` are verified like all others, and `probe+bits` was added, the cheapest policy without a checksum in use; the error scale of a column takes half of its own and half of the common mean square, as the spread of the rule does.

## Record
- Formal run `20261224_1654` (frozen at commit 2c529ad), 1390 s in one segment. Outputs in `results/E12.2/20261224_1654/`, log `logs/E12.2/E12.2_20261224_1654.log`. The smoke run of the code and its check passed.
- Tolerances: c1 = 6.44, c8 = 4.46; bits with a rarer share of at least 0.023 are watched. R2 PASS. R3 (`e122_check.py`): 23 items agree, PASS (three arrays rebuilt inference by inference). R4 PASS.
- **Primary claims** (10^4 t0; Holm over six, every p 0.003): P1 +0.619 (+0.553 to +0.672). P2 -0.316 (-0.395 to -0.235): for a small fault that stays, column checks with the same number of products find more than the rule alone. P3 +0.033 (+0.012 to +0.066). P4 +0.601 (+0.543 to +0.649). P5 +0.127 (+0.082 to +0.205). P6 +0.598 (+0.537 to +0.652).
- **Faults that stay** (10^4 t0; confirmed within 100, 8000 inferences):

| policy | products per inference and group | false confirmations per 10^6 | data line open | bit 7 at 0 | bit 6 at 1 | bit 5 at 1 | bit 4 at 1 | data column gives 0 | checksum line open | checksum device stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| `online_p1` | 4.89 | 2.9 | 0.21, 0.65 | 0.93, 1.00 | 0.72, 0.98 | 0.23, 0.76 | 0.03, 0.32 | 0.05, 0.32 | 0.63, 0.94 | 0.09, 0.77 |
| `online_p1+probe` | 4.93 | 2.9 | 0.27, 1.00 | 0.93, 1.00 | 0.72, 0.99 | 0.27, 0.89 | 0.04, 0.48 | 0.09, 0.63 | 0.64, 0.94 | 0.09, 0.77 |
| `online_rows` | 131.37 | 0.4 | 0.46, 0.84 | 0.93, 1.00 | 0.84, 0.99 | 0.61, 0.95 | 0.12, 0.45 | 0.16, 0.60 | 0.62, 0.94 | 0.13, 0.79 |
| `periodic` | 4.67 | 0.1 | 0.14, 0.96 | 0.14, 0.98 | 0.10, 0.93 | 0.11, 0.96 | 0.09, 0.89 | 0.06, 0.80 | 0.08, 0.73 | 0.00, 0.14 |
| `periodic_quarter` | 1.17 | 0.1 | 0.04, 0.86 | 0.03, 0.91 | 0.05, 0.76 | 0.05, 0.79 | 0.03, 0.71 | 0.00, 0.47 | 0.01, 0.59 | 0.00, 0.05 |
| `probe` | 0.03 | 0.0 | 0.08, 0.99 | 0.08, 0.67 | 0.03, 0.38 | 0.04, 0.49 | 0.01, 0.23 | 0.05, 0.56 | 0.07, 0.84 | 0.00, 0.13 |
| `bits` | 0.10 | 0.0 | 0.00, 0.85 | 0.00, 0.96 | 0.00, 0.95 | 0.00, 0.99 | 0.00, 0.95 | 0.00, 0.94 | 0.00, 0.01 | 0.00, 0.00 |
| `probe+bits` | 0.13 | 0.0 | 0.08, 1.00 | 0.08, 0.99 | 0.03, 0.97 | 0.04, 0.99 | 0.01, 0.95 | 0.05, 0.94 | 0.07, 0.84 | 0.00, 0.13 |

- **Faults present for 50, 100, 200, 500 inferences** (10^4 t0; confirmed while present):

| policy | data line open | bit 7 at 1 | bit 6 at 1 | bit 5 at 1 |
|---|---|---|---|---|
| `online_p1` | 0.06, 0.16, 0.29, 0.40 | 0.78, 0.86, 0.91, 0.95 | 0.45, 0.68, 0.80, 0.88 | 0.07, 0.19, 0.34, 0.47 |
| `online_p1+probe` | 0.09, 0.23, 0.39, 0.60 | 0.78, 0.86, 0.91, 0.95 | 0.45, 0.69, 0.80, 0.89 | 0.08, 0.22, 0.38, 0.56 |
| `online_rows` | 0.20, 0.37, 0.54, 0.66 | 0.83, 0.89, 0.93, 0.97 | 0.72, 0.82, 0.89, 0.94 | 0.28, 0.53, 0.69, 0.81 |
| `periodic` | 0.05, 0.10, 0.23, 0.50 | 0.03, 0.08, 0.17, 0.41 | 0.03, 0.08, 0.17, 0.41 | 0.03, 0.08, 0.17, 0.41 |
| `probe+bits` | 0.04, 0.08, 0.15, 0.37 | 0.01, 0.03, 0.06, 0.15 | 0.01, 0.03, 0.06, 0.15 | 0.02, 0.04, 0.07, 0.20 |

- **Reading**. The concurrent rule is worth its products where a large error has to be found at once or does not last: bit 6 or 7 of a converter is confirmed after a median of 17 to 59 inferences, against 386 to 676 with column checks at the same cost, and most bursts of 100 inferences are caught. For faults of the data columns that stay, repeated probes with a monitor of the converter bits find as much or more within 8000 inferences with 0.13 products per inference and group, though the monitor needs more gates than the checker (E6.6). Faults of the checksum columns are found best by the concurrent rules, a stuck device there only by them. `online_p1+probe` finds the open line in every array and is within 0.01 of the best policy for stuck bits 7 and 6; dead columns and bit 4 are found better by column checks.
- Of 10^6 inferences of a healthy group 1.6 to 2.9 are confirmed by mistake with `online_p1`, and 1.7 % of the healthy groups within 8000 inferences (10^4 t0); a confirmation should therefore be repeated before anything is replaced.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
