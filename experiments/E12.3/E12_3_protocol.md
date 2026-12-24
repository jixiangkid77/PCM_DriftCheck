# E12.3 protocol: catching and declaring a fault in the running network

Plan: `experiments/E12.3/E12_3_config.py`; code: `experiments/E12.3/E12_3_confirmation.py`; independent check: `experiments/E12.3/independent/e123_check.py`. Chips, tiles, inputs, arrays, fault sites, renewals (arm `timed`) and limits per stage are those of E17; the recomputation of columns and the comparison of a probe with the last renewal are those of E12.2 and E14.2.

## Why
- In E12.2, 1.3 to 2.4 % of the false reports passed the verification as well, because the residual and the column errors share devices and inputs. For the whole network that is 0.5 to 0.9 healthy groups per image, too many to replace anything on one verification. Here a group is declared faulty only when it fails a second time, on inferences far from the first.
- E12.2 gave the monitor of the converter bits a window of 1000 inferences, so it could not report within 100. Here it also has a window of 100.
- E12.2's lasting faults began with a window. Here they begin at a random inference.

## Definitions
- **Check**: the 16 data columns and the checksum column of a group recomputed from the stored weights for the 8 inferences after a report; the group fails if the root mean square error of a column passes c8 times its value at the renewal. A group that fails is **caught**. It is **declared** faulty if it also fails a check on 8 inferences that start 1000 inferences after the report.
- **Policies**: `online_p1`, E17's `p1_shrunk` with limits per stage; `online_dig`, E17's `dig_p1_shrunk`; `periodic`, one inference of every group recomputed every 441 inferences at a random phase, reported past c1; `probe`, the probe read every 1000 inferences and compared with that of the last renewal (E14.2's limits); `bits_1000` and `bits_100`, a bit (7 to 4) of a data converter that kept one value over a window although its rarer value had more than a set share of the 256 test inferences; `probe+bits` with `bits_100`; `online_p1+probe`.
- **Tolerances** per stage from E17's development tiles and chips at t0: c1 and c8 passed by 0.1 % of the healthy checks taken at any time; shares of the monitors so that at most 0.75 % of the healthy group windows are reported, about as many as by the two limits of the rule.
- **Evaluation**: 8000 inferences per group, ages 1, 10^2, 10^4 t0; healthy groups on 8 chips, faults on 4. Lasting faults begin at a random inference among the first 1000 (`SeedSequence([20261261, 4, tile, chip])`); bursts last 50, 100, 200 or 500 inferences, one per 1000. A fault is caught from its onset on; a burst counts as caught only by a check that starts during it.
- **Reported**: per policy the healthy groups reported, caught and declared per image (stages weighted by their group checks per image); digital products per inference and group (`online_p1` 3 for the statistic, `online_dig` 131, `periodic` 2048 / 441; 17 columns x 128 rows x 8 inferences per check; checksum columns, converters and checker are not products and are named in the text); shares of the faults caught within 100, 1000 and 6000 inferences and declared, tiles weighted by the tiles of their layer.
- **Intervals**: percentile over 1000 replicates of the tiles within every stage; tolerances and limits are fixed.

## Primary claims (t/t0 = 10^4; Holm over the six)
- P1: bit 6 stuck at 1 caught within 100 inferences, `online_p1` minus `periodic`; P2: the same minus `bits_100`.
- P3: data line open caught within 6000 inferences, `online_p1` minus `periodic`; P6: within 1000 inferences, minus `bits_100`.
- P4: bit 6 at 1 present for 100 inferences, `online_p1` minus `probe+bits`.
- P5: healthy groups per image, declared minus caught, `online_p1`.

## Checks
- R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the tolerances' statistics of one tile, every report, check and time of three arrays, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- A smoke run on E17's smoke run (18 development tiles, one chip with faults, two ages, a second check after 500 inferences): healthy groups per image at 10^4 t0 reported 50, caught 3.5, declared 0.4 with `online_p1`. Within 1000 inferences `bits_100` caught 0.89 to 0.96 of the stuck bits, dead columns and open lines, `online_p1` 0.98 to 1.00 of the bits 7 and 6 and of the open lines, 0.54 of the dead columns and 0.44 and 0.78 of the bit 4 faults; within 100 inferences 0 to 0.21 against 0.78 to 1.00 for the bits 7 and 6.

## Record
- Formal run `20261225_0145` (frozen at commit 92dbe45), 1234 s in one segment. Outputs in `results/E12.3/20261225_0145/`, log `logs/E12.3/E12.3_20261225_0145.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e123_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (10^4 t0; Holm over six; p at most): P1 +0.640 (0.542 to 0.739), p 0.012. P2 +0.705 (0.617 to 0.791), p 0.012. P3 -0.013 (-0.110 to +0.077), p 0.79: no difference found. P4 +0.719 (0.656 to 0.781), p 0.012. P5 -1.08 healthy groups per image (-1.77 to -0.50), p 0.012. P6 -0.114 (-0.218 to -0.017), p 0.040.

| healthy groups per image, 10^4 t0 | products per inference and group | reported | caught | declared (upper end of the interval) |
|---|---|---|---|---|
| `online_p1` | 4.39 | 22.7 | 1.08 | 0.006 (0.019) |
| `online_dig` | 133.2 | 36.3 | 0.51 | 0.013 (0.032) |
| `periodic` | 4.70 | 0.98 | 0.16 | 0.006 (0.019) |
| `probe` | 0.05 | 0.84 | 0 | 0 |
| `bits_1000` | 0.18 | 2.99 | 0 | 0 |
| `bits_100` | 0.97 | 15.8 | 0.03 | 0 |
| `probe+bits` | 1.02 | 16.7 | 0.03 | 0 |
| `online_p1+probe` | 4.44 | 23.5 | 1.08 | 0.006 (0.019) |

- At t0 and 10^2 t0 `online_p1` reports 27.6 and 27.3 healthy groups per image, catches 0.49 and 0.73 and declares 0 and 0.007. The declared groups are 0, 1 and 1 events at the three ages, against 38, 54 and 88 caught, so the rates declared are upper bounds of a few hundredths per image rather than estimates.
- **Faults that last** (10^4 t0; caught within 100, 1000, 6000 inferences; declared):

| fault | `online_p1` | `online_dig` | `periodic` | `bits_100` | `probe+bits` | `online_p1+probe` |
|---|---|---|---|---|---|---|
| data line open | 0.21, 0.78, 0.89; 0.86 | 0.65, 0.96, 0.98; 0.97 | 0.05, 0.56, 0.90; 0.81 | 0.01, 0.89, 0.97; 0.95 | 0.07, 0.97, 1.00; 0.98 | 0.26, 0.92, 0.99; 0.95 |
| data column gives 0 | 0.05, 0.26, 0.50; 0.39 | 0.37, 0.87, 0.96; 0.94 | 0.02, 0.30, 0.80; 0.65 | 0.02, 0.97, 0.98; 0.97 | 0.03, 0.99, 0.99; 0.99 | 0.06, 0.48, 0.69; 0.58 |
| bit 7 at 0 | 0.99, 1.00, 1.00; 1.00 | 0.99, 1.00, 1.00; 1.00 | 0.07, 0.79, 0.99; 0.98 | 0.02, 0.94, 0.96; 0.96 | 0.07, 0.98, 0.99; 0.99 | 0.99, 1.00, 1.00; 1.00 |
| bit 6 at 1 | 0.73, 0.99, 1.00; 0.99 | 0.93, 1.00, 1.00; 1.00 | 0.09, 0.60, 0.98; 0.90 | 0.03, 0.94, 0.95; 0.95 | 0.04, 0.96, 0.97; 0.97 | 0.73, 0.99, 1.00; 0.99 |
| bit 5 at 1 | 0.31, 0.74, 0.91; 0.90 | 0.81, 0.99, 1.00; 1.00 | 0.10, 0.63, 0.98; 0.94 | 0.03, 0.95, 0.96; 0.96 | 0.06, 0.96, 0.98; 0.97 | 0.33, 0.83, 0.98; 0.94 |
| bit 4 at 1 | 0.02, 0.30, 0.49; 0.40 | 0.34, 0.87, 0.96; 0.93 | 0.06, 0.48, 0.87; 0.79 | 0.01, 0.97, 0.97; 0.97 | 0.02, 0.97, 0.98; 0.97 | 0.02, 0.43, 0.58; 0.53 |
| eight data devices stuck | 0.00, 0.03, 0.17; 0.04 | 0.10, 0.50, 0.79; 0.31 | 0.00, 0.05, 0.18; 0.05 | 0.00, 0.01, 0.02; 0.00 | 0.00, 0.01, 0.07; 0.02 | 0.00, 0.03, 0.20; 0.06 |
| checksum line open | 0.73, 0.92, 0.96; 0.85 | 0.01, 0.04, 0.13; 0.13 | 0.05, 0.39, 0.71; 0.60 | 0.01, 0.03, 0.14; 0.09 | 0.04, 0.48, 0.85; 0.70 | 0.73, 0.92, 0.96; 0.85 |

- **Faults present for 50, 100, 200, 500 inferences** (10^4 t0; caught while present): bit 6 at 1 `online_p1` 0.51, 0.77, 0.89, 0.97, `online_dig` 0.86, 0.93, 0.98, 0.99, `periodic` 0.03, 0.09, 0.16, 0.38, `bits_100` 0.00, 0.03, 0.77, 0.93; bit 5 at 1 `online_p1` 0.10, 0.27, 0.50, 0.66, `bits_100` 0.00, 0.02, 0.78, 0.94; data line open `online_p1` 0.05, 0.22, 0.46, 0.64, `online_dig` 0.35, 0.62, 0.79, 0.90, `bits_100` 0.00, 0.01, 0.66, 0.87.
- **Reading**. Within about 100 inferences the analog checksum with one probe finds bits 7 and 6 of a converter and the faults of its own line, which nothing cheaper does; a check at regular intervals with a period of 441 inferences can catch at most about a fifth of the faults within 100 inferences. From about 200 inferences on a monitor of the converter bits with a window of 100 and a probe read every 1000 inferences finds more of the open lines, dead columns and bits 5 and 4 with a quarter of the products, and bits 7 and 6 almost as often (0.96 to 0.98 against 0.99 to 1.00 within 1000 inferences). It does not replace the checksum for faults of the checksum line. The checksum formed in digital finds the most data faults within 100 inferences, for 30 times the products of `online_p1`, 6.5 % of the group's own products, and with more reports of healthy groups; within 1000 inferences the monitor with the probe finds more dead columns (0.99 against 0.87) and bits 4 (0.97 against 0.82 and 0.87).
- Products are digital multiplications only; checksum columns, their converters, the checker and the monitor are hardware apart (E6.5, E6.6).
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
