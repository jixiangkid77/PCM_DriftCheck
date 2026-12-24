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
