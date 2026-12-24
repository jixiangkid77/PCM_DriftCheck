# E12.4 protocol: continuous operation without a fault, and test reads against the checksum

Plan: `experiments/E12.4/E12_4_config.py`; code: `experiments/E12.4/E12_4_continuous.py`; independent check: `experiments/E12.4/independent/e124_check.py`. Chips, tiles, arrays, renewals (arm `timed`), rule and limits per stage are those of E17; first check, faults, onsets and bursts those of E12.3.

## Why
- E12.3 found 0, 1 and 1 healthy groups declared faulty at the three ages, in 8000 inferences per group: a tenth of an image series for the first stage. The rate per image cannot be read from two events.
- A group whose columns are far off in the present read state fails the second check of 8 inferences more often than another one, so the two checks are not independent. The renewal has a better reference: the 256 stored test inferences and the errors they had then.
- E12.3 compared the rule with a probe every 1000 inferences. Test reads can come as often as the windows of the rule, and the converters can be tested apart from the array.

## Definitions
- **Images**: 1000 test images per chip from 4000 that no experiment used (positions 5628 to 9627 of E14's permutation, every image on two chips), in four parts of 250 with a read state each. Every tile is watched on every output position of its layer in the order of computation: 1024 to 16 inferences per image from the first stage to the last.
- **Policies**: `online_p1`, E17's `p1_shrunk` with limits per stage; `tests_100`, every 100 inferences the probe input and two references at the data converters (codes 85 and -86, in which every bit takes both values): a group is reported when the probe code of a data column has moved from that of the renewal, after one common factor, by more than a limit, or a reference is off by more than 4 steps; `both`. `tests_100` uses no checksum column and takes 3 of 103 reads.
- **Checks**: the first as in E12.3 (8 inferences after the report, 17 columns recomputed). A group that fails is caught. Second check 1000 inferences after the report: `short`, 8 inferences in use, as in E12.3; `stored`, the 256 test inferences of the last renewal once more, largest rms error of a column over its value at the renewal; `twice`, both. A group that fails it is declared faulty.
- **Limits** per stage from E17's development tiles and chips: the check on the stored inferences and the change of a probe column at every age with 4 read states, passed by 0.1 % and 0.75 % of the healthy groups.
- **Healthy groups** reported, caught and declared per image (stages weighted by their group checks per image), number of events, of the groups concerned, and an upper 95 % bound from the counts (gamma approximation for a weighted sum of Poisson counts); reports in the last 1009 inferences of a part, whose second check would lie outside, are left out with their inferences. Per day at 30 images per second.
- **Faults**: E12.3's 16 on 4 chips and its bursts: caught within 100, 1000 and 6000 inferences of the onset, declared; tiles weighted by the tiles of their layer. `by_stage.csv`: caught within the inferences of one and of ten images, per stage, for these policies and those of E12.3.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (10^4 t0; Holm over the five)
- P1 data line open and P2 bit 6 at 1, caught within 100 inferences, `tests_100` minus `online_p1`. P3, P4 bit 6 at 1 present for 50 and for 100 inferences, `online_p1` minus `tests_100`. P5 a column that gives 0, declared by `online_p1`, second check `stored` minus `short`.

## Checks
- R0: the inference at which `online_p1` catches a fault equals E12.3's. R2: the faults of tile 0 computed again, every record equal. R3: the independent check rebuilds the inputs of two tiles in the first images, the counts of all their groups in one part, the faults and bursts of two arrays, the limits' statistics of one development tile, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E12.3's tables. Smoke runs on E17's smoke run (18 development tiles, 1 chip, 200 images of E14's evaluation): a second check on 256 consecutive inferences in use declared a healthy group where the short one declared none, because the errors follow the content of the image; the stored inferences took its place. A first version of the test reads used the zero input and missed the bits stuck at 0; the references replaced it. In the last smoke run `tests_100` caught the open line within 100 inferences more often than the rule by 0.72.

## Record
- Formal run `20261225_0541` (frozen at commit c864905), 5059 s in one segment. Outputs in `results/E12.4/20261225_0541/`, log `logs/E12.4/E12.4_20261225_0541.log`. The smoke run of the code and its check passed.
- R0 PASS (11712 cases, 0 differ). R2 PASS. R3 (`e124_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (Holm over five; p at most): P1 +0.514 (0.399 to 0.616), p 0.010. P2 +0.041 (-0.066 to +0.154), p 0.46. P3 +0.132 (0.046 to 0.213), p 0.012. P4 -0.057 (-0.126 to +0.011), p 0.22. P5 +0.105 (0.049 to 0.171), p 0.010.

| healthy groups per image, at t0 / 10^2 / 10^4 t0 | `online_p1` | `tests_100` |
|---|---|---|
| reported | 26.8 / 23.8 / 22.9 | 6.7 / 16.4 / 52.6 |
| caught by the first check | 0.58 / 0.59 / 0.86 | 0.01 / 0.13 / 0.19 |
| declared, second check `short`, with (events, groups concerned of 3392) | 0.0054 (30, 13) / 0.0072 (41, 23) / 0.0079 (30, 26) | 0 / 0.029 (173, 1) / 0.0077 (36, 4) |
| `stored` | 0.0013 (3, 2) / 0.0042 (10, 4) / 0.0057 (16, 2) | 0 / 0.101 (607, 2) / 0.061 (253, 3) |
| `twice` | 0 (0, 0) / 0.0005 (3, 1) / 0.0008 (2, 2) | 0 / 0.029 (173, 1) / 0.0056 (26, 2) |

| caught within 100 / 1000 inferences of the onset, 10^4 t0 | `online_p1` | `tests_100` | `both` |
|---|---|---|---|
| data line open | 0.21 / 0.78 | 0.72 / 0.99 | 0.78 / 0.99 |
| data column gives 0 | 0.05 / 0.26 | 0.46 / 1.00 | 0.48 / 1.00 |
| bit 7 at 1 | 0.89 / 1.00 | 0.77 / 1.00 | 0.97 / 1.00 |
| bit 6 at 1 | 0.73 / 0.99 | 0.77 / 1.00 | 0.90 / 1.00 |
| bit 5 at 1 | 0.31 / 0.74 | 0.78 / 1.00 | 0.82 / 1.00 |
| bit 4 at 1 | 0.01 / 0.30 | 0.65 / 0.99 | 0.65 / 0.99 |
| checksum line open | 0.73 / 0.92 | 0.01 / 0.01 | 0.73 / 0.92 |

| present for 50 / 100 / 200 inferences, caught, 10^4 t0 | `online_p1` | `tests_100` | `both` |
|---|---|---|---|
| data line open | 0.05 / 0.22 / 0.46 | 0.36 / 0.74 / 0.88 | 0.38 / 0.76 / 0.90 |
| bit 7 at 1 | 0.84 / 0.93 / 0.98 | 0.38 / 0.82 / 0.93 | 0.89 / 0.96 / 0.99 |
| bit 6 at 1 | 0.51 / 0.77 / 0.89 | 0.38 / 0.82 / 0.93 | 0.67 / 0.91 / 0.98 |
| bit 5 at 1 | 0.10 / 0.27 / 0.50 | 0.40 / 0.83 / 0.94 | 0.45 / 0.86 / 0.96 |

- **Reading, faults**. A probe input and two converter references every 100 inferences find every data fault that stays at least as often as the checksum within 1000 inferences, and all but the two top bits also within 100. They find an open line, a dead column and the lower bits far more often. The checksum is ahead for the top bits: within 100 inferences for bit 7, and for bits 7 and 6 when the fault is there for 50 inferences or less. Only the checksum sees faults of its own column. With both, a fault of bits 7 and 6 is caught within 100 inferences in at least 0.90 of the cases at 10^4 t0.
- **Reading, healthy groups**. The rate of 0 to 0.006 per image of E12.3 was 0.005 to 0.008 on this larger sample with the same second check, and 0 to 0.0008 with both second checks. The events are not independent: a group whose devices are off in one read state is declared again and again until the state changes, so the upper bounds from the numbers of events are too narrow, and the number of groups concerned is the more useful figure. With `twice` it is 0, 1 and 2 of 3392 groups in 1000 images, with exact upper 95 % bounds of 3.0, 4.7 and 6.3, for the rule and for the test reads alike, although the latter have 173 and 26 events against 3 and 2. All events of the rule are in the first two stages. Such a group computes with larger errors than 99.9 % of the healthy ones in the development tiles; the consequence of a declaration is a renewal or a new programming of its columns. At 30 images per second 0.0008 per image is still 2000 declarations a day if nothing is done.
- **Limits**. The test reads take 3 % of the reads of the array and need the codes of the probe at the renewal and a limit per stage; they report more healthy groups than the rule at 10^4 t0 (53 against 23 per image), because the probe outputs move with drift and read noise between renewals. `tests_100` was compared at one interval only. Its median delay cannot be shorter than half the interval.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
