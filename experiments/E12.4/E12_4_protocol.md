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
