# E14.2 protocol: fault classes in use, at a renewal, and their cost

Plan: `experiments/E14.2/E14_2_config.py`; code: `experiments/E14.2/E14_2_faults.py`; independent check: `experiments/E14.2/independent/e142_check.py`. Arrays, images, renewals, statistics and window decision are those of E15.1 (set `fresh`, the first 4 device draws, one read state per occasion), the limits those of its run.

## Why
- On the network only open lines, stuck devices and stuck converter bits have been run (E14.1, E15). Rows, dead or shorted columns, the checksum converter, offsets, gain and pairs of faults have not, nor has their accuracy cost.
- A probe that is read with a fault present takes the fault into the correction, and the residual no longer shows it (E14.1). Whoever renews the probe holds the previous one, and the two can be compared.

## Definitions
- **Faults** (`FAULTS`, 34 classes) of one group, or of a row of the tile, at sites drawn per array: one polarity of a data line open, over its whole length or over the half behind row 64; both polarities open; a converter that gives 0; two neighbouring data columns shorted (both give the mean); one or eight devices stuck; bits 7 to 4 of a data converter stuck; offsets of 1, 2, 4 and 8 steps and a loss of gain of 5 and 20 %; the checksum line open in one or both polarities, a checksum device stuck, bits 9 to 6 of its 10-bit converter stuck at 1; a word line open (the row gives nothing), broken before the checksum columns (only these lose the row), the highest bit of its input stuck at 1 or 0; two data lines of the group open; one line open and bit 5 of another converter stuck at 1.
- **In use**: the fault appears after the last renewal (t0, or half the age). Share of the windows of 100 inferences in which the group is reported, at a window rate of exactly 1 % for the healthy groups (`in_use_<rule>`); *persistently* reported, at least 10 % of the group's 80 windows with the limits of t0.
- **At the next renewal**, at the age itself, the fault present: the checker compares what it reads with the previous renewal. Per array: `probe`, the largest |P - P'| / spread' over the groups; `spread`, the largest ratio of the mean squares in the test inferences; `column`, the largest change of a data column's probe code after one common factor, over the mean magnitude of the codes; `row`, the largest projection of these changes on the target weights of a row (scaled to length 1), over their spread (root of the median square / 0.455, plus 0.3 steps). Limits: the 99.75 % quantiles over the healthy arrays of E15's development blocks (new draws, `SeedSequence([20261253, 2, block, draw])`, ages 10^2 and 10^4), so that together at most 1 % of the arrays are reported per renewal. A code of more than 4 steps at the zero input is reported as well.
- **After that renewal**: windows reported when probe and spread were taken with the fault (`after_renewal_<rule>`).
- **Network**: one fault in every tile (E14's column sites; the row of column j is 7 j + 3 modulo the rows), 8-bit tiles, t0, three device seeds, 1000 test images; loss against the same seed without a fault, percentile interval over the images.
- Rules `none_shrunk`, `p1_shrunk` (main), `rows_shrunk`; ages 1, 10^2, 10^4 t0. BCa intervals over the blocks (2000 replicates).

## Primary claims (`p1_shrunk`, 10^4 t0; Holm over six)
- P1: arrays without a fault reported at a renewal, minus 1 %.
- P2: data line open: reported at the renewal minus persistently reported in use. P3: its windows after a renewal with the fault minus before.
- P4: word line open: windows in use minus 1 %. P5: reported at the renewal minus arrays without a fault.
- P6: bit 5 stuck at 1: reported in use or at the renewal minus persistently in use.

## Checks
- R0: the windows of the healthy groups and of the faults in common equal E15.1's records at t0 (later ages use other read states). R2: block 0 computed again, every record equal.
- R3: the independent check rebuilds the comparisons of a part of the development arrays, some arrays with every fault, predictions of the network for a part of the images, every estimate of the tables, and the intervals of a part of the rows and of the primary claims. R4: every number in this Record traces to a table or the log.

## Known before the run
- A smoke run on 18 development blocks x 2 draws and a trial of the comparisons on the same blocks x 16 draws (10^4 t0). In use, `p1_shrunk`: data line open 0.30 of the windows (0.50 persistently), bit 5 stuck at 1 0.47 (0.61), a shorted pair, offsets up to 4 steps, gain and row faults about 0.01. At the renewal: data line open and bit 4 stuck at 1 in every array, a dead column in 0.72. The comparison `row` was added after the trial because the others found an open word line in 0.08 to 0.10 of the arrays, and it alone 0.39.

## Record
- Formal run `20261224_1521` (frozen at commit b88f0b1). First segment 15:21 to 16:22: every development array and block and one of the three network runs; two network runs ended for lack of memory beside other work, and the second segment (`--resume`, 16:23, 1731 s) computed them and the tables. Outputs in `results/E14.2/20261224_1521/`, log `logs/E14.2/E14.2_20261224_1521.log`. The smoke run of the code and its check passed.
- R0: 1 168 320 window values at t0 equal E15.1's. R2 PASS. R3 (`e142_check.py`): 41 items agree, PASS (three arrays with every fault, predictions of the network on the first 100 images). R4 PASS.
- Without a fault: `p1_shrunk` reports 0.80, 0.86 and 0.70 % of the windows at t0, 10^2 and 10^4 t0; 2.8 to 3.6 % of the groups are persistently reported; a renewal reports 4.1 % of the arrays at t0 (2.0 to 7.4) and 2.0 % at 10^2 and 10^4 t0 (0.8 to 4.5), more than the intended 1 %. Each report costs one verification.
- Faults at 10^4 t0 (`faults.csv`; shares of the windows, `persistent`, `renewal`, `either` and `after` shares of the arrays; loss: one fault in every tile, t0, points of accuracy, 3000 predictions, fault-free 93.5 %):

| fault | windows in use, `p1_shrunk` | `rows_shrunk` | persistently | at the next renewal | either | windows after that renewal | loss |
|---|---|---|---|---|---|---|---|
| data line open, one polarity | 0.29 | 0.56 | 0.41 | 1.00 | 1.00 | 0.01 |  |
| half of it | 0.11 | 0.23 | 0.16 | 0.87 | 0.87 | 0.01 | 1.2 |
| data column gives 0 | 0.08 | 0.27 | 0.15 | 0.57 | 0.58 | 0.01 | 0.9 |
| two data columns shorted | 0.02 | 0.02 | 0.04 | 0.44 | 0.46 | 0.01 | 0.5 |
| data device stuck | 0.02 | 0.02 | 0.03 | 0.01 | 0.04 | 0.01 |  |
| eight data devices stuck | 0.05 | 0.12 | 0.10 | 0.08 | 0.16 | 0.01 |  |
| bit 7 at 0 | 0.98 | 0.99 | 0.99 | 0.98 | 0.99 | 0.13 |  |
| bit 6 at 1 | 0.83 | 0.92 | 0.92 | 1.00 | 1.00 | 0.06 |  |
| bit 5 at 0 | 0.62 | 0.92 | 0.82 | 0.58 | 0.90 | 0.04 |  |
| bit 5 at 1 | 0.37 | 0.75 | 0.55 | 1.00 | 1.00 | 0.03 |  |
| bit 4 at 0 | 0.09 | 0.34 | 0.18 | 0.24 | 0.37 | 0.02 |  |
| bit 4 at 1 | 0.07 | 0.21 | 0.12 | 1.00 | 1.00 | 0.02 |  |
| converter offset, 4 steps | 0.02 | 0.03 | 0.04 | 0.01 | 0.05 | 0.01 |  |
| 8 steps | 0.04 | 0.11 | 0.07 | 1.00 | 1.00 | 0.02 | -0.1 |
| gain -20 % | 0.02 | 0.02 | 0.03 | 0.04 | 0.07 | 0.01 | -0.1 |
| checksum line open | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.03 |  |
| checksum device stuck | 0.64 | 0.80 | 0.89 | 0.42 | 0.89 | 0.08 |  |
| checksum converter, bit 9 at 1 | 0.92 | 0.92 | 1.00 | 1.00 | 1.00 | 0.16 |  |
| word line open | 0.02 | 0.02 | 0.04 | 0.44 | 0.46 | 0.01 | 1.2 |
| broken before the checksum columns | 0.02 | 0.03 | 0.05 | 0.02 | 0.07 | 0.01 |  |
| input bit 7 at 1 | 0.03 | 0.07 | 0.06 | 0.92 | 0.93 | 0.01 | 10.8 |
| input bit 7 at 0 | 0.02 | 0.02 | 0.03 | 0.05 | 0.08 | 0.01 | 3.8 |
| two data lines open | 0.79 | 0.96 | 0.92 | 1.00 | 1.00 | 0.01 |  |

- **Primary claims** (Holm over six): P1 +1.05 points (-0.18 to +3.51), p 0.12. P2 +0.586 (+0.496 to +0.673), p 0.003. P3 -0.281 (-0.338 to -0.232), p 0.003. P4 +0.75 points (+0.39 to +1.22), p 0.003. P5 +0.418 (+0.344 to +0.492), p 0.003. P6 +0.455 (+0.369 to +0.535), p 0.003.
- **What the comparison of renewals adds**: a fault that is present at a renewal disappears from the residual (data line open 0.29 to 0.01 of the windows), but the renewal itself reports it: open lines and bits stuck at 1 in every array (these bits by the read of the zero input), bits 7 and 6 stuck at 0 in 0.98 and 0.88, a dead column in 0.57, a shorted pair in 0.44, an open word line in 0.44 against 0.02 in use.
- **What stays unfound** by both: single data devices and eight of them, gain errors and offsets up to 4 steps (20 % of gain or 8 steps in every tile cost no accuracy), bit 4 stuck at 0 in 0.63 of the arrays, half of the dead columns and open word lines, and the highest input bit stuck at 0. That last fault costs 3.8 points with one in every tile (in the first layer, whose inputs are signed, it is the sign) and is found in 0.08 of the arrays: in the tiles evaluated here it changes 1.3 % of the inferences, and the probe has few inputs above half of the range. A row fault changes data and checksum columns alike, so no checksum over the columns shows it.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
