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

## Results
(after the run)
