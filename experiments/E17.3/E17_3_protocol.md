# E17.3 protocol: a fault that is already there when the band is renewed

Plan: `experiments/E17.3/E17_3_config.py`; code: `experiments/E17.3/E17_3_fault_before_renewal.py`; independent check: `experiments/E17.3/independent/e173_check.py`. Chips, arrays, inputs, read states, limits and rules are those of E17.2 (chips 8 to 15, arm `timed`).

## Why
- E14.2 took centre and width of the band from a renewal in which the fault was present. Both then contained the fault, and the converter faults that the rule finds in use were hardly reported any more. The width of the law contains no measurement of the array after t0. This experiment asks how much of a fault stays visible when only the centre is renewed with it.

## Definitions
- **Fault present**: `after`, it appears between the last renewal and the use, as in E17.2; `before`, it was there at the last renewal (half the age), so that the probe read and the 256 test inferences contain it, and it is there in use. At t0 the arrays are without a fault in both cases.
- **Rules** of E17.2: `zero_law` (centre at zero; nothing is taken from a renewal), `probe_law` (main; the centre is taken from the renewal, the width from t0 and the law), `probe_measured` (both from the renewal). The mean square of the group with the fault enters the width of `probe_measured` as in E15.1, half by itself and half by the mean of the array; a fault of a row (`word_line_open`, `word_line_break`, `dac_7_1`, `dac_7_0`) enters every group of the tile.
- **Faults**: the 34 classes of E14.2 at the sites of E17.2; ages in use 10^2, 10^4, 10^6 t0; windows of 100 inferences, limits per stage of t0, and `matched`, one factor per stage on both limits so that 1 % of the healthy windows of E17.2 are reported at that age. Tiles weighted by the tiles of their layer. `nine`: data line open and the eight converter bits.
- **Groups without a fault** (`groups.csv`), from the healthy records of E17.2 with the limits of t0: the share of its 80 windows in which each of the 3392 groups is reported (424 groups on 8 chips), how many groups never are, how many in more than 5 % and 50 %, and what part of the reports comes from the tenth of the groups with most; over the network, windows in which a tile reports one of its groups or more, beside the value for independent groups.
- **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage, the limits set again in each.

## Primary claims (matched, 10^4 t0; Holm over the five)
- Fault present before the renewal, `probe_law` minus `probe_measured`: P1 `nine`, P2 bit 5 stuck at 1, P3 checksum device stuck. `probe_law`, before minus after the renewal: P4 data line open, P5 `nine`.

## Checks
- R0: for the 13 faults of E17.2, present after the renewal, every window value equals the record of E17.2. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the records of three tiles on one chip each, with the renewal that contains the fault, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E14.2, 10^4 t0, windows reported after a renewal with the fault, measured width: data line open 0.01, bit 6 at 1 0.06, bit 5 at 1 0.03, checksum device 0.08. E17.2, chips 8 to 15, fault after the renewal, 10^4 t0, matched: `nine` with the measured width 0.013 above that with the law (0.003 to 0.020). A trial and the smoke run on the two chips of the smoke run of E17.2, 10^4 t0, matched: `nine` before the renewal 0.57 with `probe_law` and 0.29 with `probe_measured`, after it 0.66 with both.

## Record
