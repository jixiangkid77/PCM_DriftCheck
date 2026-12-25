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
- Formal run `20261225_1442` (frozen at commit a5670db), 533 s in one segment. Outputs in `results/E17.3/20261225_1442/`, log `logs/E17.3/E17.3_20261225_1442.log`. The smoke run of the code and its check passed.
- R0 PASS (0 difference). R2 PASS. R3 (`e173_check.py`): every item agrees, PASS (three tiles on one chip each with every age and fault, the renewals that contain the fault, every table with its intervals). R4 PASS.
- **Primary claims** (matched, 10^4 t0; Holm over five, p at most 0.010 each). Fault present before the renewal, `probe_law` minus `probe_measured`: P1 `nine` +0.280 (+0.261 to +0.302), P2 bit 5 stuck at 1 +0.286 (+0.233 to +0.338), P3 checksum device stuck +0.564 (+0.520 to +0.605). `probe_law`, before minus after the renewal: P4 data line open -0.366 (-0.442 to -0.298), P5 `nine` -0.072 (-0.081 to -0.064).

| `nine`, matched, fault after; before the renewal | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|
| `zero_law` | 0.507; 0.507 | 0.452; 0.452 | 0.425; 0.425 |
| `probe_law` | 0.644; 0.558 | 0.644; 0.571 | 0.618; 0.562 |
| `probe_measured` | 0.650; 0.291 | 0.656; 0.292 | 0.646; 0.289 |

| 10^4 t0, matched, fault after; before the renewal | `probe_law` | `probe_measured` |
|---|---|---|
| data line open | 0.37; 0.01 | 0.39; 0.01 |
| half of it | 0.09; 0.01 | 0.09; 0.01 |
| two data lines open | 0.87; 0.01 | 0.88; 0.01 |
| data column gives 0 | 0.05; 0.02 | 0.05; 0.01 |
| two data columns shorted | 0.01; 0.01 | 0.01; 0.01 |
| data device stuck | 0.01; 0.01 | 0.01; 0.01 |
| eight data devices stuck | 0.03; 0.01 | 0.03; 0.01 |
| bit 7 at 0 | 0.99; 0.99 | 0.99; 0.60 |
| bit 7 at 1 | 0.98; 0.98 | 0.98; 0.54 |
| bit 6 at 0 | 0.96; 0.96 | 0.97; 0.49 |
| bit 6 at 1 | 0.91; 0.91 | 0.92; 0.38 |
| bit 5 at 0 | 0.72; 0.61 | 0.74; 0.31 |
| bit 5 at 1 | 0.52; 0.46 | 0.56; 0.17 |
| bit 4 at 0 | 0.21; 0.15 | 0.23; 0.08 |
| bit 4 at 1 | 0.11; 0.08 | 0.12; 0.04 |
| converter offset, 4 steps | 0.02; 0.01 | 0.02; 0.01 |
| 8 steps | 0.10; 0.05 | 0.11; 0.04 |
| gain -20 % | 0.00; 0.01 | 0.01; 0.01 |
| checksum line open | 1.00; 0.50 | 1.00; 0.05 |
| checksum device stuck | 0.71; 0.69 | 0.73; 0.13 |
| checksum converter, bit 9 at 1 | 0.97; 0.97 | 0.97; 0.36 |
| bit 7 at 1 of it | 0.97; 0.97 | 0.97; 0.36 |
| word line open | 0.01; 0.01 | 0.01; 0.01 |
| broken before the checksum columns | 0.01; 0.01 | 0.01; 0.01 |
| input bit 7 at 1 | 0.10; 0.07 | 0.10; 0.04 |
| input bit 7 at 0 | 0.01; 0.01 | 0.01; 0.01 |
| line open and bit 5 at 1 of another column | 0.63; 0.44 | 0.65; 0.16 |

- **Width**. With the width measured at a renewal that contains the fault, the faulty group widens its own band, and `nine` falls to 0.29 at every age. The width of the law is not touched by the fault: bits 7 and 6 stuck in one state, faults of the checksum converter and a stuck checksum device are reported as often as a new fault, bits 5 and 4 in 0.7 to 0.9 of its share.
- **Centre**. The renewed centre takes over what a fault adds for the probe input. An open data line, half of it, two open lines and a dead column are then hardly reported any more, whatever the width; an open checksum line keeps about half. With the centre at zero nothing is taken over, but fewer faults are found in the first place.
- **Groups without a fault** (`probe_law`, limits of t0, 10^4 t0): 76 % of the 3392 groups are never reported in 80 windows, 7.5 % in more than 5 % of them, 0.06 % in more than half; the tenth with most reports makes 80 % of all. A tile reports one of its groups or more in 8.1 % of the windows, against 9.2 % for independent groups.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
