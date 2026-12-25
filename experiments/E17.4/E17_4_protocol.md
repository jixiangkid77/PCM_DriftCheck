# E17.4 protocol: exact equality, a constant tolerance and online estimates of the width against the band in the running network

Plan: `experiments/E17.4/E17_4_config.py`; code: `experiments/E17.4/E17_4_online_width.py`; independent check: `experiments/E17.4/independent/e174_check.py`. Chips, arrays, inputs, read states, renewals and fault sites are those of E17.2 (chips 8 to 15, arm `timed`).

## Why
- E9.2 compared exact equality, a constant tolerance and online estimates of the width with the band on synthetic arrays under the measured statistics, and E8.4 followed the reports of each rule after a fault had appeared. Both used random weights and uniform inputs. This experiment asks the same two questions in the running network: how many sound groups each rule reports over the life of the array, and how long it goes on reporting a fault that stays.

## Definitions
- **Exact equality** (`exact.csv`): the checksum output and the scaled group sum, both rounded to the step of the data converters, differ. Share of the inferences of the 80 windows, sound groups weighted over the network by the checks of their stage, and the group with a fault (mean over the nine faults, tiles weighted by the tiles of their layer).
- **Rules on windows** of 100 inferences, with the two window limits of E17.2 (largest partial sum, mean square; limits per stage from the development arrays at t0, each at the pair level of E17):

| rule | centre | width |
|---|---|---|
| `constant` | zero | t0 (`zero_t0` of E17.2) |
| `band` (main) | probe read of the last renewal | law (`probe_law` of E17.2) |
| `online_zero` | zero | online, per group, 1024 inferences |
| `online_group` | probe read | online, per group, 1024 inferences |
| `online_group_64` | probe read | online, per group, 64 inferences |
| `online_tile` | probe read | online, one factor per tile, 1024 inferences |

- **Online width**: exponentially weighted mean of the squared statistic over the inferences before the window, in units of the width of t0. A window of w inferences enters with the weight 1 - (1 - 1/T)^w, T the time constant. The first estimate is 1; the 80 windows are passed twice and the second pass is evaluated, so that the start does not matter. `online_tile` uses the mean over the groups of the tile. The limits of the online rules are set on the development arrays at t0 with the online width itself.
- **Fault that appears in use** (`transient.csv`, `phases.csv`): the fault appears at the start of the second pass and stays for its 8000 inferences. The online estimate at that moment is that of the sound group; from then on it sees the windows with the fault. `first`: the first 500 inferences. `late`: from 4000 inferences on. Share of the windows reported with the limits of t0, and `matched`: one factor per stage on both limits so that 1 % of the healthy windows are reported at that age. `nine`: data line open and the eight converter bits.
- **Ages**: t0, 10^2, 10^4, 10^6 t0. **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage, the limits set again in each.

## Primary claims (10^4 t0; Holm over the five)
- P1 `nine`, late, matched, `band` minus `online_group`. P2 the same in the first 500 inferences. P3 `nine`, `online_group`, late minus first. P4 `nine`, late, `band` minus `online_tile`. P5 healthy windows reported over the network, `band` minus `online_group`.

## Checks
- R0: healthy windows of `constant` and `band` equal `zero_t0` and `probe_law` of E17.2. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the records of three tiles on one chip each and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E9.2, 10^4 and 10^6 t0, single inference, ratio readout: constant tolerance 4.45 and 11.65 %, online rules 0.93 to 1.0 %. E8.4: per-group online rules stop reporting a persistent fault within about their time constant; pooled ones keep part of it. E17.2, limits of t0, healthy windows at 10^4 t0: `zero_t0` 3.30 %, `probe_law` 1.45 %.
- The smoke run on the two chips of the smoke run of E17.2, 10^4 t0: `nine` 0.65 with `band` early and late; `online_group` 0.64 early, 0.40 late; `online_tile` 0.66 and 0.64; exact equality reports 64 % of the inferences of sound groups.

## Record
- Formal run `20261225_1518` (frozen at commit ba49699), 274 s in one segment. Outputs in `results/E17.4/20261225_1518/`, log `logs/E17.4/E17.4_20261225_1518.log`. The smoke run of the code and its check passed.
- R0 PASS (0 difference). R2 PASS. R3 (`e174_check.py`): every item agrees, PASS (three tiles on one chip each with every age and fault, every table with its intervals). R4 PASS.
- **Primary claims** (10^4 t0; Holm over five): P1 `nine`, late, `band` minus `online_group` +0.355 (+0.335 to +0.378), p at most 0.010. P2 the same in the first 500 inferences +0.005 (-0.006 to +0.017), p 0.35. P3 `online_group`, late minus first -0.356 (-0.372 to -0.338), p at most 0.010. P4 `nine`, late, `band` minus `online_tile` +0.042 (+0.035 to +0.049), p at most 0.010. P5 healthy windows, `band` minus `online_group` +0.37 percentage points (+0.03 to +0.89), p 0.076.

| rule | healthy windows reported, %, t0; 10^2; 10^4; 10^6 t0 | `nine`, matched, 10^4 t0, first 500 inferences; from 4000 on |
|---|---|---|
| `constant` | 0.98; 0.97; 3.30; 5.89 | 0.43; 0.43 |
| `band` | 1.04; 1.17; 1.45; 1.62 | 0.65; 0.64 |
| `online_zero` | 0.76; 0.98; 1.46; 2.00 | 0.52; 0.05 |
| `online_group` | 0.79; 0.99; 1.08; 1.19 | 0.64; 0.29 |
| `online_group_64` | 0.66; 0.83; 0.92; 1.04 | 0.35; 0.25 |
| `online_tile` | 0.83; 1.04; 1.30; 1.51 | 0.65; 0.60 |

- **Exact equality** reports 67.7, 63.0, 64.0 and 65.5 % of the inferences of the sound groups at t0, 10^2, 10^4 and 10^6 t0, and 80.2, 77.5, 77.0 and 77.1 % of those of the group with one of the nine faults: the residual of a sound group is about one step of the data converters (mean magnitude 1.08, 0.91, 0.95, 1.01 steps).
- **Constant tolerance**: 0.98 % of the healthy windows at t0, 5.89 % at 10^6 t0.
- **Online width per group**: about 1 % of the healthy windows at every age, without a law. A fault that stays widens it: after 4000 inferences `online_group` reports less than half of what it reported at first, `online_zero` a tenth. A shorter time constant loses most of the fault within the first windows.
- **One online factor per tile** loses little (0.65 to 0.60 at 10^4 t0; a stuck checksum device 0.69 to 0.56), since the group with the fault is one of eight. It stays below the band late and needs a mean of the squares of every group in use.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
