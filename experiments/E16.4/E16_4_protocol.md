# E16.4 protocol: read noise that is new in every input, with the limits and the law unchanged

Plan: `experiments/E16.4/E16_4_config.py`; code: `experiments/E16.4/E16_4_read_noise.py`; independent check: `experiments/E16.4/independent/e164_check.py`. Tiles, chips (0 to 7), arrays, inputs, renewals, fault sites and limits are those of E17 (arm `timed`), the law that of E17.2, the noise per input that of E16.2.

## Why
- The limits and the law treat the read noise as a state that holds from one renewal to the next. A device also has noise that changes from one input to the next. E16.2 tested half of the variance as new in every input, on four chips, with the measured width. This experiment takes the other end, all of it new in every input, on eight chips, with the width that the band uses.

## Definitions
- **Conditions** (`new_in_every_input`): `state`, none (E17); `half`, half of the variance; `all`, the whole variance. The noise enters every read: probe, test inferences and use.
- **Widths**: `law` (main), measured at the renewal of t0 times the factor of E17.2's law; `measured`, at the last renewal. Neither the limits nor the law know of the condition.
- **Reported**: healthy windows per stage and over the network; detection of E15's 13 faults and the mean over nine, tiles weighted by the tiles of their layer; ages 1, 10^2, 10^4, 10^6 t0. **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (width `law`, 10^4 t0, `all` minus `state`; Holm over the two)
- P1 healthy windows reported over the network. P2 the nine faults.

## Checks
- R0: under `state` the window values of the healthy groups equal E17's within the rounding of those. R2: the first tile computed again, every record equal. R3: the independent check rebuilds the records of two tiles on one chip each under every condition, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E16.3: `noise_white` (half) 0.85 % of the healthy windows and 0.661 of the nine faults at 10^4 t0 with the width of the law, against 1.30 % and 0.664 without. The smoke run (four tiles, two chips): 1.3 % with `all`, 1.1 % with `state` at 10^4 t0.

## Record
- Formal run `20261225_1722` (frozen at commit a013cd7), 556 s in one segment. Outputs in `results/E16.4/20261225_1722/`, log `logs/E16.4/E16.4_20261225_1722.log`. The smoke run of the code and its check passed.
- R0 PASS (0 of 1 085 440 window values differ beyond the rounding of E17's records). R2 PASS. R3 (`e164_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (10^4 t0; Holm over two, p at most): P1 healthy windows -0.67 (-0.90 to -0.48), p 0.004 (points). P2 `nine` -0.006 (-0.011 to -0.002), p 0.006.

| new in every input | windows of healthy groups reported over the network (%), width `law` (`measured`), t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 | `nine`, width `law`, t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|---|---|---|---|
| `state` | 1.14 (1.14) | 1.02 (0.79) | 1.25 (0.71) | 1.52 (0.75) | 0.605 | 0.655 | 0.662 | 0.659 |
| `half` | 0.49 (0.49) | 0.65 (0.41) | 0.81 (0.41) | 1.18 (0.55) | 0.598 | 0.650 | 0.656 | 0.655 |
| `all` | 0.21 (0.21) | 0.33 (0.16) | 0.58 (0.27) | 0.85 (0.36) | 0.592 | 0.644 | 0.656 | 0.647 |

- Noise that is new in every input averages out over a window, while a state of the noise shifts the residual of a group for the whole window. The rate therefore falls, most at t0, where read noise is a larger part of the spread. The detection of the nine faults changes by at most 0.013 at any age.
- The limits come from arrays with the noise as a state. Set for noise in every input they would be tighter; that is not tested here.
- The smoke run (four tiles, two chips) had the order of the two conditions reversed.
