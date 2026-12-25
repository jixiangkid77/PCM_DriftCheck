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
