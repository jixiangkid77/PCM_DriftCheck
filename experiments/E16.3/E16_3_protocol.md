# E16.3 protocol: the departures of E16.1 and E16.2 with the width of the band from the variance law

Plan: `experiments/E16.3/E16_3_config.py`; code: `experiments/E16.3/E16_3_computed_width.py`; independent check: `experiments/E16.3/independent/e163_check.py`. Tiles, chips, arrays, read states, inputs, conditions, fault sites and limits are those of E16.1 and E16.2 (first four chips of E17, arm `timed`).

## Why
- E16.1 and E16.2 measured the width of the band at every renewal. E17.2 computes it from the variance law after one measurement at t0. A measured width follows a departure by itself. A computed one follows it only as far as the law contains it. This experiment asks what each departure costs with the computed width.

## Definitions
- **Statistic**: `p1_shrunk` of E17: residual minus the scaled probe read of the last renewal, over the width per group.
- **Widths**
  - `measured`: at the last renewal, as in E16.1 and E16.2.
  - `law` (main): measured once per group at the renewal of t0, before any change of temperature, times the factor of E17.2's law (`law`: inputs of the last renewal, device model of the limits, reads at the temperature of t0).
  - `law_own`: for the arrays of the device models `hermes2` and `pcmlike`, the law of that model.
- **Window values** are the records of E16.1 and E16.2, rescaled per group from the measured width to the other one. The mean squares of the test inferences at the renewals are computed again, since those runs did not store them.
- **Reported** as in E16.1: healthy windows per stage and over the network with E17's limits; detection of E15's 13 faults and the mean over nine, tiles weighted by the tiles of their layer; ages 1, 10^2, 10^4 t0. **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (width `law`, 10^4 t0, windows of healthy groups reported over the network, condition minus `base`; Holm over the seven)
- P1 `unconverged`, P2 `shared`, P3 `gain`, P4 `line_10`, P5 `noise_1`, P6 `cold_20_renewed`, P7 `offset_noise_16`.

## Checks
- R0: the window values of four tiles under every condition, computed again, equal the records of E16.1 and E16.2, and the rates with the measured width equal the tables there. R3: the independent check rebuilds the mean squares of two tiles under every condition, the widths of the law of the two other device models, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.2, eight chips, 10^4 t0: 1.45 % of the healthy windows with the law, 0.86 to 1.04 % with the measured width over the ages.
- The smoke run (one tile per stage, four chips, 10^4 t0): 1.6 % under `base` with the law, 0.5 % `unconverged`, 3.6 % `shared`, 2.2 % `noise_1`, 5.3 % `cold_20_renewed` against 0.9 % with the measured width, 2.7 % `offset_noise_16`.
