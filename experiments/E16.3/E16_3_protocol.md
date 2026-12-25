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

## Record
- Formal run `20261225_1625` (frozen at commit 2b53dcd), 529 s in one segment. Outputs in `results/E16.3/20261225_1625/`, log `logs/E16.3/E16.3_20261225_1625.log`. The smoke run of the code and its check passed.
- R0: 0 of 2457600 window values of four tiles differ, and the rates with the measured width equal the tables of E16.1 and E16.2. R3 (`e163_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (width `law`, 10^4 t0, windows of healthy groups reported over the network, points above `base`; Holm over seven): P1 `unconverged` -0.76 (-1.04 to -0.54), p 0.014. P2 `shared` +0.76 (+0.56 to +0.97), p 0.014. P3 `gain` -0.02 (-0.08 to +0.03), p 0.46. P4 `line_10` -0.36 (-0.63 to -0.18), p 0.014. P5 `noise_1` -0.54 (-0.81 to -0.30), p 0.014. P6 `cold_20_renewed` +3.48 (+2.82 to +4.26), p 0.014. P7 `offset_noise_16` -0.16 (-0.35 to +0.04), p 0.24.

| condition | healthy windows reported at t0, 10^2, 10^4 t0 (%), `law` | 10^4 t0, `measured` (%) | nine faults, 10^4 t0, `law`; `measured` |
|---|---|---|---|
| `base` | 0.91, 1.08, 1.30 | 0.77 | 0.664; 0.652 |
| `hermes2`; its own law | 1.28, 1.82, 3.55; 1.28, 1.26, 1.61 | 0.93 | 0.792, 0.739; 0.732 |
| `pcmlike`; its own law | 4.94, 7.70, 6.28; 4.94, 5.80, 4.49 | 3.48 | 0.841, 0.785; 0.770 |
| `unconverged` | 1.13, 0.64, 0.55 | 0.75 | 0.543; 0.600 |
| `shared` | 1.16, 1.78, 2.06 | 1.07 | 0.703; 0.674 |
| `gain`; `compress` | 0.90, 1.04, 1.28; 0.90, 1.08, 1.29 | 0.77; 0.78 | 0.663, 0.664; 0.652, 0.652 |
| `line_10` | 0.81, 0.85, 0.95 | 0.78 | 0.669; 0.670 |
| `noise_05`; `noise_1` | 0.42, 0.76, 0.86; 0.18, 0.54, 0.77 | 0.38; 0.17 | 0.639, 0.591; 0.609, 0.523 |
| `ck_8` | 0.67, 0.89, 1.15 | 0.61 | 0.654; 0.636 |
| `offset_05`; `offset_05_zero`; `offset_noise_16` | 5.39, 7.49, 8.05; 1.04, 1.25, 1.43; 0.62, 0.89, 1.14 | 7.30; 0.92; 0.63 | 0.668, 0.663, 0.647; 0.649, 0.651, 0.615 |
| `warm_5_rescaled`; `warm_20_rescaled`; `cold_20_rescaled` | 1.85, 1.56, 1.26; 14.7, 10.2, 4.12; 9.00, 12.6, 12.0 | 0.75; 3.77; 10.5 | 0.668, 0.688, 0.723; 0.656, 0.676, 0.710 |
| `warm_20_renewed`; `cold_20_renewed` | 6.11, 2.87, 1.54; 0.75, 3.19, 4.78 | 0.92; 0.72 | 0.682, 0.703; 0.645, 0.613 |
| `dim`; `bright`; `noisy`; `repeat` | 0.64, 0.83, 0.77; 1.37, 1.53, 2.04; 3.37, 4.35, 4.95; 2.47, 3.22, 3.98 | 0.50; 1.27; 4.07; 3.24 | 0.653, 0.662, 0.652, 0.639; 0.642, 0.650, 0.642, 0.631 |

- With the computed width the same departures weigh more than with the measured one, in both directions. Gain errors, compression, line resistance, an 8-bit checksum converter and converter noise keep the rate at or below that of `base`. A shared fifth of the variance raises it to 2.1 %. Devices that did not converge add spread at t0 that does not age as the law expects, so the band becomes too wide: 0.55 % of the windows and a detection of 0.54 against 0.66.
- The law has to belong to the device: with the law of another cell `hermes2` reports 3.6 % of the healthy windows, with its own 1.6 %. `pcmlike` starts at 4.9 % at t0, so it needs its own limits as well.
- A renewal of the probe at a new temperature is not enough for the computed width. After a change by 20 K the rate is 6.1 % at t0 (warmer) and 4.8 % at 10^4 t0 (colder). A width measured again at the new temperature brings it to 0.7 to 1.0 %.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
