# E16.1 protocol: departures from the arrays and images of the limits, with the check in the running network

Plan: `experiments/E16.1/E16_1_config.py`; code: `experiments/E16.1/E16_1_departures.py`; independent check: `experiments/E16.1/independent/e161_check.py`. Tiles, chips, arrays, read states, inputs and limits per stage are those of E17 (arm `timed`), the departures of arrays, converters and temperature those of E16.

## Why
- E16 tested the rule with one pair of limits. Limits per stage are tighter in the later stages, which hold most tiles, so a departure can weigh more there.
- The spread of the statistic is measured on stored images. No experiment has changed the images in use.

## Definitions
- **Conditions**: `base`; device models `hermes2` and `pcmlike`; 0.5 % of the devices not converged; a fifth of the variance of programming error and drift exponent common to a column; 1 % gain error; 2 % compression at full scale; converter offsets of 0.5 steps, without and with a read of the zero input after they have moved; 5, 10 and 20 K warmer, 10 and 20 K colder than at the renewal, outputs rescaled by a probe; at +-20 K also with a renewal at the new temperature; `together`, as in E16. In all of them the read noise of the test inferences has a correlation of 0.65 with the probe's. The inputs come from E17's chips without the departure.
- **Images**: `dim` and `bright`, pixel values times 0.7 and 1.3; `noisy`, Gaussian noise of 25 of 255 steps per pixel and colour; `repeat`, one image all the time. The changed images run through E17's chips; the stored images, probe, gain and spread are unchanged.
- **Evaluation**: E17's 61 tiles, its first 4 chips, 80 windows per group, ages 1, 10^2, 10^4 t0; `none_const`, `p1_shrunk`, `dig_p1_shrunk` with E17's limits per stage. Healthy windows reported per stage and over the network (weighted by group checks per image), the largest tile; detection of E15's 13 faults and the mean over nine, tiles weighted by the tiles of their layer.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (`p1_shrunk`, t/t0 = 10^4, windows of healthy groups reported over the network, condition minus `base`; Holm over the six)
- P1 `hermes2`, P2 `pcmlike`, P3 `together`, P4 `bright`, P5 `noisy`, P6 `repeat`.

## Checks
- R0: the window values of `p1_shrunk` under `base` equal E17's records within the rounding of those. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the tile inputs of every change of the images on one chip, two arrays under every condition, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- A smoke run on E17's smoke run (18 development tiles, one chip) at 10^4 t0: 1.1 % of the healthy windows under `base`, 1.4 % `hermes2`, 4.8 % `pcmlike`, 8.7 % and 1.4 % with offsets of half a step without and with the zero read, 2.0 to 12 % at temperature changes of 10 and 20 K without a renewal and 1.0 to 1.1 % with one, 2.8 % `together`, 0.8 % `dim`, 1.2 % `bright`, 2.2 % `noisy`, 3.9 % `repeat`.

## Record
- Formal run `20261225_0206` (frozen at commit ac6782a), 3177 s in one segment. Outputs in `results/E16.1/20261225_0206/`, log `logs/E16.1/E16.1_20261225_0206.log`. The smoke run of the code and its check passed.
- R0: every window value of `p1_shrunk` under `base` equals E17's within the rounding of those. R2 PASS. R3 (`e161_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (`p1_shrunk`, 10^4 t0, windows of healthy groups reported over the network, points above `base`; Holm over six, every p at most 0.012): `hermes2` +0.16 (0.09 to 0.25), `pcmlike` +2.71 (1.96 to 3.56), `together` +0.67 (0.40 to 0.94), `bright` +0.50 (0.34 to 0.66), `noisy` +3.31 (1.89 to 5.03), `repeat` +2.47 (1.70 to 3.31).

| condition | windows of healthy groups reported at t0, 10^2, 10^4 t0 (%) | largest tile, 10^4 t0 (%) | nine faults, 10^4 t0 |
|---|---|---|---|
| `base` | 0.91, 0.85, 0.77 | 4 | 0.652 |
| `hermes2` | 1.28, 1.10, 0.93 | 7 | 0.732 |
| `pcmlike` | 4.94, 5.40, 3.48 | 20 | 0.770 |
| `unconverged` | 1.13, 0.74, 0.75 | 4 | 0.600 |
| `shared` | 1.16, 1.37, 1.07 | 5 | 0.674 |
| `gain`; `compress` | 0.90, 0.84, 0.77; 0.90, 0.87, 0.78 | 4; 4 | 0.652; 0.652 |
| `offset_05`; `offset_05_zero` | 5.39, 6.39, 7.30; 1.04, 1.01, 0.92 | 28; 4 | 0.649; 0.651 |
| `warm_5_rescaled`, `warm_10_rescaled`, `warm_20_rescaled` | 1.85, 1.23, 0.75; 4.04, 2.42, 1.00; 14.7, 9.29, 3.77 | 4, 5, 15 | 0.656, 0.660, 0.676 |
| `cold_10_rescaled`, `cold_20_rescaled` | 1.94, 3.33, 3.42; 9.00, 11.6, 10.5 | 12, 32 | 0.679, 0.710 |
| `warm_20_renewed`, `cold_20_renewed` | 0.74, 0.96, 0.92; 0.86, 0.73, 0.72 | 7, 6 | 0.645, 0.613 |
| `together` | 1.62, 1.69, 1.43 | 7 | 0.663 |
| `dim`, `bright` | 0.64, 0.68, 0.50; 1.37, 1.27, 1.27 | 4, 7 | 0.642, 0.650 |
| `noisy`, `repeat` | 3.37, 3.78, 4.07; 2.47, 3.11, 3.24 | 40, 34 | 0.642, 0.631 |

- With limits per stage the rule needs the same from its surroundings as with one pair (E16), and departures weigh more: `pcmlike` 3.5 % of the windows against 1.5 % there, an offset of half a step without a read of the zero input 7.3 % against 4.6 %. The limits have to be set for the device at hand. A renewal at the new temperature restores the rate at 20 K above and below; without one a change of 5 K adds 0.9 points at t0 and none at 10^4 t0, one of 10 K up to 3 points.
- The spread is measured on stored images. Darker and brighter images change the rate by less than half a point at t0 and by 0.3 and 0.5 points at 10^4 t0; Gaussian noise of 25 of 255 steps on every image and one image all the time raise it to 2.5 to 4.1 %, in the last stages most (8 and 10 % in stage 4 at 10^4 t0). Test inferences should come from images like the ones in use.
- `none_const` holds its rate under none of `shared` (8.0 % at t0), 20 K above (7.7 %) and `together` (14 %), and a renewal of the probe does not help it.
- Detection changes little: 0.60 to 0.77 under every condition.
- Records (`records/*.npz`) and the inputs of the changed images (`partial/*.npz`) are not in the history; they are attached to the releases of this repository.
