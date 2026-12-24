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
