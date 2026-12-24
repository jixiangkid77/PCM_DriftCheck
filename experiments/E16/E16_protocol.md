# E16 protocol: the rule on arrays and converters that depart from those of its limits

Plan: `experiments/E16/E16_config.py`; code: `experiments/E16/E16_nonideal.py`; independent check: `experiments/E16/independent/e16_check.py`. Arrays, images, faults, statistics and window decision are those of E15.1 (set `fresh`, the first 4 device draws), the limits those of its run, set on arrays of the device model `hermes1` with ideal converters.

## Why
- E15 and E15.1 set the limits and evaluate the rules on arrays of one device model with ideal converters at one temperature, and with read states that are either independent between two occasions or new in every inference. Here the limits stay as they are and the arrays, the converters, the read noise and the temperature change, to find what the rule tolerates and what the checker has to do about the rest.

## Conditions (one read state per occasion unless noted; what is random is drawn from `SeedSequence([20261251, 1, block, draw, condition])`)
- `base`: no departure. `hermes2`, `pcmlike`: arrays of the other two device models of E9.
- `unconverged`: 0.5 % of the devices hold a conductance uniform over the range instead of their target. `shared`: 20 % of the variance of the programming error and of the drift exponent is common to the devices of a column.
- `noise_white`: half of the read-noise variance is new in every inference. `noise_corr`: the read state of the test inferences has correlation 0.5 with that of the probe, the state in use 0.2 (for 1/f noise about the values after a second and after an hour); `noise_corr_test_later`: 0.2 for both.
- `gain`: gain errors of 1 % rms of the columns' converters. `compress`: y (1 - 0.02 (y / FS)^2).
- `offset_025`, `offset_05`, `offset_1`: converter offsets of 0.25, 0.5 and 1 step (of the data converters) rms, drawn anew at every renewal and before use; `_zero`: a read of the zero input at every renewal and before use is subtracted from the codes.
- Temperature in use 5, 10 or 20 K above (`warm`) or below (`cold`) the 300 K of the renewal: every conductance times exp(-Ea/k (1/T - 1/T0)), Ea = 0.21 eV at zero and 0.08 eV at full conductance, linear in the target, with a standard deviation of 15 meV between devices. `rescaled`: the outputs are scaled before conversion so that the probe has the summed magnitude it had at the last renewal (three iterations); `renewed`: then probe and spread are taken again at the new temperature.
- `together`: `hermes2`, `unconverged`, `shared`, `gain`, `compress`, `offset_05_zero` and `warm_20_renewed` at once.

## Rules
- `none_const` (nothing subtracted, the common spread measured at t0), `none_shrunk`, `p1_array`, `p1_shrunk` (main), `p4_shrunk`, `rows_shrunk`; ages 1, 10^2 and 10^4 t0, renewals at t0 and at half the age.

## Reported
- Windows of healthy groups reported with the limits of E15.1 (`window_rate`) and its largest value over the blocks; detection per fault and averaged over the nine faults of E15, with a window rate of exactly 1 % under the condition (`power`) and with the limits of E15.1; its difference to `base`; the spread in use over the spread measured. BCa intervals over the blocks (2000 replicates).
- **Primary claims** (`p1_shrunk`, 10^4 t0; Holm over six): `window_rate` minus 1 % under `hermes2`, `pcmlike`, `noise_corr`, `offset_05_zero`, `warm_20_renewed` and `together`.

## Checks
- R0: the windows of `base` equal the records of E15.1 for the rules and ages in common. R2: the last block computed again, every record equal.
- R3: the independent check rebuilds some arrays under every condition, every estimate of the tables, and the intervals of a part of the rows and of the primary claims. R4: every number in this Record traces to a table or the log.

## Known before the run
- Trials on 18 development blocks x 4 draws, 10^4 t0, windows reported for one probe with the spread `array` and `shrunk`: `pcmlike` 1.97 and 2.19 %, `unconverged` 1.57 and 1.04 %, `shared` 0.94 and 0.83 %, `noise_corr` 1.01 and 0.89 %, `offset_05_zero` 0.94 and 0.83 %, 10 K below 2.68 and 2.36 %, `warm_20_renewed` 1.02 and 1.12 %, `together` 2.92 and 1.15 %. With the spread `array` and 2 draws at 10^4 t0: `offset_05` 4.9 %, `offset_1` 14.6 %, without a zero read. So the limits are expected not to carry over to `pcmlike`, converter offsets to need the zero read, and a temperature change of 10 K a renewal.
- The first plan of E16 used the common spread; the plan was changed to E15.1's rule after these trials, before any of its arrays was simulated.

## Record
- Formal run `20261224_1448` (frozen at commit 42cc0cd), 1962 s in one segment. Outputs in `results/E16/20261224_1448/`, log `logs/E16/E16_20261224_1448.log`. The smoke run of the code and its check passed.
- R0: 5 841 600 window values of `base` equal E15.1's. R2 PASS. R3 (`e16_check.py`): 25 items agree, PASS (three arrays rebuilt under all 25 conditions). R4 PASS.
- Unless noted: `p1_shrunk`, 10^4 t0, window decision with the limits of E15.1.
- **Primary claims** (window rate minus 1 %, Holm over six; none differs from 1 %): `hermes2` -0.24 points (-0.52 to +0.23), `pcmlike` +0.53 (0.00 to +1.45; p 0.054 before, 0.32 after correction), `noise_corr` -0.14 (-0.47 to +0.51), `offset_05_zero` -0.20 (-0.50 to +0.35), `warm_20_renewed` -0.25 (-0.52 to +0.17), `together` +0.28 (-0.09 to +1.03).

| condition | windows of healthy groups reported at t0, 10^2, 10^4 t0 (%) | nine faults detected at a window rate of exactly 1 % | spread in use over the one measured |
|---|---|---|---|
| `base` | 0.80, 0.76, 0.75 | 0.568 | 1.00 |
| `hermes2` | 1.03, 0.95, 0.76 | 0.645 | 1.01 |
| `pcmlike` | 2.18, 2.24, 1.53 | 0.599 | 0.99 |
| `unconverged` | 0.94, 0.70, 0.79 | 0.519 | 0.99 |
| `shared` | 0.86, 1.07, 0.93 | 0.565 | 1.01 |
| `noise_white` | 0.45, 0.45, 0.53 | 0.592 | 1.00 |
| `noise_corr` | 0.89, 0.83, 0.86 | 0.564 | 1.01 |
| `gain`, `compress` | 0.79, 0.74, 0.74; 0.78, 0.78, 0.76 | 0.569, 0.568 | 1.00 |
| `offset_025`, `offset_05`, `offset_1` | 1.06, 1.45, 1.10; 3.04, 3.72, 4.57; 9.15, 13.2, 15.8 | 0.535, 0.381, 0.216 | 1.01, 1.05, 1.14 |
| `offset_05_zero`, `offset_1_zero` | 0.83, 0.82, 0.80; 0.91, 0.92, 0.86 | 0.562, 0.556 | 1.00 |
| `warm_5`, `warm_5_rescaled` | 1.85, 1.10, 1.09; 1.24, 0.86, 0.87 | 0.550, 0.562 | 1.07, 1.02 |
| `warm_10_rescaled`, `warm_20_rescaled` | 2.44, 1.48, 1.08; 9.10, 5.20, 2.91 | 0.539, 0.447 | 1.02, 1.10 |
| `cold_5_rescaled`, `cold_10_rescaled`, `cold_20_rescaled` | 0.89, 1.47, 1.29; 1.62, 2.61, 2.25; 5.27, 7.99, 6.64 | 0.537, 0.503, 0.426 | 1.06, 1.11, 1.27 |
| `warm_20_renewed`, `cold_20_renewed` | 0.63, 0.68, 0.75; 0.73, 0.64, 0.58 | 0.554, 0.535 | 1.01 |
| `together` | 1.10, 1.19, 1.28 | 0.531 | 1.01 |

- What the rule needs from its surroundings: a read of the zero input when the converters' offsets move by half a step or more between renewals, and a renewal after a temperature change of 10 K or more. Errors of gain, compression, unconverged cells, shared deviations and correlated read noise move the window rate by at most 0.2 points at 10^4 t0. On `pcmlike` about twice as many windows are reported as intended up to 10^2 t0; the limits have to be set for the device at hand.
- Learned rows depend more on these conditions than one probe: without a zero read `rows_shrunk` reports 4.5, 21 and 46 % of the windows at offsets of 0.25, 0.5 and 1 step, 2.7 % under `noise_corr` and 10 % at 20 K above. The scale of t0, `none_const`, reports 0.33 % (`unconverged`) to 3.8 % (`cold_20_rescaled`), and 3.7 % even after a renewal at 20 K below.
- The largest block at 10^4 t0 is at 16 % of its windows (`base`), 20 % (`pcmlike`, `together`) and 8 to 9 % after a renewal at the new temperature.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
