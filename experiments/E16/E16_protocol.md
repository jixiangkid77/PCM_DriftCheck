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

## Results
(after the run)
