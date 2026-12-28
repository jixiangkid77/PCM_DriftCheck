# E18.3 protocol: inputs with both signs applied in two steps, and a check of either step

Plan: `experiments/E18.3/E18_3_config.py`; code: `experiments/E18.3/E18_3_two_steps.py`; independent check: `experiments/E18.3/independent/e183_check.py`. Stored values and input codes are those of the transformer in E18 (84 tiles, chips 0 to 7, 672 arrays). The arrays are simulated anew.

## Why
- In the transformer the band finds an open data line in few of the windows (E18), because the inputs have both signs and the missing part of the sum changes its sign from inference to inference. E18.2 applied only the positive inputs, as a design does in the first of two steps, and the line was found far more often. It left open what a design gets that applies both parts, one after the other, and checks both: the two readings share the devices, the read state and the false alarms.

## Definitions
- **Inputs**: `one` step, the inputs with their signs. `two` steps, first the positive parts with zero for the others, then the magnitudes of the negative parts. Both steps meet the same devices, the same read state and the same converters. The digital difference of the two readings is the product.
- **Residuals** of a group, each from the codes of its converters: `signed` (one step), `positive`, `negative`, and `difference`, the first minus the second after the conversion.
- **Converter step and probe**: from the first 512 stored inputs of the first chip at t0, as in E18.2. The step is 1.1 times the largest sum over 128; both steps of `two` have one range, the larger one of the two. Every step has a probe of its own, the mean input of that step scaled as in E18, and the factor of the probe per inference of E18.
- **Renewal** at half the age, correlation 0.65 between the probe and the 256 test inferences. The test inferences are applied as in use, in one step or in two. The residual of the probe read of a step is the centre of its band. The centre of `difference` is the difference of the two centres, each with its factor.
- **Rules**: `one` (`signed`), `first` (`positive`), `second` (`negative`), `difference`, `either` (main; `positive` or `negative` beyond its limits), `three` (one of the three of two steps). **Width**: `law`, centre at the probe and the width measured at t0 times the root of the growth of the variance law; `constant`, centre at zero and the width of t0. The width of t0 is that of E17.2, root of the mean of the mean squares of the group and of the array.
- **Variance law of the difference**: a device defect acts on the input with its sign, so the variance law takes the signed input less the parts along the two probes. The change of the probe residuals since the renewal comes from the same devices for both probes. With a and b the factors of the two probes, and d1, d2, d12 the mean squares of the change of their residuals and of the change of the difference, it adds E[a^2] d1 + E[b^2] d2 - E[ab] (d1 + d2 - d12). The rounding of both steps counts.
- **Limits**: running sum and sum of squares of windows of 100 inferences, per kind of matrix, from development arrays at t0: the 84 development tiles of E18 on its eight development chips, 40 windows of 100 inferences per array, with step, probes, renewal and both steps formed as for the evaluated arrays (the first 512 stored inputs of the first development chip). Share above each limit `full` 0.5 % and `quarter` 0.125 %, divided by the number of residuals that the rule judges. `matched`: one factor per kind on the width, so that the rule with its limits `full` reports 1 % of the healthy windows at that age. The limits of the running sums take the factor, those of the sums of squares its square. An inference counts once, also where it takes two steps.
- **Faults**: the 13 of E17.2, new after the renewal, in both steps. A stuck bit acts on both readings, an open line takes away its part of either.
- **Averages**: every tile counts once. **Intervals**: percentile, 1000 replicates, tiles drawn anew within every kind with the limits `full` and `quarter` set again on development tiles drawn the same way (`SeedSequence([20261395, 11, 0])` for the development tiles, `[20261395, 11, 1]`). For `matched` the factor is set again in every replicate, on the limits of the sample.

## Draws
- `SeedSequence([20261395, 1, tile, chip])` devices, development arrays `[.., 11, tile, chip]`. `[.., 3, tile, chip, age]`, development arrays `[.., 13, tile, chip, 0]`, read noise at the renewal, own part of the test inferences and read noise in use, the same for one step and for each of the two. `[.., 5, step, tile]` the 16 modelled arrays of the law, step 0 for one step, 1 for the two steps and their difference. Sites: `sites` of E14.2 with this seed.

## Primary claims (`law`, 10^4 t0; Holm over the five)
- `matched`: P1 open data line, `either` minus `one`. P2 the same, `either` minus `first`. P3 `nine`, `either` minus `one`. P4 `nine`, `three` minus `either`.
- P5: healthy windows reported with the limits `full` of t0, `either`, minus 1 %.

## Checks
- R2: one tile computed again, every record equal. R3: the independent check rebuilds arrays in one step and in two, the law of every residual and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E18.2: open data line, `law`, 10^4 t0, limits of t0, 0.017 with the signed inputs in one step and 0.363 with the positive ones alone.
- Smoke run (10 tiles, two chips), before and after the variance law of the difference was corrected for the common devices of the two probes, with the limits set on the evaluated arrays. The last of these, 10^4 t0, `matched`: open data line 0.04 with `one`, 0.47 with `first`, 0.57 with `second`, 0.62 with `either`; `nine` 0.37, 0.46, 0.49 and 0.53; `three` adds nothing (0.53). Healthy windows with the limits `full` 1.1 % with `one` and 1.6 % (0.8 to 3.4) with `either`. With the limits from development arrays the open data line is found in 0.04, 0.46, 0.57 and 0.64, `nine` in 0.38, 0.46, 0.50 and 0.54, and 1.4 % (0.6 to 3.7) of the healthy windows are reported with `either`.

## Record
