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
- Formal run `20261228_2053` (frozen at commit 6f785e3), 1329 s in one segment. Outputs in `results/E18.3/20261228_2053/`, log `logs/E18.3/E18.3_20261228_2053.log`. The smoke run of the code and its check passed. `kinds.csv`, `steps.csv` and `widths.csv` were added after the run (`E18_3_kinds.py`, limits and replicates of the run).
- R2 PASS. R4 PASS. R3 (`e183_check.py`): 252 arrays (every tile on three chips) in one step and in two, with every fault and age, the law of the four residuals, 84 development arrays, and every table with its intervals, PASS.
- **Primary claims** (`law`, 10^4 t0; Holm over the five, p at most): P1 open data line at 1 % of the healthy windows, `either` minus `one` +0.682 (+0.645 to +0.721), p 0.010. P2 `either` minus `first` +0.290 (+0.263 to +0.317), p 0.010. P3 `nine`, `either` minus `one` +0.176 (+0.163 to +0.190), p 0.010. P4 `nine`, `three` minus `either` -0.011 (-0.014 to -0.009), p 0.010: the third residual costs more than it finds. P5 healthy windows with the limits of t0, `either`, minus 1 % -0.24 points (-0.42 to +0.11), p 0.18.

| `law`, 10^4 t0, 1 % of the healthy windows | `one` | `first` | `second` | `either` | `three` |
|---|---|---|---|---|---|
| data line open | 0.022 | 0.414 | 0.627 | 0.704 | 0.674 |
| checksum line open | 0.557 | 0.999 | 1.000 | 1.000 | 1.000 |
| checksum device stuck | 0.764 | 0.673 | 0.789 | 0.921 | 0.915 |
| bit 7 at 0; at 1 | 0.964; 0.952 | 0.945; 0.943 | 0.882; 0.936 | 0.976; 0.981 | 0.974; 0.979 |
| bit 6 at 0; at 1 | 0.605; 0.579 | 0.643; 0.676 | 0.577; 0.667 | 0.714; 0.776 | 0.694; 0.758 |
| bit 5 at 0; at 1 | 0.114; 0.096 | 0.132; 0.131 | 0.256; 0.292 | 0.277; 0.308 | 0.268; 0.298 |
| `nine` | 0.375 | 0.437 | 0.498 | 0.551 | 0.541 |

| healthy windows reported (%), limits `full`; `quarter` | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `one`, `law` | 0.66; 0.17 | 0.61; 0.15 | 0.84; 0.22 | 1.17 (0.90 to 1.68); 0.35 |
| `either`, `law` | 0.57; 0.15 | 0.66; 0.15 | 0.76; 0.22 | 0.97 (0.73 to 1.39); 0.30 |
| `one`, `constant` | 0.64; 0.15 | 0.09; 0.02 | 0.08; 0.01 | 0.15; 0.04 |
| `either`, `constant` | 0.65; 0.16 | 0.12; 0.04 | 0.23; 0.08 | 0.23; 0.07 |

| `either`, `law`, limits `full`; `quarter` | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| data line open | 0.804; 0.638 | 0.760; 0.601 | 0.674; 0.494 | 0.524; 0.342 |
| `nine` | 0.424; 0.350 | 0.499; 0.424 | 0.532; 0.456 | 0.542; 0.464 |

- **An open data line in the transformer is hidden by the signs of the inputs and not by the network.** In one step the missing part of a sum changes its sign and averages out; in two steps it has one sign in each and is found in 0.70 of the windows instead of 0.02. With the age it is found less often (0.85, 0.80, 0.70 and 0.53 at the four ages, at 1 %), although the band becomes narrower: the width of the law falls to 0.69 of that of t0 at 10^4 and 0.64 at 10^6 t0 (`widths.csv`). What the open line no longer carries falls with the drift of its devices as well; how the two compare was not measured.
- **Both steps have to be checked.** The first alone, the case of E18.2, finds 0.41, the second alone 0.63, either 0.70: 0.29 more than the first (P2) and 0.08 more than the second (0.06 to 0.10, `steps.csv`, not a claim of the plan). Which step finds more depends on the matrix:

| data line open, 10^4 t0, 1 % (`kinds.csv`) | `one` | `first` | `second` | `either` |
|---|---|---|---|---|
| `qkv` | 0.02 | 0.69 | 0.62 | 0.77 |
| projections | 0.02 | 0.27 | 0.27 | 0.33 |
| `fc1` | 0.02 | 0.55 | 0.51 | 0.63 |
| `fc2` | 0.04 | 0.07 | 0.92 | 0.90 |

- The lead of the second step is that of `fc2`, behind the GELU, where the first step finds hardly more than one step. Each step alone is worse than one step for some faults (stuck checksum device 0.67 with the first against 0.76, bit 7 at 0 0.88 with the second against 0.96); `either` is at least as good as `one` for all 13 faults at every age.
- **The check has to come before the subtraction.** The difference of the two readings (`difference`) finds the open data line as rarely as one step (0.022) and fewer of the nine faults (0.298 against 0.375).
- With `constant` the two steps help as well, but at equal shares it finds the open line in 0.35 and `nine` in 0.40 of the windows, against 0.70 and 0.55 with `law`.
- **Cost and limits**: two steps are two readings of data and checksum columns per input and two sums per group and window; a design that applies signed inputs in one step would need twice the reads. The range is common to both steps; a range for each was not tried. The limits come from development arrays on other chips, with other tiles of the same matrices (the same tile only for the 12 projections). The accuracy of the network with its products formed in two steps was not measured.
