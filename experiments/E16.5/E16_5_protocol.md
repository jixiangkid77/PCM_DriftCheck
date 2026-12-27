# E16.5 protocol: which departures leave the share of reported healthy windows at 1 %

Plan: `experiments/E16.5/E16_5_config.py`; code: `experiments/E16.5/E16_5_more_arrays.py`; independent check: `experiments/E16.5/independent/e165_check.py`. Tiles, inputs, read states, sites, windows and limits are those of E17, the conditions those of E16.1 and E16.2.

## Why
- E16.1 to E16.3 changed one property of the arrays, converters, temperature or images at a time and kept the limits. They used four chips, 244 arrays, three ages and one pair of limits per stage that leaves 1 % at t0. E17.6 showed that even without a departure these limits leave more than 1 % after some years. This experiment asks which conditions keep 1 % with which pair of limits, at every age and on more than 500 arrays. For other devices it also sets the law and the limits for these devices.

## Definitions
- **Arrays**: the 61 tiles of E17, each on the chips 4 to 12, nine draws of the devices per tile, 549 arrays. E16.1 and E16.2 used the chips 0 to 3; the cap below comes from the chips 16 to 23. The input codes of the chips 4 to 7 are those of E17, of the chips 8 to 12 those of E17.2. Ages 1, 10^2, 10^4 and 10^6 t0, renewal at half the age.
- **Conditions**: the 17 of E16.1, its four changes of the images, and the ten of E16.2 other than `base`, 31 in all, with the seeds of those runs continued to the new chips. Two of them are called `together`; the column `run` tells them apart. `repeat`: chip c sees image number c of the images in use all the time; it runs through the chip once.
- **Widths** over that of t0: `law`, `median`, `measured` as in E17.7, `capped` as in E17.8 (the smaller one of `median` and cap times `law`; one cap per stage for every age, from its `references.csv`). The centre is the scaled probe read of the last renewal. `constant`: width of t0 around zero, a tolerance that is set once. The width of t0 is measured at the renewal of t0, before a change of the temperature.
- **Limits** per stage from the development arrays of E17 at t0: `full`, 0.5 % of their healthy windows above each of the two limits (those of E17), `half`, 0.25 %, `quarter`, 0.125 % above each. For `constant` they come from the statistic around zero.
- **Law and limits of the changed devices** (`full_own`, `half_own`, `quarter_own`), for `hermes2`, `pcmlike` and `together` of E16.1, whose devices are those of `hermes2`: the same development tiles, inputs and read states with the devices of that model (560 arrays per model). The inputs still come from the network on the devices of the limits. Widths with them: `law_own`, the law of that model (256 modelled arrays for the difference between a renewal and the use, seeds `[20261350, 5, tile, model, array]` with model 0 `hermes2`, 1 `pcmlike`), `median` and `constant`.
- **Reported**: a window is reported if one of its two sums, taken with the width in use, is above its limit. `rates.csv`: healthy windows per stage and over the network (tiles alike within a stage, stages by their group checks per image), the lowest and the highest chip, and the largest tile. `arrays.csv`: the 549 arrays counted alike: share without a report, share with more than 1 % of the windows reported, largest share of one array, and the part of all reports that comes from the tenth of the arrays with the most. `detection.csv`: windows with the 13 faults of E15 and the mean over nine of them (`nine`), new after the renewal, tiles weighted by the tiles of their layer; the share of healthy windows differs from setting to setting and stands in `rates.csv`. `limits.csv`: all limits.
- **Kept** (`kept.csv`), per stage and over the network: at an age 1 % is `kept` if the upper end of the interval of the rate is at most 1 %, `exceeded` if the lower end is above 1 %, otherwise `open`. Over every age it is `exceeded` if it is at one of them, `kept` if it is at all of them, otherwise `open`. `largest_rate`, `lo`, `hi`: the largest of the four rates, taken in every replicate; `at_t_rel`: the age of the largest rate of the sample.
- **Intervals**: percentile, 1000 replicates. Development and evaluation tiles are drawn anew within every stage (`SeedSequence([20261350, 11, 0])` and `[20261350, 11, 1]`), the limits set again in each; the three device models share the draws of the development tiles. The cap is fixed. In `detection.csv` the limits are fixed. p values: two-sided from the replicates, at least 0.002.
- The records hold the window sums as 16-bit floats, cut at 6e4. The code path of the matrix library is fixed to the one of the stored input codes.

## Primary claims (largest over the four ages of the share of healthy windows reported over the network, minus 1 %; Holm over the seven)
- Below 1 % with `median` and `quarter`: P1 `hermes2`, P2 `shared`, P3 `cold_20_renewed`, P4 `together` of E16.1. Below 1 % with `law_own` and `quarter_own`: P5 `hermes2`.
- Above 1 %: P6 `cold_20_renewed` with `law` and `quarter`, P7 `cold_20_rescaled` with `median` and `quarter`.

## Checks
- R0: the limits `full` equal those of E17; the development arrays of one tile with the device model of the limits equal E17's; the windows of the first tile of every stage on chip 0 under every condition, computed with this code at the three ages of E16.1 and E16.2, equal their records within the rounding; the input codes of the four changes of the images on chip 0 equal those of E16.1. For `repeat` a few may differ, since the image ran in batches there and a sum at the edge between two codes can fall to the other side, which moves codes of later layers. R2: the first tile computed again, every record equal. R3: the independent check rebuilds two tiles per stage on one chip each under every condition and age, the development arrays of both device models, the input codes of every change of the images on one chip, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E16.3 and E17.7 on the chips 0 to 3 with the limits `full`, 10^4 t0: `base` 1.30 % with the law and 1.17 % with the median, `hermes2` 3.55 and 1.56, `shared` 2.06 and 1.53, `cold_20_renewed` 4.78 and 1.48, `cold_20_rescaled` 12.0 and 11.8. With the limits `half` their records only give bounds, as they hold the larger one of the two sums over its limit: `hermes2` 1.75 to 2.23 with the law and 0.72 to 0.94 with the median, `shared` 0.97 to 1.28 and 0.69 to 0.93, `cold_20_renewed` 2.39 to 3.04 and 0.67 to 0.89, `cold_20_rescaled` 7.7 to 9.0 and 7.5 to 8.7. The directions of P3, P6 and P7 are therefore expected.
- The condition `base` is known on these chips from the records of E17 and E17.2. With the limits `half` it gives 0.59, 0.62, 0.72 and 0.91 % at the four ages with the law, upper ends 1.06 to 1.38 %, so 1 % stays `open`; with `quarter` 0.31, 0.32, 0.39 and 0.53 %, upper ends 0.64 to 0.87 %. This is why `quarter` was added and carries the claims. With `half` at 10^6 t0 the stages give 0.61, 0.85, 1.17 and 1.13 %, and a tenth of the arrays gives half of the reports.
- E17.2 takes 16 modelled arrays for the difference between a renewal and the use. With 256 the rate with the law on the chips 8 to 15, limits `full`, is 1.10, 1.44 and 1.58 % at 10^2, 10^4 and 10^6 t0 in place of 1.17, 1.45 and 1.62 %. The factor of the law itself moves by 1 to 4 % (standard deviation over the tiles) in the first stage and by less than 0.5 % in the last two.
- Smoke runs on two tiles per stage, chips 4 and 8, t0 and 10^4 t0, served to test the code.

## Record
- Formal run `20261227_1700` (frozen at commit 373230b), 4337 s in one segment. Outputs in `results/E16.5/20261227_1700/`, log `logs/E16.5/E16.5_20261227_1700.log`. The smoke run of the code and its check passed.
- R0 PASS (limits and development arrays equal those of E17; none of 208320 windows of four tiles on chip 0 differs from E16.1 and E16.2 beyond the rounding to 16 bits; the input codes of `dim`, `bright` and `noisy` on chip 0 are those of E16.1, for `repeat` 0.1 % of the codes differ, by at most 4 steps). R2 PASS. R4 PASS.
- R3 (`e165_check.py`): PASS after one change. In its first report, `independent_check_first.txt`, one of 25584 shares of a rebuilt tile differed by one window of 80, `together` with `law_own`. The check integrates the law of the other devices itself, and its width was 8e-6 away from the one of the run, within the 1e-4 that it allows there; one window lies between the two. It now takes the recorded width, after comparing it, for the shares, and every item agrees (`independent_check.txt`).
- **Primary claims** (largest of the four rates minus 1 %, points; p after Holm over seven): P1 `hermes2`, `median`, `quarter` -0.41 (-0.58 to -0.02), p 0.060. P2 `shared` -0.41 (-0.57 to -0.07), p 0.042. P3 `cold_20_renewed` -0.40 (-0.57 to -0.04), p 0.060. P4 `together` -0.43 (-0.57 to -0.11), p 0.030. P5 `hermes2`, `law_own`, `quarter_own` -0.45 (-0.63 to -0.12), p 0.032. P6 `cold_20_renewed`, `law`, `quarter` +1.00 (+0.52 to +2.04), p 0.014. P7 `cold_20_rescaled`, `median`, `quarter` +5.58 (+3.74 to +8.13), p 0.014. P2, P4 to P7 are shown at 5 %. P1 and P3 miss it after Holm, though their intervals end below zero.

| limits `quarter`, healthy windows over the network (%) | `median`: t0, 10^2, 10^4, 10^6 t0 | largest | 1 % | `law`: largest | 1 % | `constant`: largest | 1 % | `nine` at 10^4 t0, `median` |
|---|---|---|---|---|---|---|---|---|
| `base` | 0.31, 0.24, 0.33, 0.47 | 0.47 (0.34 to 0.77) | kept | 0.53 (0.35 to 0.87) | kept | 2.87 (1.64 to 5.33) | exceeded | 0.587 |
| `hermes2` | 0.40, 0.36, 0.45, 0.59 | 0.59 (0.42 to 0.98) | kept | 2.11 (1.59 to 3.20) | exceeded | 8.15 (5.68 to 12.28) | exceeded | 0.671 |
| `pcmlike` | 2.55, 2.21, 1.62, 1.07 | 2.55 (1.68 to 3.68) | exceeded | 3.36 (2.35 to 4.72) | exceeded | 0.74 (0.52 to 1.32) | open | 0.712 |
| `unconverged` | 0.45, 0.22, 0.26, 0.40 | 0.45 (0.34 to 0.78) | kept | 0.45 (0.31 to 0.78) | kept | 1.29 (0.57 to 2.90) | open | 0.519 |
| `shared` | 0.41, 0.43, 0.47, 0.59 | 0.59 (0.43 to 0.93) | kept | 0.86 (0.63 to 1.34) | open | 2.47 (1.89 to 3.53) | exceeded | 0.605 |
| `gain` | 0.30, 0.23, 0.32, 0.47 | 0.47 (0.34 to 0.78) | kept | 0.53 (0.36 to 0.87) | kept | 2.83 (1.63 to 5.31) | exceeded | 0.587 |
| `compress` | 0.30, 0.24, 0.32, 0.47 | 0.47 (0.34 to 0.77) | kept | 0.52 (0.35 to 0.85) | kept | 2.86 (1.62 to 5.32) | exceeded | 0.588 |
| `offset_05` | 2.78, 3.95, 4.16, 4.19 | 4.19 (3.00 to 5.58) | exceeded | 4.79 (3.45 to 6.35) | exceeded | 3.98 (2.75 to 6.18) | exceeded | 0.600 |
| `offset_05_zero` | 0.36, 0.28, 0.39, 0.50 | 0.50 (0.35 to 0.81) | kept | 0.56 (0.38 to 0.92) | kept | 2.97 (1.69 to 5.39) | exceeded | 0.587 |
| `warm_5_rescaled` | 0.57, 0.30, 0.31, 0.46 | 0.57 (0.37 to 1.04) | open | 0.57 (0.38 to 1.04) | open | 2.35 (1.30 to 4.57) | exceeded | 0.590 |
| `warm_10_rescaled` | 1.49, 0.63, 0.41, 0.45 | 1.49 (1.00 to 2.28) | exceeded | 1.49 (1.00 to 2.28) | exceeded | 1.72 (0.96 to 3.63) | open | 0.592 |
| `warm_20_rescaled` | 7.77, 4.01, 1.79, 0.99 | 7.77 (5.95 to 10.65) | exceeded | 7.77 (5.95 to 10.65) | exceeded | 5.54 (4.51 to 7.85) | exceeded | 0.606 |
| `cold_10_rescaled` | 0.74, 1.45, 1.50, 1.47 | 1.50 (1.16 to 2.34) | exceeded | 1.72 (1.28 to 2.69) | exceeded | 5.60 (3.75 to 8.95) | exceeded | 0.610 |
| `cold_20_rescaled` | 4.66, 6.58, 5.23, 3.98 | 6.58 (4.74 to 9.13) | exceeded | 7.10 (5.20 to 9.86) | exceeded | 9.00 (6.62 to 13.07) | exceeded | 0.642 |
| `warm_20_renewed` | 0.22, 0.25, 0.28, 0.36 | 0.36 (0.26 to 0.59) | kept | 1.90 (1.43 to 3.00) | exceeded | 5.56 (4.55 to 7.94) | exceeded | 0.571 |
| `cold_20_renewed` | 0.24, 0.38, 0.46, 0.60 | 0.60 (0.43 to 0.96) | kept | 2.00 (1.52 to 3.04) | exceeded | 9.00 (6.60 to 13.02) | exceeded | 0.543 |
| `together` (E16.1) | 0.57, 0.50, 0.49, 0.49 | 0.57 (0.43 to 0.89) | kept | 3.36 (2.68 to 4.70) | exceeded | 7.11 (6.15 to 9.03) | exceeded | 0.573 |
| `dim` | 0.22, 0.14, 0.23, 0.27 | 0.27 (0.19 to 0.53) | kept | 0.30 (0.20 to 0.56) | kept | 1.75 (0.96 to 3.58) | open | 0.581 |
| `bright` | 0.48, 0.36, 0.52, 0.72 | 0.72 (0.53 to 1.09) | open | 0.80 (0.55 to 1.27) | open | 3.72 (2.11 to 6.65) | exceeded | 0.587 |
| `noisy` | 1.24, 1.34, 1.79, 2.17 | 2.17 (1.24 to 3.27) | exceeded | 2.26 (1.30 to 3.42) | exceeded | 5.20 (3.13 to 8.97) | exceeded | 0.580 |
| `repeat` | 1.25, 1.18, 1.39, 1.73 | 1.73 (1.09 to 2.42) | exceeded | 1.78 (1.19 to 2.53) | exceeded | 3.61 (2.21 to 6.20) | exceeded | 0.586 |
| `noise_05` | 0.15, 0.13, 0.14, 0.22 | 0.22 (0.14 to 0.39) | kept | 0.37 (0.23 to 0.63) | kept | 1.70 (0.95 to 3.62) | open | 0.545 |
| `noise_1` | 0.05, 0.05, 0.05, 0.09 | 0.09 (0.04 to 0.16) | kept | 0.24 (0.14 to 0.47) | kept | 0.47 (0.25 to 1.29) | open | 0.461 |
| `noise_white` | 0.09, 0.12, 0.22, 0.34 | 0.34 (0.23 to 0.59) | kept | 0.37 (0.24 to 0.61) | kept | 2.59 (1.48 to 4.96) | exceeded | 0.584 |
| `line_5` | 0.28, 0.23, 0.32, 0.48 | 0.48 (0.34 to 0.78) | kept | 0.50 (0.33 to 0.82) | kept | 2.20 (1.23 to 4.31) | exceeded | 0.596 |
| `line_10` | 0.26, 0.21, 0.32, 0.49 | 0.49 (0.34 to 0.78) | kept | 0.44 (0.29 to 0.72) | kept | 1.22 (0.70 to 2.65) | open | 0.606 |
| `ck_8` | 0.24, 0.19, 0.25, 0.37 | 0.37 (0.26 to 0.61) | kept | 0.45 (0.30 to 0.75) | kept | 2.50 (1.40 to 4.79) | exceeded | 0.572 |
| `ck_8_noise_05` | 0.12, 0.09, 0.14, 0.16 | 0.16 (0.10 to 0.30) | kept | 0.32 (0.21 to 0.56) | kept | 1.48 (0.82 to 3.22) | open | 0.532 |
| `offset_noise` | 1.60, 2.40, 2.88, 3.02 | 3.02 (1.93 to 4.07) | exceeded | 3.95 (2.65 to 5.25) | exceeded | 2.87 (1.94 to 4.82) | exceeded | 0.558 |
| `offset_noise_16` | 0.18, 0.19, 0.19, 0.27 | 0.27 (0.17 to 0.45) | kept | 0.42 (0.28 to 0.71) | kept | 1.84 (1.05 to 3.72) | exceeded | 0.546 |
| `together` (E16.2) | 0.08, 0.09, 0.11, 0.18 | 0.18 (0.10 to 0.33) | kept | 0.29 (0.16 to 0.53) | kept | 1.17 (0.66 to 2.75) | open | 0.545 |

| conditions of 31 in which 1 % is kept, open, exceeded | `full` | `half` | `quarter` |
|---|---|---|---|
| `law` | 0, 7, 24 | 5, 12, 14 | 15, 3, 13 |
| `median` | 3, 6, 22 | 9, 13, 9 | 20, 2, 9 |
| `capped` | 3, 5, 23 | 8, 13, 10 | 17, 5, 9 |
| `measured` | 5, 13, 13 | 11, 11, 9 | 21, 4, 6 |
| `constant` | 0, 1, 30 | 0, 3, 28 | 0, 9, 22 |

| law and limits of the changed devices, largest rate (%) | `half_own` | `quarter_own` | 1 % | `nine` at 10^4 t0, `quarter_own` |
|---|---|---|---|---|
| `hermes2`, `law_own` | 0.89 (0.65 to 1.36) | 0.55 (0.37 to 0.88) | kept | 0.655 |
| `hermes2`, `median` | 0.83 (0.61 to 1.25) | 0.52 (0.35 to 0.82) | kept | 0.655 |
| `hermes2`, `constant` | 10.29 (7.21 to 14.55) | 7.66 (5.29 to 11.74) | exceeded | 0.551 |
| `pcmlike`, `law_own` | 0.70 (0.45 to 1.36) | 0.39 (0.24 to 0.85) | kept | 0.589 |
| `pcmlike`, `median` | 0.70 (0.41 to 1.30) | 0.39 (0.21 to 0.83) | kept | 0.580 |
| `pcmlike`, `constant` | 0.49 (0.30 to 0.90) | 0.20 (0.13 to 0.52) | kept | 0.532 |
| `together`, `law_own` | 4.59 (3.83 to 6.00) | 3.15 (2.48 to 4.24) | exceeded | 0.502 |
| `together`, `median` | 0.82 (0.64 to 1.17) | 0.52 (0.38 to 0.78) | kept | 0.555 |
| `together`, `constant` | 9.17 (7.97 to 11.55) | 6.49 (5.63 to 8.54) | exceeded | 0.316 |

| `base` | `law`: `full`, `half`, `quarter` | `median` |
|---|---|---|
| healthy windows (%), t0 | 1.12, 0.59, 0.31 | 1.12, 0.59, 0.31 |
| healthy windows (%), 10^2 t0 | 1.16, 0.62, 0.32 | 0.89, 0.45, 0.24 |
| healthy windows (%), 10^4 t0 | 1.37, 0.72, 0.39 | 1.21, 0.63, 0.33 |
| healthy windows (%), 10^6 t0 | 1.58, 0.91, 0.53 | 1.42, 0.83, 0.47 |
| largest of the four | 1.58 (1.17 to 2.21); 0.91 (0.67 to 1.38); 0.53 (0.35 to 0.87) | 1.42 (1.10 to 1.97); 0.83 (0.63 to 1.21); 0.47 (0.34 to 0.77) |
| `nine`, 10^4 t0 | 0.665, 0.627, 0.590 | 0.661, 0.623, 0.587 |

- **With the width by the median and limits at a quarter of the share 1 % is kept at every age under 20 of the 31 conditions, each taken by itself.** Among them are no departure, the devices `hermes2`, a shared fifth of the variance, devices that did not converge, a renewal at 20 K above or below, gain errors, line resistance, noise of the conversions and an 8-bit checksum converter. It is open for `warm_5_rescaled` and `bright`. Taken together, 15 of the 20 remain after Holm over the 31 conditions (one-sided 2.5 %, 5000 replicates); `hermes2`, `shared`, `unconverged`, `cold_20_renewed` and `together` of E16.1 do not. With the limits `half` it is 9 conditions, with `full` 3.
- **The quarter was chosen after the rates of `base` on these chips were known.** On the chips 16 to 23 of E17.6, which had no part in that choice, `base` with `quarter` gives 0.27, 0.35, 0.41 and 0.52 % with the law, largest 0.52 (0.35 to 0.86) %, and 0.27, 0.30, 0.39 and 0.53 % with the median, largest 0.53 (0.36 to 0.88) %. The quarter is enough; that it is needed is not shown, since `half` stays open (0.83 (0.63 to 1.21) %).
- **It is exceeded under nine conditions of three kinds.** (1) The array changes after the renewal: a temperature change of 10 or 20 K without a new renewal, or converter offsets that move and are not read with a zero input (`offset_05`) or read only once under noise (`offset_noise`). (2) Images unlike the stored ones: `noisy` and `repeat`. (3) Devices with a larger spread at t0 (`pcmlike`). With limits from its own devices `pcmlike` keeps 1 %: 0.39 (0.21 to 0.83) with the median, 0.39 (0.24 to 0.85) with its law. After Holm over conditions and ages the excess remains for `pcmlike`, `offset_05`, `warm_20_rescaled`, `cold_20_rescaled` and `offset_noise`.
- **With the law of the devices of the limits 1 % is also exceeded with other devices and after a renewal at another temperature**: `hermes2` 2.11 %, 20 K above 1.90 %, 20 K below 2.00 %, `together` of E16.1 3.36 %. With the law and the limits of the devices `hermes2` it is 0.55 (0.37 to 0.88) %, as without a departure. For `together` they are not enough (3.15 %), probably because the temperature is not in the law; the median gives 0.52 (0.38 to 0.78) %.
- **A constant tolerance keeps 1 % at every age under none of the 31 conditions**, with limits at a quarter 22 exceeded and 9 open. It fails with the age: the conditions that it keeps are 19, 21, 6, 1 at the four ages, those of the median 21, 22, 23, 22. At t0 and 10^2 t0 it reports less than the band under 24 and 23 conditions. Its largest rate is below that of the band with the median for `pcmlike` (0.74 against 2.55 %), `warm_20_rescaled` (5.54, 7.77 %), `offset_05` (3.98, 4.19 %) and `offset_noise` (2.87, 3.02 %), and with limits from the changed devices for `pcmlike`.
- **The price** of the quarter without a departure is a mean detection of the nine faults of 0.587 in place of 0.661 with the median and 0.590 in place of 0.665 with the law at 10^4 t0. It falls on the small faults: with the median bit 7 at 0 stays at 0.99, bit 6 at 1 goes from 0.92 to 0.87, bit 5 at 1 from 0.56 to 0.41, bit 4 at 0 from 0.22 to 0.12, an open data line from 0.41 to 0.29.
- **The rate is a mean over the network and is not even.** Without a departure no stage is above 1 % in the sample (0.26, 0.41, 0.74, 0.65 % at most in the four stages with the median and `quarter`), but the intervals of a stage reach over 1 % at 4 of the 16 pairs of stage and age. Four of the 20 conditions are kept in every stage. At 10^6 t0 53 % of the 549 arrays report nothing, 16 % report more than 1 % of their windows, and a tenth of the arrays gives 61 % of the reports.
- `repeat` depends on the image: the nine chips, each with another image, give 0.69 to 2.53 % at 10^4 t0 with the median and `quarter`.
- `measured` keeps 1 % under 21 conditions with `quarter` and finds new faults as well as the median, but a fault that is there at the renewal widens it (E17.3, E17.7). `capped` keeps 1 % under 17, since it follows the law where the devices depart from it.
- `records/*.npz` are not in the history; they are attached to the releases of this repository. The input codes of the changed images (`partial/`, 2.4 GB) are made again by the script.
