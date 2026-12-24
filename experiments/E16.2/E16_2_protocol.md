# E16.2 protocol: noise of the conversions, line resistance and an 8-bit checksum converter

Plan: `experiments/E16.2/E16_2_config.py`; code: `experiments/E16.2/E16_2_conversion.py`; independent check: `experiments/E16.2/independent/e162_check.py`. Tiles, the first 4 chips, arrays, read states, inputs and limits per stage are those of E17 (arm `timed`), array and departures otherwise those of E16.

## Why
- In E17 the converters round but add no noise, and the read state is constant within the inferences of use. The spread of the statistic is a few tenths of a data step to two steps, so a noise of a fraction of a step per conversion could matter.
- The checksum relation needs the same row voltages in every column. A resistance of the column lines breaks this by an amount that depends on the stored weights.
- E6.4 asked for 10 bits in the checksum converter on arrays with a much smaller residual (E3's device parameters). With devices fitted to measurements the residual is larger.

## Definitions
- **Conditions**: `base`; `noise_05` and `noise_1`, Gaussian noise of 0.5 and 1 data step rms on every conversion of data and checksum columns, new in each inference, at the renewal (one read of the probe) as in use; `noise_white`, half of the variance of the read noise new in each inference; `line_5` and `line_10`, a line resistance per column and polarity in first order: the output of row k is reduced by the share r sum_i min(i, k) G_i, rows counted from the converter, with r such that the share is 5 and 10 % at the far row when every device has the mean conductance; `ck_8`, a checksum converter of 8 bits at the same full scale; `ck_8_noise_05`; `offset_noise`, offsets of half a step that have moved since the renewal, noise of 0.5 step and one read of the zero input; `offset_noise_16`, the same with 16 reads averaged; `together`, noise of 0.5 step, half of the read noise new, 5 % line loss, 1 % gain error, 2 % compression, moved offsets of half a step with 16 reads of the zero input.
- **Reported** as in E16.1: healthy windows per stage and over the network with E17's limits, the largest tile, detection of E15's 13 faults and the mean over nine with the tiles weighted by the tiles of their layer; `none_const`, `p1_shrunk`, `dig_p1_shrunk`; ages 1, 10^2, 10^4 t0.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (`p1_shrunk`, 10^4 t0; Holm over the six)
- Healthy windows reported over the network, minus `base`: P1 `noise_05`, P2 `line_5`, P3 `ck_8`, P4 `together`. Nine faults, minus `base`: P5 `noise_1`, P6 `ck_8`.

## Checks
- R0: the window values under `base` equal E16.1's. R2: tile 0 computed again, every record equal. R3: the independent check rebuilds two arrays under every condition, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- E16.1's tables for `base`. A smoke run on the 18 tiles of E17's smoke run (2 chips, 1 and 10^4 t0): at 10^4 t0 1.7 % of the healthy windows under `base`, 1.0 % and 0.4 % under `noise_05` and `noise_1`, 1.7 % under `line_5`, 5.6 % and 1.0 % under `offset_noise` and `offset_noise_16`; nine faults 0.70 under `base` and 0.53 under `noise_1`. The 16 reads of the zero input were added after the first smoke run, in which `together` with one read gave 5.8 %.

## Record
