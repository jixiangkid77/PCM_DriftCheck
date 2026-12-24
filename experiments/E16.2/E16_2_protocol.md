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
- Formal run `20261225_0711` (frozen at commit 09971f9), 842 s in one segment. Outputs in `results/E16.2/20261225_0711/`, log `logs/E16.2/E16.2_20261225_0711.log`. The smoke run of the code and its check passed.
- R0 PASS (3 504 960 window values, 0 differ). R2 PASS. R3 (`e162_check.py`): every item agrees, PASS. R4 PASS.
- **Primary claims** (`p1_shrunk`, 10^4 t0, percentage points of the healthy windows for P1 to P4, Holm over six): P1 `noise_05` -0.39 (-0.58 to -0.23), p 0.012. P2 `line_5` -0.02 (-0.06 to +0.01), p 0.21. P3 `ck_8` -0.16 (-0.23 to -0.10), p 0.012. P4 `together` -0.34 (-0.54 to -0.15), p 0.012. Nine faults: P5 `noise_1` -0.129 (-0.142 to -0.118), p 0.012. P6 `ck_8` -0.016 (-0.019 to -0.014), p 0.012.

| `p1_shrunk` | healthy windows at t0 / 10^2 / 10^4 t0, % | nine faults, 10^4 t0 | data line open | bit 6 at 1 | bit 5 at 1 |
|---|---|---|---|---|---|
| `base` | 0.91 / 0.85 / 0.77 | 0.65 | 0.38 | 0.92 | 0.47 |
| `noise_05` | 0.42 / 0.43 / 0.38 | 0.61 | 0.31 | 0.88 | 0.37 |
| `noise_1` | 0.18 / 0.19 / 0.17 | 0.52 | 0.17 | 0.76 | 0.21 |
| `noise_white` | 0.39 / 0.39 / 0.47 | 0.65 | 0.39 | 0.91 | 0.46 |
| `line_5` | 0.87 / 0.81 / 0.74 | 0.66 | 0.38 | 0.93 | 0.49 |
| `line_10` | 0.81 / 0.83 / 0.78 | 0.67 | 0.39 | 0.94 | 0.51 |
| `ck_8` | 0.67 / 0.63 / 0.61 | 0.64 | 0.34 | 0.90 | 0.44 |
| `ck_8_noise_05` | 0.37 / 0.40 / 0.35 | 0.60 | 0.28 | 0.87 | 0.35 |
| `offset_noise` | 4.05 / 4.56 / 4.97 | 0.63 | 0.41 | 0.85 | 0.37 |
| `offset_noise_16` | 0.62 / 0.55 / 0.63 | 0.62 | 0.35 | 0.88 | 0.39 |
| `together` | 0.30 / 0.26 / 0.42 | 0.62 | 0.32 | 0.89 | 0.38 |

- **Reading**. Noise that is new in every inference enters the spread measured at the renewal, so it does not raise the false reports: with the limits unchanged fewer healthy windows are reported, and the detection falls, by 0.13 of the nine faults at a noise of one step per conversion and by 0.04 at half a step. A line resistance changes neither with the probe's correction; without it (`none_const`) the healthy windows fall from 1.39 to 0.45 % at 10^4 t0 under `line_10`.
- **Offsets with noise**. A single read of the zero input removes an offset but adds its own noise to every inference until the next renewal, and 5 % of the healthy windows are reported. The mean of 16 reads brings them back to 0.6 %.
- **Width of the checksum converter**. With 8 bits instead of 10 at the same full scale the nine faults lose 0.016 and the false reports fall. E6.4 needed 10 bits on the arrays of E3, where the rounding variance of 8-bit converters is 2.2 times the variance of the residual (E6.2). With devices fitted to measurements the spread of a group is 0.4 to 2.4 data steps (`codes.csv` of E6.7, in sixteenths of a step), and it is measured with the rounding in it.
- Not covered: noise with a correlation between columns, a resistance of the rows, changes of the gain within a window.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
