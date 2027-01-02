# E17.20 protocol: which fault classes the reads of a renewal find, with ideal and with noisy converters

Plan: `experiments/E17.20/E17_20_config.py`; code: `experiments/E17.20/E17_20_renewal_reads.py`; independent check: `experiments/E17.20/independent/e1720_check.py`. Networks, chips, devices, draws, sites, inputs and development arrays are those of E17.15 and E17.18: ResNet-18, 61 tiles on the chips 8 to 23 (976 arrays), and transformer, 84 tiles on the chips 0 to 7 (672 arrays).

## Why
- The band does not see a single stuck device, a fault of a row or an offset that its centre has taken up. These are left to the renewal, which reads every row alone and compares the outputs of 32 test inferences with their products.
- The row reads were measured for the 34 fault classes in the ResNet-18 only (E14.6, E17.9), together with 256 test inferences relative to the renewal of t0, and in the transformer only for faults of a row (E18.5). The 32 test inferences over the size by the variance law (E17.18) were measured for 13 classes. The two together, as they are recommended, have not been measured, and the transformer has no value for a single stuck device.
- With noise of one step in every conversion the row reads of E17.9 found a single stuck device in 0.25 of the arrays instead of 0.73, with limits set for ideal converters. This experiment sets the limits for the converters in use and reads every row several times.
- In the transformer the band was tested on 13 fault classes and five faults of a row. Here it gets all 34 classes.

## Definitions
- **Faults**: the 34 classes of E14.2 with its sites (group g, row i1, columns j1 and j2, neighbour `near`, eight devices i8, j8, polarity), and bit 6 of the input register of the row at 0 and 1 (`dac_6_0`, `dac_6_1`). A faulty input register acts on every input, also on the probe, the zero input and the reads of other rows. In the transformer the code of an input is a whole number from -127 to 127 in two's complement with 8 bits, and a code of -128 counts as -127 (E18.5). `nine`: mean over `data_line_open` and bits 7 to 4 of the converter stuck at 0 and 1.
- **Renewal** at the age t' = max(t/2, t0) for the ages in use t = 1, 10^2, 10^4, 10^6 t0, with the probe read and the test inferences of E17.15 in their two read states; the first 32 of the 256 test inferences.
- **Row reads**: a read state of their own at t', read noise drawn from `SeedSequence([20261520, 1, n, b, d, i])` (network n, 0 the ResNet-18, 1 the transformer; tile b, chip number d of the evaluation from 0, age number i; for the development arrays below d is the number of the new array or, in stream 5, of the development chip): `standard_normal((2, R, C))` for the data devices first, which the transformer uses, then `standard_normal((2, R, C + K))` for all devices, of which the ResNet-18 uses all and the transformer those of the checksum columns. Every row is read alone at the input 1, in the transformer also at -1, and the zero input is read 16 times.
- **Converters** (`ARMS`): ideal; noise of one step q of the data converters rms on every conversion, checksum converters included, with 1, 4 or 16 reads of every row, whose codes are averaged. Noise from `SeedSequence([20261520, 2, n, b, d, i])`, in the order probe (1 x columns), test inferences (32 x columns), zero input (16 x columns), rows (signs x 16 x R x columns, 32-bit), the first reads for the smaller numbers, the same noise for every fault. The probe and the test inferences are read once. The noise is added to the output after an offset, a gain error or a short and before the rounding; stuck bits and a dead column act on the code.
- **Values** of the row reads, one per array. T: stored weights of the columns times 0.95, for a checksum column the mean of its 16 columns. h = sum_j |p T_j| / sum_j |y_j(p)| over the data columns, from the codes of the probe with the fault and the noise (1 if all are 0). D = h y - T for the input 1 and -h y - T for -1, y the mean code times its step.
  - `row`: E14.6's deviation of the gain of a row, `gains(D, T)` over the data columns, the largest over the rows and the signs, with the median row of each sign.
  - `cell`: largest |D|, `column`: largest root mean square of D in a column, checksum columns included, both with the mean of D over the signs, divided by the root mean square of this mean in the data columns.
  - `zero`: mean code of the data columns in the 16 reads of the zero input, projected on every row of T scaled to length 1, the largest magnitude.
- **Level** of a group in the 32 test inferences: E17.18's form `law` for n = 32. With noise the squares of both sizes get (k_L s)^2 more, with s = q the rms noise.
- **Limits**: `row`, `cell` and `column`: 1 - 0.01/3 quantile (smallest value at which the weight reaches the share) over new arrays on the development tiles of the stage (ResNet-18) or kind of matrix (transformer), 64 per tile, for every age and converter model; `zero` 2.5 steps. New arrays: devices `SeedSequence([20261520, 3, n, b, d])` (its first child, as in E15), one generator `[20261520, 4, n, b, d, i]` per age for the noise of the probe state, of the state of the row reads and then of the conversions (order as above without test inferences), step and probe of the tile. **Tolerance** of the level: 99.9 % quantile of the healthy groups of the development arrays of E17.15 at t0 on their eight chips, noise `[20261520, 5, n, b, d]` for the probe and then the test inferences.
- **Found**: `rows`, one of the four values is above its limit; `inferences`, the level of the group of the site is above the tolerance; `both`, one of the two. Without a fault `inferences` takes any group of the array. The single values are given too.
- **Band in the transformer**: windows of 100 inferences in use that the group of the site reports, width by the variance law, limits `quarter`, as in E17.15, the fault `after` the last renewal or `before` it (there when the probe was read; the width of t0 is always measured without it, also for the age t0). The width uses all 256 test inferences. With an open word line the factor of the probe takes the true inputs, with a faulty input register the wrong code (E18.5).
- **Averages**: tiles weighted by the full tiles of their layer or matrix, chips alike. **Intervals**: percentile, 1000 replicates of the tiles within every stage or kind, limits and tolerances set again (`SeedSequence([20261520, 11, n, 0])` for the development tiles, `[20261520, 11, n, 1]`); limits of the band fixed.
- **Records** per tile: `values` (ages x chips x cases x converters x values), `level` (group of the site) and `level_any` (largest group), `windows` (transformer: number of reported windows, ages x chips x cases x after/before), `n_windows` (windows per group), `away` (transformer: largest difference from the windows of E18), `group`; development tiles: `level` (chips x groups x converters), `values` (arrays x ages x converters x values). Case 0 has no fault.

## Primary claims (10^4 t0; Holm over the six)
- P1 (ResNet-18), P2 (transformer): arrays with `data_device_stuck` found by `rows`, noise of one step, 16 reads minus one read.
- P3, P4: `nine` found by `both`, noise of one step, one read, minus 0.9.
- P5, P6: `data_device_stuck` found by `rows`, ideal converters, minus 0.5.

## Checks
- R0: levels with ideal converters against E17.18, without a fault and with its 13 faults; windows in use with the 13 faults against E18. R2: one tile of the transformer computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.9 (ResNet-18, 10^4 t0, ideal converters, rows and 256 test inferences): one stuck device 0.73, an open word line 1.00, an open data line 0.98, a checksum line 0.82, one stuck checksum device 0.97.
- Smoke run (every tenth tile, two chips, four arrays per development tile): R0 and R2 pass. At 10^4 t0 with ideal converters a stuck device is found in 1.00 (7 tiles) and 0.55 (9 tiles) of the arrays, the nine faults in 1.00 by both. P3 and P4 are expected to hold.

## Record
- Formal run `20270102_1728` (frozen at commit 15191b2), one segment, 1457 s. Outputs in `results/E17.20/20270102_1728/`, log `logs/E17.20/E17.20_20270102_1728.log`. The smoke run of the code and its check passed.
- R0: levels equal E17.18 to 5.9e-8, windows equal E18 to 7.2e-6. R2 PASS. R4 PASS.
- R3 (`e1720_check.py`): PASS.

| P (10^4 t0; Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, `data_device_stuck`, `rows`, noise of one step, 16 reads minus 1 | +0.150 | 0.031 to 0.244 | 0.016 |
| P2 transformer, the same | +0.041 | -0.003 to 0.112 | 0.060 |
| P3 ResNet-18, `nine`, `both`, noise of one step, one read, minus 0.9 | +0.099 | 0.098 to 0.100 | 0.012 |
| P4 transformer, the same | +0.100 | 0.099 to 0.100 | 0.012 |
| P5 ResNet-18, `data_device_stuck`, `rows`, ideal converters, minus 0.5 | +0.223 | 0.085 to 0.278 | 0.016 |
| P6 transformer, the same | +0.139 | 0.097 to 0.206 | 0.032 |

| found at a renewal, 10^4 t0: ResNet-18; transformer | rows | inferences | both | both, noise, 1 read | both, noise, 16 reads | band, new fault, transformer |
|---|---|---|---|---|---|---|
| data line open | 0.87; 0.96 | 0.99; 0.84 | 1.00; 0.99 | 0.99; 1.00 | 0.99; 0.99 | 0.003 |
| half of a data line open | 0.57; 0.53 | 0.85; 0.41 | 0.87; 0.74 | 0.87; 0.84 | 0.87; 0.78 | 0.002 |
| both lines of a pair open | 0.98; 1.00 | 0.97; 0.97 | 0.99; 1.00 | 0.99; 1.00 | 0.99; 1.00 | 0.004 |
| output dead | 0.98; 1.00 | 0.97; 0.97 | 0.99; 1.00 | 0.97; 1.00 | 0.99; 1.00 | 0.004 |
| two columns shorted | 0.92; 0.96 | 0.91; 0.85 | 0.97; 0.98 | 0.98; 1.00 | 0.97; 0.98 | 0.002 |
| one data device stuck | 0.72; 0.64 | 0.07; 0.02 | 0.73; 0.64 | 0.58; 0.61 | 0.72; 0.65 | 0.002 |
| eight devices of a group stuck | 1.00; 1.00 | 0.39; 0.28 | 1.00; 1.00 | 0.97; 0.99 | 1.00; 1.00 | 0.004 |
| converter bit 7 at 1 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.963 |
| bit 6 at 1 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.506 |
| bit 5 at 1 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.061 |
| bit 4 at 1 | 1.00; 1.00 | 0.99; 0.99 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.008 |
| offset of 2 steps | 0.15; 0.01 | 0.02; 0.01 | 0.17; 0.01 | 0.15; 0.01 | 0.17; 0.01 | 0.002 |
| offset of 4 steps | 0.95; 0.00 | 0.40; 0.05 | 0.95; 0.05 | 0.98; 0.06 | 0.95; 0.06 | 0.002 |
| offset of 8 steps | 1.00; 0.01 | 0.98; 0.79 | 1.00; 0.79 | 1.00; 0.83 | 1.00; 0.83 | 0.005 |
| gain error 20 % | 0.01; 0.01 | 0.01; 0.01 | 0.03; 0.01 | 0.03; 0.01 | 0.03; 0.01 | 0.002 |
| checksum line open | 0.01; 0.00 | 0.94; 0.37 | 0.94; 0.37 | 0.90; 0.29 | 0.90; 0.29 | 0.443 |
| both lines of a checksum pair open | 0.01; 0.00 | 0.90; 0.32 | 0.91; 0.33 | 0.79; 0.24 | 0.79; 0.24 | 0.422 |
| checksum device stuck | 0.97; 0.91 | 0.38; 0.44 | 0.97; 0.94 | 0.84; 0.88 | 0.96; 0.93 | 0.564 |
| checksum converter, bit 9 at 1 | 1.00; 1.00 | 0.94; 0.99 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.990 |
| bit 6 at 1 | 1.00; 1.00 | 0.90; 0.97 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.973 |
| word line open | 1.00; 1.00 | 0.02; 0.01 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.002 |
| word line broken before the checksum columns | 0.01; 0.00 | 0.01; 0.01 | 0.02; 0.01 | 0.02; 0.01 | 0.03; 0.01 | 0.002 |
| input bit 7 at 1 | 1.00; 1.00 | 0.80; 0.71 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.006 |
| input bit 6 at 0 | 0.74; 1.00 | 0.01; 0.34 | 0.74; 1.00 | 0.67; 1.00 | 0.76; 1.00 | 0.004 |
| input bit 6 at 1 | 1.00; 1.00 | 0.30; 0.17 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.003 |
| two data lines open | 0.97; 1.00 | 1.00; 0.95 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.015 |
| line open and bit 5 at 1 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.077 |
| `nine` | 0.99; 1.00 | 1.00; 0.98 | 1.00; 1.00 | 1.00; 1.00 | 1.00; 1.00 | 0.342 |
| no fault (%) | 1.0; 0.4 | 10.8; 5.2 | 11.8; 5.6 | 13.6; 5.8 | 13.7; 5.8 | 0.2 |

| one data device stuck, `both`: ResNet-18; transformer | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| ideal converters | 0.82; 0.76 | 0.76; 0.70 | 0.73; 0.64 | 0.57; 0.51 |
| noise of one step, 1 read | 0.77; 0.74 | 0.70; 0.69 | 0.58; 0.61 | 0.50; 0.47 |
| 4 reads | 0.80; 0.75 | 0.75; 0.71 | 0.71; 0.65 | 0.59; 0.50 |
| 16 reads | 0.81; 0.75 | 0.76; 0.71 | 0.72; 0.65 | 0.58; 0.52 |

- **Together the row reads and the 32 test inferences find the nine faults of a column, every stuck bit of a converter, an open word line and eight stuck devices in at least 0.99 of the arrays of both networks at 10^4 t0 with ideal converters.** P3 and P4 hold with noise of one step and one read.
- **A single stuck device is found in 0.73 of the arrays of the ResNet-18 and in 0.64 of those of the transformer at 10^4 t0, by the row reads alone.** The share falls with the age, from 0.82 and 0.76 at t0 to 0.57 and 0.51 at 10^6 t0, because the drift of the other devices widens the limits.
- With noise of one step and limits set for these converters one read of every row finds 0.58 and 0.61, and the mean of four reads 0.71 and 0.65, as with ideal converters. E17.9 had 0.25 for the ResNet-18 with the limits of ideal converters. P1 holds, P2 does not: in the transformer repeated reads gain little.
- Gain errors and a word line broken before the checksum columns stay hidden, and an offset of 2 steps is found in 0.17 and 0.01. The broken line changes no output of the network. An offset of 8 steps is found in 1.00 and 0.79.
- An open checksum line in the transformer is found in 0.37 of the arrays at a renewal and by the band in 0.44 of the windows when it is new, in 0.23 when its centre has taken it up.
- The price is arrays without a fault that are reported, 11.8 % and 5.6 % at 10^4 t0 with the weights used here, tiles by the full tiles of their layer or matrix, of which the row reads cause 1.0 % and 0.4 %. The limit of the test inferences is that of t0. E17.18 reports 5.2 % for the ResNet-18 because it weights the stages by their checks per image; with these weights the levels of this run give the same value.
- The band in the transformer finds a new fault of bit 7 of a data converter in 0.95 to 0.96 of the windows, of bit 6 in 0.51 to 0.52, of the upper bits of a checksum converter in 0.97 to 0.99 and a stuck checksum device in 0.56. Faults of devices, rows and lines of the data columns stay at or below 0.02. In the ResNet-18 (E17.13) one open data line has 0.28 and two have 0.81.
