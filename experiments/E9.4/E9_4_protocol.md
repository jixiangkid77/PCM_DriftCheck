# E9.4 protocol: the three encodings under the measured device statistics

Plan: `experiments/E9.4/E9_4_config.py`; code: `experiments/E9.4/E9_4_encodings.py`; independent check: `experiments/E9.4/independent/e94_check.py`. Device model `hermes1` of E9 (`src/pcm_drift/devices.py`) with programming, drift and read noise.

## Why
- E1.1 compared the bias mapping (a), the differential pair (b) and sign-magnitude (c) with the provisional drift parameters, and E5.2 the reference of the sign device. E9 and every later run use the measured statistics and the pair only. This experiment repeats the two comparisons with the measured statistics: the mean and the spread of the residual of a sound array per encoding and checksum scale, and the sign devices that drift across their reference.

## Definitions
- **Arrays**: 1000, weights W ~ N(0, 0.5^2) clipped to [-1, 1], 128 x 128, groups of m = 16 columns; checksum values U = clip((c/m) sum of the group, -1, 1) for c = 1, 2, 3 side by side. 1000 inputs per array, uniform on [0, 1). s = 1 - g_min, g_min = 0.05.
- **Encodings** (values read back in units of the weight): `bias`, one device g_min + s (1 + v)/2 per value and one bias device per row at g_min + s/2, value 2 (G - G_bias)/s; `pair`, g+- = g_min + s max(+-v, 0), value (G+ - G-)/s; `sign_magnitude`, one device g_min + s |v|, value (G - g_min)/s with the sign of the sign device.
- **Residual** r = sum_i x_i (checksum value - (c/m) sum of the group). Every device is read once per age; ages t/t0 = 10^(k/2), k = 0 ... 12. `mean` and `spread` (standard deviation) over arrays, inputs and groups.
- **Sign devices**: levels (upper, lower, reference device) (0.8, 0.2, 0.5) as in E5.2 and (1.0, 0.05, 0.4). A sign reads positive if the device lies above the threshold: `reference_device`, one device of the array at the reference level, read at the same age; `time_aware`, the geometric mean of the two programmed levels, lowered over the age like the mean of the upper one, t^(-mu_nu(upper)), no device. A group (128 x 17 sign devices, scale c = 1) holds a flip if one of its signs reads wrong. `edge.csv`: age at which 0.5 % of the groups hold one (running maximum, linear in log t). `sign_magnitude` uses the signs of the second pair with `time_aware`.
- **Seeds**: `SeedSequence([20261290, array]).spawn(4)`: weights, devices, reads, inputs. Device draws in the order bias, pair +, pair -, magnitude, sign and reference of the first pair, of the second pair (programming, then drift, each); reads per age in the same order.
- **Intervals**: percentile (the 50th and the 1950th of 2000 replicates over the arrays), seed (20261290, 0, 1).

## Checks
- R2: array 0 computed again, every record equal. R3: the independent check rebuilds 25 arrays from the formulas of the device model and every table with its intervals from the records. R4: the input files are unchanged at the end of the run.

## Known before the run
- E1.1 (provisional parameters): only the bias mapping has an offset that grows with the age; E5.2: a time-aware threshold moves the edge by a factor of 5 to 200. A scan of the levels with 4000 groups: with (0.8, 0.2) most groups hold a flip already at t0, since programming and read noise are larger than in the provisional model; with (1.0, 0.05) a reference device is best near 0.4. Three other forms of the threshold were tried in smoke runs (geometric mean of both drifted levels, equal distance in standard deviations, half of the upper level); they flip more signs than the one above.

## Record
- Pending.
