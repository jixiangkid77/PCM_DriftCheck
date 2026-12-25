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
- Formal run `20261225_1540` (frozen at commit 07fa25a), 127 s. Outputs in `results/E9.4/20261225_1540/`, log `logs/E9.4/E9.4_20261225_1540.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e94_check.py`): every item agrees, PASS (25 arrays rebuilt, every table with its intervals). R4 PASS.

| encoding, checksum scale c | mean, t0; 10^2; 10^4; 10^6 t0 | spread, the same ages |
|---|---|---|
| bias mapping, 1 | -0.005; -2.037; -3.385; -4.244 | 1.385; 1.162; 1.050; 0.975 |
| bias mapping, 2 | -0.013; -3.805; -6.312; -7.944 | 1.991; 1.672; 1.549; 1.484 |
| bias mapping, 3 | -0.014; -5.339; -8.794; -11.054 | 3.175; 2.640; 2.437; 2.345 |
| differential pair, 1 | -0.002; -0.001; -0.002; -0.001 | 0.394; 0.311; 0.288; 0.282 |
| differential pair, 2 | -0.007; -0.003; -0.005; -0.003 | 0.556; 0.475; 0.466; 0.474 |
| differential pair, 3 | +0.007; +0.005; +0.002; +0.001 | 0.708; 0.619; 0.620; 0.645 |
| sign-magnitude, 1 | +0.004; +0.004; +0.002; +0.002 | 0.348; 0.320; 0.358; 0.398 |
| sign-magnitude, 2 | -0.008; -0.008; -0.003; -0.004 | 0.520; 0.476; 0.521; 0.566 |
| sign-magnitude, 3 | -0.003; -0.007; -0.003; -0.004 | 0.663; 0.621; 0.672; 0.729 |

- **Mean**: the bias mapping has an offset that grows with the age for every scale. At c = 1 the common part of the drift cancels, and the offset comes from the dependence of the mean exponent on the target; at 10^4 t0 it is 3.2 times the spread. The pair and sign-magnitude keep a zero mean at every scale and age (at most 0.009 for the pair at c = 1 to 3).
- **Spread**: at c = 1 the pair has 0.27 to 0.29 of the spread of the bias mapping. Every encoding has the smallest spread at c = 1.

| sign devices, levels; threshold | groups that hold a flip, %, t0; 10^2; 10^4; 10^6 t0 |
|---|---|
| 0.8 and 0.2; reference device | 83.09; 76.35; 80.44; 92.00 |
| 0.8 and 0.2; time_aware | 50.46; 25.64; 44.51; 79.69 |
| 1.0 and 0.05; reference device | 1.44; 0.14; 0.21; 1.44 |
| 1.0 and 0.05; time_aware | 0.00; 0.00; 0.00; 0.00 |

- **Sign devices**: with the levels of E5.2 most groups hold a flip at every age. With the full range a reference device leaves 0.1 to 1.4 % of the groups with a flip; its own programming, drift and read noise hit every group of the array at once. The threshold that follows the age leaves none of the 8000 groups with a flip at any of the 13 ages. The edge of E5 and E5.2 thus belongs to the levels and the reference, not to the encoding.
- Records (`records/arrays.npz`) are not in the history; they are attached to the releases of this repository.
