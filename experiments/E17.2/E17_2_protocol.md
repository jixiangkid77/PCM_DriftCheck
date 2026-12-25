# E17.2 protocol: centre and width of the tolerance band in the running network

Plan: `experiments/E17.2/E17_2_config.py`; code: `experiments/E17.2/E17_2_band_width.py`; independent check: `experiments/E17.2/independent/e172_check.py`. Tiles, arrays, renewals, probes, window statistics, limits and fault sites are those of E17 (arm `timed`).

## Why
- E3 and E9 give the variance of the residual with time in closed form, for a centre at zero and inputs that keep their distribution. In the running network (E17) the centre moves with the drift of each array, the inputs change with the age, and the rule of E17 divides by a spread measured at every renewal. This experiment separates the two parts of the band: where its centre lies, and whether its width can follow the law instead of a measurement.

## Definitions
- **Residual** of a group: checksum output minus the scaled sum of its 16 data columns. **Centre**: `zero`, or `probe`, the residual P of one probe input p at the last renewal (t0 and half the age in use), scaled by a = sum of the inputs / sum of p.
- **Width**: the spread s0 per group measured at t0 with 256 test inferences (root of the mean of the array's and the group's mean square, as in E17), times a factor: `t0`, 1; `law`, the root of V(t, X) / V(t0, X0); `law_in0`, the same with X0 in both; `measured`, the measured spread at the last renewal over s0. X are the tile inputs of the 128 stored images at the last renewal, X0 those at t0.
- **Law** V(t, X), mean over the inputs x and the groups of a tile: sum over the rows of z_i^2 v_i(t) + (sum over the rows of z_i mu_i(t))^2 + (1 + a^2) q^2 / 96, with z = x for the centre `zero` and x - a p for `probe`; mu_i and v_i, mean and variance of the defect of row i given its stored values, are integrated over programming, drift and read noise of the devices (E9, E11); q is the converter step of a data column, the checksum converter having two bits more. With `probe` it adds a^2 D(t), D the mean square of the difference between the residuals of the probe read at the last renewal and read again in use, from 16 modelled arrays per tile that hold the stored values. The law uses the stored values, the inputs and the device statistics, no measurement of an array.
- **Rules**: `zero_t0`, `zero_law`, `probe_t0`, `probe_law_in0`, `probe_law` (main), `probe_measured` (the main rule of E17). Decision per window of 100 inferences: running sum or sum of squares above its limit; limits per stage from the 8 development chips of E17 at t0, 0.995 quantiles.
- **New chips**: the chips 8 to 15 of E17's seeds; E17 and every rule choice so far used 0 to 7. The network runs on each of them at every renewal and in use. The same rules on E17's own records (chips 0 to 7, three arms) are reported beside them.
- **Measures**: windows of healthy groups reported, per stage and over the network; faults of E15 (`nine`: data line open and the eight converter bits), tiles weighted by the tiles of their layer, with the limits of t0 and `matched`, one factor per stage on both limits so that 1 % of the healthy windows are reported at that age; measured spread over that of the law.
- **Intervals**: percentile, 1000 replicates; development and evaluation tiles drawn anew within every stage, the limits set again in each.

## Primary claims (new chips, 10^4 t0; Holm over the five)
- P1 healthy windows reported over the network with `probe_law`, minus 1 %. P2 the same, `probe_law_in0` minus `probe_law`. P3 measured spread over that of the law (`probe`, inputs of the last renewal), minus 1. P4 `nine`, matched: `probe_law` minus `zero_law`. P5 `nine`, matched: `probe_measured` minus `probe_law`.

## Checks
- R0: `probe_measured` on E17's chips gives the healthy rates of E17. R2: tile 0 computed again, every record equal. R3: the independent check integrates the law from the device formulas, rebuilds the inputs of a new chip, the records of two tiles, and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- From E17's records, chips 0 to 7, healthy windows over the network at 1, 10^2, 10^4, 10^6 t0 (%): `zero_t0` 0.76, 0.38, 1.81, 3.50; `probe_law_in0` 1.14, 1.43, 2.69, 4.35; `probe_law` 1.14, 1.04, 1.29, 1.53; `probe_measured` 1.14, 0.79, 0.71, 0.75. Measured spread over that of the law 1.02 to 1.03. E15, held blocks, 10^4 t0, limits of t0: windows reported 0.82 % with the law and 0.76 % measured, `nine` 0.542 and 0.540.
- Smoke run on two further chips and two ages: every check passed; at 10^4 t0 `probe_law` reported 1.5 % of the healthy windows, `probe_law_in0` 3.6 %.

## Record
- Formal run `20261225_1413` (frozen at commit 438452d), 1709 s in one segment. Outputs in `results/E17.2/20261225_1413/`, log `logs/E17.2/E17.2_20261225_1413.log`. The smoke run of the code and its check passed.
- R0 PASS (0 difference at every age). R2 PASS. R3 (`e172_check.py`): every item agrees, PASS (inputs of one new chip, two tiles on one new chip each with every age and fault, the law on chips of both runs, every table with its intervals). R4 PASS.
- **Primary claims** (new chips, 10^4 t0; Holm over five, p at most): P1 `probe_law` minus 1 % +0.45 (+0.06 to +1.20), p 0.022 (points). P2 inputs of t0 instead of those of the last renewal +1.55 (+1.19 to +2.06), p 0.010 (points). P3 measured spread over that of the law, minus 1, +1.6 (+0.8 to +2.4), p 0.010 (%). P4 `nine`, matched, `probe_law` minus `zero_law` +0.192 (+0.162 to +0.217), p 0.010. P5 `probe_measured` minus `probe_law` +0.013 (+0.003 to +0.020), p 0.016.
- New chips. The network classifies 0.924, 0.921, 0.897, 0.865 of the 500 images at the four ages (0.928 without devices).

| windows of healthy groups reported over the network (%), new chips (chips of E17) | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `zero_t0` | 0.98 (0.97) | 0.97 (0.62) | 3.30 (3.04) | 5.89 (5.89) |
| `zero_law` | 0.98 (0.97) | 1.80 (1.62) | 3.44 (3.32) | 4.43 (4.42) |
| `probe_t0` | 1.04 (1.14) | 0.43 (0.29) | 0.58 (0.38) | 0.80 (0.70) |
| `probe_law_in0` | 1.04 (1.14) | 1.61 (1.40) | 3.00 (2.63) | 4.55 (4.35) |
| `probe_law` | 1.04 (1.14) | 1.17 (1.02) | 1.45 (1.25) | 1.62 (1.52) |
| `probe_measured` | 1.04 (1.14) | 0.86 (0.79) | 0.92 (0.71) | 0.93 (0.75) |

| `nine`, limits of t0; matched | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| `zero_t0` | 0.513; 0.499 | 0.476; 0.501 | 0.483; 0.425 | 0.496; 0.386 |
| `zero_law` | 0.513; 0.499 | 0.560; 0.507 | 0.566; 0.452 | 0.561; 0.425 |
| `probe_t0` | 0.605; 0.603 | 0.560; 0.644 | 0.545; 0.638 | 0.538; 0.609 |
| `probe_law_in0` | 0.605; 0.603 | 0.675; 0.646 | 0.707; 0.641 | 0.716; 0.611 |
| `probe_law` | 0.605; 0.603 | 0.652; 0.644 | 0.661; 0.644 | 0.654; 0.618 |
| `probe_measured` | 0.605; 0.603 | 0.643; 0.650 | 0.657; 0.656 | 0.652; 0.646 |

- **Width**. With the centre at the probe the measured spread falls to 0.868, 0.843, 0.861 of its value at t0 (10^2, 10^4, 10^6 t0), the law to 0.850, 0.829, 0.840 with the inputs of the last renewal and to 0.813, 0.759, 0.746 with those of t0. The measurement is above the law by 2.2, 1.6, 2.2 %; with the inputs of t0 it would be 7 to 15 %. The inputs matter because the layers before a tile drift as well.
- **Healthy groups**. The law keeps the rate between 1.04 and 1.62 %, somewhat above 1 % from 10^4 t0 on; by stage at 10^4 t0 1.31, 1.66, 1.62, 1.23 %. The measured width stays below 1 % after t0. Without a probe the rate rises to 4.4 % with the law and to 5.9 % with the width of t0.
- **A constant width around the probe** reports 0.4 to 0.8 % after t0: the residual shrinks, and the width of t0 is then too wide. With the limits of t0 it finds 0.545 of `nine` at 10^4 t0 against 0.661 with the law.
- **Detection** with the law and with the measured width is within 0.013 of each other at 10^4 t0 and 0.029 at 10^6 t0 at matched rates. The centre is what counts: +0.19 for `nine` against the centre at zero.
- The values given for `zero_t0` under "Known before the run" are those of E17's `none_const`, whose width is one per array; here every rule has a width per group.
- The rates on E17's own chips agree with those on the new ones within 0.4 points for the rules with a probe.
- Records (`records/*.npz`) and the inputs of the tiles (`partial/*.npz`) are not in the history; they are attached to the releases of this repository.
