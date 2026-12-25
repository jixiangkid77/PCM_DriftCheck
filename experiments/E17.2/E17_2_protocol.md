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
