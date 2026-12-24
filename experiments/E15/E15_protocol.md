# E15 protocol: offset estimate, scale and decision of the check, on blocks, images and a network not used before

Plan: `experiments/E15/E15_config.py`; code: `experiments/E15/E15_rule_design.py`; independent check: `experiments/E15/independent/e15_check.py`. Networks and test images are those of E14 (frozen by SHA-256); the device model `hermes1`, the array builder and the fault models are those of E14.1.

## Why
- E14.1 chose its rule on the blocks and images on which it was evaluated, compared it only with rules that subtract nothing or one probe, and took the scale over the age from the same device model that generated the arrays. Three things were left open: whether a stronger offset estimate changes the picture (the residual is linear in the known inputs, so its offset can be learned row by row from normal inferences, or the checksum can be formed in digital), whether the scale can be measured instead of modelled, and whether the band with a CUSUM and a count of alarms is needed at all.
- The probe of E14.1 shared its state of the read noise with the inferences, or was read at half the age with the law corrected for it. Here every occasion on which the array is read has its own state.

## Definitions
- **Sets of arrays** (128 x 128, 128 x 64 in layer1; m = 16, c = 1):
  - `dev`: E14's 70 blocks and images of the retrained network, 4 device draws each; gives the limits, and served for the trials below;
  - `held`: up to four tiles of every layer that E14 did not pick (in the layers without further tiles, layer1, layer2.0.conv1 and layer3.0.shortcut, E14's tiles again), 8 draws, with 1000 test images that no experiment has used (positions 3000 to 3999 of E14's permutation);
  - `plain`: E14's 70 blocks of the conventionally trained network, 4 draws, with the same 1000 images.
- **Occasions**: at a renewal the checker reads its probes (one state of the read noise) and then runs its test inferences (a second state); the inferences it checks see a third. Renewals at t0 and, for t/t0 = 10^2, 10^4 and 10^6, at half the age, the oldest renewal in use when they come at every doubling. Read noise `state`: constant over an occasion; `white`: new in every inference, probe reads averaged over 16.
- **Datapath**: data columns 8 bits, checksum columns 10 bits on the same full scale; full scale 1.1 times the largest output of the target weights over the learning inputs; nothing else is known of the devices.
- **Residual**: r = y_ck - lambda sum_j y_j of the codes; with `dig` y_ck is replaced by x . U, U the row sums of the targets, and the data sum is multiplied by kappa, the ratio of the summed |outputs| to the probe expected from the targets to those read at the renewal.
- **Offset estimates**: `none`; `p1`, a P with P the residual of the mean learning input (scaled to the DAC range and to at most 0.9 of the full scale) and a = sum x / sum p; `p4`, the residuals of the four leading right singular vectors of the learning inputs, each read as its positive and its negative part, times the projections of x; `rows`, x . d with d from ridge regression (10^-2 of the mean diagonal) on 512 fault-free inferences at the renewal; `dig`; `dig_p1`.
- **Scale**: `meas`, the root mean square of the statistic over 256 test inferences and all groups at the renewal; `const`, that of t0 at every age; `law`, that of t0 times rho(t) of E14.1 (device model, block weights, calibration inputs; for the probe with the spread of the difference between a read at the renewal and one in another state at the age, over 16 modelled draws).
- **Decision** on z = statistic / scale in consecutive windows of 100 inferences: `mr`, the group is reported when the running sum of z since the start of the window leaves its limits on either side or the sum of z^2 passes its limit; `band`, `cusum` (reference 0.35) and `comb` (band at half the rate with the CUSUM), reported at k alarms in the window.
- **Limits** `pool`: one set per read treatment and offset for every array, age and network, from the 4000 calibration inferences of each `dev` array at t0: 1 % of the inferences for `band`, `cusum` and `comb`; for `mr` 0.5 % of the windows for each of its two parts; k the smallest count with at most 1 % of the calibration windows. `array`: the same from the array's own calibration inferences.
- **Faults** of one group, present after the last renewal: a data line open (one polarity), its pair open, eight data devices stuck, the checksum line open, a checksum device stuck, bit 7, 6, 5 or 4 of a data converter stuck at 0 or 1. Sites `SeedSequence([20261250, 3, set, block, draw])`.
- **Reported**: windows of healthy groups reported with the limits of t0 (`window_rate`); detection at a window rate of exactly 1 % at the age (`power`, limit found again from the healthy windows of the set, randomized between two counts) and with the limits of t0 (`power_t0_limits`).
- **Intervals**: BCa over the blocks (2000 replicates), with the matched limit found again in every replicate and jackknife sample.
- **Cost**: products per inference of a tile, coefficients, probe reads and fault-free inferences per renewal.

## Primary claims (`held`, read noise `state`, t/t0 = 10^4; Holm over the seven)
- P1: `window_rate` of `p1_meas_mr` minus 1 %. P2, P3: detection of the data line open and of bit 5 stuck at 1, `p1_meas_mr` minus `none_const_mr`.
- P4 (the scale): mean detection over nine faults (data line open, the eight converter faults), `p1_meas_mr` minus `p1_const_mr`. P5 (the decision): minus `p1_meas_comb`. P6: `rows_meas_mr` minus `p1_meas_mr`.
- P7: `window_rate` of `p1_meas_mr` minus `p1_law_mr`.

## Checks
- R0: input files equal E14's frozen SHA-256. R1: the calibration windows of `dev` give at most 1 % for every rule; share of clipped codes.
- R2: one block of `held` computed again from scratch, every record equal.
- R3: the independent check rebuilds the pooled limits from all `dev` arrays; block choice, inputs, arrays, renewals, statistics and window decisions of a subset of arrays; every estimate of the tables, and the intervals of a part of the rows and of the primary claims.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- Trials on `dev` with other device draws (35 blocks x 4 draws): the running sum with the sum of squares detected about as much as the band with the CUSUM and a count (10^4 t0, one probe, measured scale, matched windows: data line open 0.24 against 0.23, bit 5 stuck at 1 0.38 against 0.33, bit 6 0.86 against 0.88, bit 7 at 1 0.96 against 0.93, stuck checksum device 0.65 against 0.50) with two accumulators per group and no count, and it was chosen for that. The sum of |z| instead of z^2 was weaker on the stuck checksum device and bit 6.
- In the same trials (`none`, `p1`, `p4`, `rows`; read noise `state`) `window_rate` with the measured scale was 0.8 to 1.4 % at every age, with single blocks up to 16 %, and with the constant scale 0.3 to 0.6 % at 10^4 t0; the learned rows found the data line open in 0.55 of the windows, with white read noise in 1.00.
- No trial used the images or tiles of `held` with their seeds, or the network `plain`, except the smoke run of this code, which was read only on `dev`.

## Results
(after the run)
