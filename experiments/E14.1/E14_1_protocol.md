# E14.1 protocol: the probe-corrected residual on the trained network, bit-true, against the faults that cost accuracy

Plan: `experiments/E14.1/E14_1_config.py`; code: `experiments/E14.1/E14_1_probe_rules.py`; independent check: `experiments/E14.1/independent/e141_check.py`. The network, its inputs, the blocks, the array builder and the accuracy images are those of E14 (`experiments/E14/`, weights `hwa` frozen by SHA-256); the measured model `hermes1` and the laws of E11 (`build_laws`) are unchanged.

## Why
- E14 used one device draw for each of 70 blocks, the analog residual, activations drawn at random, and one open data column as the only column fault. E9.1 showed that faults of the column readout need the digitized datapath, and E8.3 and E9.2 showed on synthetic arrays that a probe followed by a CUSUM finds column faults that the band finds late or not at all. Neither had the network's activations, whose order of arrival matters to a CUSUM.
- The faults worth finding are those that change the network's output. The same faults are therefore injected into the network, and each fault site is given both its accuracy loss and its detection probability.

## Definitions
- **Arrays**: the 70 blocks of E14 (128 x 128, 128 x 64 in layer1; m = 16, c = 1), programmed 8 times each with new device draws: 560 arrays (`SeedSequence([20261240, 1, block, draw])`). Time points t/t0 = 1, 10, ..., 10^6. Read treatments as in E14: one read state per time point (`per_time`), or a new read for every inference (`per_inference`).
- **Inputs in order of arrival**: runs of consecutive output positions in raster order, continuing into the next image. Each array is calibrated on 40 runs of 100 inferences and evaluated on 8 runs of 1000, starting at random positions of the calibration and the evaluation images (`SeedSequence([20261240, 6, block])` and `[20261240, 7, block]`; other positions for every draw). A CUSUM keeps its state from one run to the next.
- **Datapath**: data columns digitized at 8 bits (step q), checksum columns at 10 bits on the same full scale (step q / 4), as in E6.4. Full scale of a block and readout: the largest |column output| over 16 further device draws (`SeedSequence([20261240, 2, block, draw])`), the calibration inputs and all time points. `direct`: the outputs as read; `ratio`: scaled by one reference cell before the conversion.
- **Probe**: one input vector whose residual P is read through the same datapath (with `per_inference`, 16 reads averaged). `Pm`: the mean calibration input of the block, scaled to the DAC range but to at most 0.9 of the column range at t0; `P1`: a constant input scaled the same way.
- **Statistics**: `r`, the residual; `p1` = r - a P1 with a = sum x / sum p; `pj` = r - a Pm with a the projection x.p / p.p; `pm` = r - a Pm with a = sum x / sum p, which needs one input accumulator per tile and no multiplication by p. In these three the probe is read at the age of the inferences. `pm_half` and `pm_dec`: as `pm` with the probe read at half and at a tenth of the age: the oldest probe in use if a probe is read whenever the age has doubled, or grown tenfold.
- **Rules**, each calibrated per array at t0 on its 4000 calibration inferences to 1 % per inference and group (z in units of its root mean square s0 there):
  - `const_t0`, `const_pm`: |z| > theta0;
  - `band`: |z| > theta0 rho(t), rho(t) E11's law of the readout (the rule of the first experiments);
  - `bandw*`: |z| > theta0 rho_z(t), rho_z(t) from E11's per-value tables on the block's weights and calibration inputs for the statistic z, plus the rounding variance q^2 (1/16 + c^2/m)(1 + mean a^2) / 12 and, for `pm_half` and `pm_dec`, mean a^2 times the variance of the probe difference over the 16 further draws; for the ratio readout times E11's ratio-to-direct factor;
  - `cusum_*`: two-sided CUSUM of z / (s0 rho_z(t)), reference value 0.35, restarted after an alarm, limit h from a two-stage grid;
  - `comb_*`: `bandw` at 0.5 % together with the CUSUM, h set so that both together keep 1 %; either alarm restarts the CUSUM. Main rule: `comb_pm_half`.
- **Window decisions**: a group is reported when at least k of n = 100 (or 1000) consecutive inferences raise an alarm. `fixed`: k from the calibration inferences of all arrays at t0, at most 1 % of the fault-free windows; `matched`: k from the fault-free evaluation windows at the same t, so that every rule is compared at the same window false-alarm rate.
- **Probe comparison**: |P(t) - P(t/2)|, for either probe, against 2.576 times its root mean square over the 16 further draws of the block (1 % per probe and group under a normal law).
- **Faults** of one group per array (`SeedSequence([20261240, 3, block, draw])`): one polarity's bit line of a data column open, the pair open, a data device stuck, eight data devices stuck, the checksum bit line open, its pair open, a checksum device stuck; bit 7, 6, 5 or 4 of the ADC of one data column stuck at 0 or 1; the same on one ADC shared by the 16 data columns of the group. State `after_probe`: the probe in use was read before the fault; `before_probe`: with the fault (`bandw_pm` and `comb_pm`). `active`: the share of inferences in which the fault changes a code.
- **Accuracy, one fault in every tile**: every layer in 128 x 128 tiles, each tile output digitized at 8 bits (full scale: the largest output of the tile over 100 calibration images at t0), E14's effective weights (seeds 0 to 2, one read per age, drift compensation per layer); fault-free, the data line open and the eight ADC faults of one column at E14's column sites, at t0; the fault-free network, the line and bits 6 and 5 stuck at 1 at 10^4 t0; 2000 images.
- **Accuracy, one fault in the network**: at the column site of draw 0 of each of the 70 blocks, the data line open and the eight ADC faults (630 cases), seed 0, t0, 500 images. A case is harmful if it costs more than 1 percentage point. Loss-weighted detection: sum of loss x power over sum of loss, over the cases (losses below 0 count as 0).
- **Load per image**: groups x output positions of every mapped layer; per-layer rates of the evaluated blocks, the mean rate for the layers without blocks.
- **Intervals**: BCa over the 70 blocks (2000 replicates, `SeedSequence([20261240, 11])`), over the images for the accuracy (`SeedSequence([20261240, 13])`).

## Primary claims (direct readout, one read state per age, matched k, n = 100; two-sided p by inverting the BCa interval, Holm over the eight)
- P1 to P3: window power of `comb_pm_half` minus `band` at 10^4 t0 for the data line open, bit 6 stuck at 1 and bit 5 stuck at 1.
- P4: `cusum_pm` minus `cusum_r` for the data line open (the probe's part); P5: `comb_pm_half` minus `bandw_pm_half` (the CUSUM's part).
- P6, P7: false-alarm rate of `comb_pm_half` minus 1 % at 10^4 and 10^6 t0; P8: `comb_pm_dec` minus `comb_pm_half` at 10^4 t0 (a probe per decade instead of one per doubling).

## What is done
- Jobs: 70 blocks, 6 tile runs (3 seeds x 2 ages), 5 site runs (100 images each), in two worker processes; each job writes its records once and is kept on resume; about two hours. The smoke run (other seed, one block per layer, 2 draws, 3 ages, 2000 inferences, 100 images) checks the pipeline.
- Tables: blocks.csv, fpr.csv, windows.csv, detection.csv, probe_check.csv, accuracy.csv, sites.csv, coverage.csv, per_image.csv, primary.csv; records/<job>.npz (alarms per window of 100 inferences, probe residuals, thresholds, predictions).

## Checks
- R0: input files equal E14's frozen SHA-256.
- R1: the calibration windows give a false-alarm rate of at most 1 % for every rule; no healthy code clips in more than a negligible share of the conversions.
- R2: block 0 computed again from scratch inside the run, every record equal; the resumed forward pass of a single fault equals a full pass; the fault-free site predictions equal those of the tile run.
- R3: the independent check rebuilds inputs, arrays, codes, statistics, thresholds and window counts of a subset of blocks with its own code, predictions of a subset of images, and every table value from the records.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- E9.2 (synthetic arrays, analog residual): the CUSUM of the probe-corrected residual finds an open data column within 100 inferences in 0.59 to 0.70 of the cases, the band in 0.19 or less at 10^6 t0. E14: the band finds the open data column in 1 to 3 % of the inferences.
- The rules were chosen in trials with another seed (one block per layer, 4 draws, 4000 inferences, t/t0 = 1, 10^2, 10^4, 10^6). At 10^4 t0, direct readout, windows of 100 inferences and matched k, the data line open was found in 0.03 of the windows by `band`, 0.15 by `bandw_pm`, 0.41 by `cusum_pm` and 0.25 by `comb_pm_half`; bit 6 stuck at 1 in 0.64, 0.90, 0.79 and 0.89; bit 5 stuck at 1 in 0.08, 0.59, 0.56 and 0.53. The CUSUM is better on small persistent errors, the band on large intermittent ones, hence the combined rule. False-alarm rate of `comb_pm_half` 0.97 % at t0 and 1.3 to 1.4 % later; with a probe per decade up to 1.8 %; without the variance of the probe difference in rho_z(t), 1.6 % and up to 2.7 %.
- One scale per group instead of one per array changed the window power by less than 0.03 and was dropped. The amplitude from the input sum gave the same power as the projection. A CUSUM limit calibrated on inferences in random order gave 2.2 % instead of 1 % on consecutive ones.
- The converter adds about 1 % to the variance of the residual.
- In the same trials the constant probe showed the open data line in 0.8 to 0.9 of the comparisons, the mean-input probe in 0.7 to 0.8.
- One fault in every tile, 100 to 400 images, one draw: accuracy losses of about 80 points (bit 7 stuck at 0), 30 (bit 6 stuck at 1), 10 to 17 (line open) and 3 to 5 (bit 5 stuck at 1). Of 162 single faults in the network, 7 cost more than 1 point on 100 images.
- The residuals of the codes are multiples of q / 16, so values equal to a quantile are common; static thresholds are raised by 1e-9 of themselves so that a tie never raises an alarm.

## Results
(after the run)
