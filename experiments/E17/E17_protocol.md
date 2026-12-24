# E17 protocol: the check in the running network

Plan: `experiments/E17/E17_config.py`; code: `experiments/E17/E17_running_network.py`; independent check: `experiments/E17/independent/e17_check.py`. Device model (`hermes1`, t0 = 200 s), array, converters, probe, statistics and window decision are those of E15 and E15.1, the fault classes those of E14.2.

## Why
- E14 to E16 take the inputs of every tile from the network without devices, also at 10^4 t0. On a chip they come from layers that have drifted themselves.
- E14 rescales every layer by its summed device current G+ + G- at t0 over that at t. A quarter of this current flows through devices at the lower conductance limit, which drift fastest and cancel in the output G+ - G-, so the factor exceeds the loss of the signal. The checks of E15 to E16 compare outputs before any rescaling. Here one chain serves both: converters first, then one digital factor per layer from a probe read.
- E15.1 uses one pair of limits for every tile. The inferences of a window are neighbouring positions of an image in the first stage and positions of several images in the last, so the window statistics of the stages have different distributions, and the pair reports 3.5 % of the healthy windows in the first stage and 0.07 % in the last (E15.1's records). Here the limits are also set per stage.
- The test inferences of a renewal follow the probe within milliseconds, so their read noise is not independent of the probe's.

## Definitions
- **Chip**: every mapped layer of the retrained network on devices of its own (`SeedSequence([20261260, 9, set, chip, 0, layer])`), 8-bit inputs, every 128 x 128 tile digitized at 8 bits with a full scale of 1.1 times the largest output of the target weights over 128 calibration images (one full scale per tile), read states `SeedSequence([20261260, 9, set, chip, 1, layer, number])`.
- **Gain of a layer**, applied after the converters: `probe`, the summed magnitude of the outputs that the target weights give for one probe input per row of tiles (the mean input magnitude over the calibration images) over the summed magnitude of the converted outputs, read at the last renewal; `current`, E14's ratio of the summed device current at t0 and at t.
- **Renewal** at half the age (at t0 for t0): gain, probe and test inferences. The test inferences of a tile are the inputs it receives at 256 random positions while 128 stored images run through the chip; 512 further positions serve the learned rows.
- **Arms**: `design`, all inputs from the network without devices, read states of probe, test and use independent; `chip`, inputs from the chip at the renewal and in use; `timed`, as `chip`, with a correlation of 0.65 between the read noise of the test inferences and the probe's. For noise with a 1/f spectrum between 1/t and 1/(2 t_read) the correlation of two reads a millisecond apart is 0.51 at t0 and 0.67 at 10^4 t0. The state in use is independent of both (at half the age the same spectrum gives none). Main arm: `timed`.
- **Rules** (E15, E15.1): `none_const`, no offset, spread of the array kept from t0; `none_shrunk`; `p1_const`; `p1_shrunk`, the main rule; `rows_shrunk`; `dig_p1_shrunk`, the checksum formed in digital, one probe.
- **Limits**: from development tiles (E14's 70), chips and images at t0, 40 windows per group, in the same arm: the 0.995 quantiles of the largest running sum and of the sum of squares. `pool`, one pair; `stage`, one pair per stage of the network. A third limit, the 0.999 quantile of the largest |z| of a window, is reported apart (`with_one_inference`) for errors of a single inference.
- **Evaluation**: up to four tiles per layer that no earlier experiment used, where the layer has any, else those of E15.1; 8 other chips, one array per tile and chip (`SeedSequence([20261260, 1, 1, tile, chip])`); 628 test images that no experiment used (positions 5000 to 5627 of E14's permutation), the first 128 as stored images; 80 windows of 100 consecutive inferences per group; ages 1, 10^2, 10^4, 10^6 t0.
- **Faults**: the 34 classes of E14.2, present in the whole window, and `flip_7`, `flip_6`, one inverted converter bit in one inference of the window.
- **Reported**: accuracy over the 500 images in use, per chip, gain and age; windows of healthy groups reported per stage and over the network (stages weighted by their group checks per image; the first convolution counted with stage 1, the classifier with stage 4); windows with a fault reported, tiles weighted by the number of tiles of their layer (`tiles`), equally (`blocks`) and per stage; the same at 1 % of the healthy windows of every stage (`matched`), one factor per stage on both limits; `nine`, the mean over the data line open and the eight converter bits.
- **Intervals**: percentile, 1000 replicates; development and evaluation tiles are drawn anew within every stage and the limits set again in each; for the accuracy, chips and images. p values are bounded below by 2/1000.

## Primary claims (arm `timed`, t/t0 = 10^4; Holm over the six)
- P1: accuracy with the gain `probe` minus the gain `current`.
- P2: windows of healthy groups reported over the network, `p1_shrunk`, limits per stage, minus 1 %. P3: the same rate, arm `chip` minus arm `design`.
- P4: data line open by tiles, `p1_shrunk`: limits per stage minus one pair.
- P5: nine faults by tiles, matched: `p1_shrunk` minus `none_const`. P6: `dig_p1_shrunk` minus `p1_shrunk`.

## Checks
- R2: evaluation tile 0 computed again from the stored inputs, every record equal.
- R3: the independent check rebuilds one chip at one age (ranges, probes, gains, predictions, tile inputs), every window statistic of three arrays and of one development array, the limits and every table, and the primary claims on a part of the replicates.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- Accuracy with E14's devices, reads and inputs, without tile converters, 500 images, three device draws, at 10^2, 10^4, 10^6 t0: gain `current` 0.91, 0.74, 0.42; from the outputs of a probe 0.94, 0.91, 0.85; least squares on the stored weights 0.94, 0.93, 0.90.
- From E15.1's records, one factor per stage on its pair of limits raises the data line open, by tiles, from 0.13 to 0.25 at 10^4 t0; the choice of limits per stage was made on these arrays.
- A smoke run (18 development tiles, 2 chips, 2 ages): accuracy 0.93 against 0.76; `p1_shrunk` with limits per stage reports 1.0 and 1.7 % of the healthy windows of the network at t0 and 10^4 t0; data line open by tiles 0.02 with one pair and 0.52 with limits per stage; inputs from the chip against inputs from the network without devices +0.1 points.

## Record
