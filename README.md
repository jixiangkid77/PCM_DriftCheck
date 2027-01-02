# PCM_DriftCheck

Simulation of **concurrent error detection on drifting phase change memory
crossbars**: a checksum column watches a group of columns while the crossbar
computes, and a tolerance band that follows the drift decides when a deviation
is an error.

## The experiment

**Question.** A crossbar computes matrix-vector products with weights stored as
conductances of phase change memory. The conductances fall with a power law of
the time since programming, and every device has its own exponent. The checksum
column of a group therefore no longer equals the scaled sum of the columns, even
without a fault. How large may the difference be before it counts as an error,
how does this limit move over the years, and which faults are found with it?

**Setup.**

- *Devices*: programming error, drift and 1/f read noise from published fits to
  measured arrays (three device models, `measured_model.py`), used in E3.3, E6.3, E6.5 to
  E6.9 and all runs from E9 on. The other runs of the first series sweep assumed
  parameters over a grid.
- *Arrays*: 128 x 128 weights as differential pairs, 16 data columns and one
  checksum column per group, 8-bit converters for the data and 10-bit converters
  for the checksum, 8-bit inputs.
- *Workloads*: synthetic arrays with normal weights, a ResNet-18 on CIFAR-10 and
  a vision transformer on CIFAR-100, both retrained with weight noise. In E17 and
  E18 the whole network runs on simulated chips, so the inputs of an array come
  from layers that drift themselves.
- *Time*: from t0 = 200 s after programming to 10^6 t0, about 6.3 years.

**Rule.** The residual of a group is the checksum output minus the scaled sum of
its data columns. The band has a centre and a width. A probe input that is read
whenever the age has doubled gives the centre. The width is
`f(t) = theta0_hat * rho(t)`: one number per group, calibrated at t0, times a
growth factor that a variance law computes from the device statistics and the
stored weights. Two sums over 100 inferences are compared with limits that are
set once at t0.

**Order of the runs.**

1. E1 to E5, E2.1, E3.1 to E3.3, E5.1, E5.2: the residual without a fault, the
   variance law, detection of single faults, reference cells, error of the clock.
2. E8 to E8.4: exact equality, a constant tolerance and online thresholds on the
   same arrays and faults.
3. E9 to E11, E13: the same questions with measured device statistics, other
   encodings and codes, a bound for every rule on the residuals, deviations that
   devices share.
4. E14 to E14.13: faults in the two networks and what they cost in accuracy.
5. E15 to E17.21: the final rule, chosen on development arrays and tested on
   other chips and images. E16 to E16.6 change devices, drift, temperature,
   converters and images.
6. E18 to E18.7: the second network.
7. E12 to E12.11: time and verifications until a fault is found, against test
   reads with as many conversions.
8. E6 to E6.9: the checker as a circuit, synthesized with an open 130 nm library.

**Results in short.**

| result | ResNet-18 | transformer | run |
|---|---|---|---|
| largest share of healthy windows reported from t0 to 10^6 t0, band | 0.52 % | 0.29 % | E17.17 |
| the same, constant tolerance | 1.95 % | 0.18 % | E17.17 |
| mean detection of nine column faults at 10^4 t0, band | 0.57 | 0.32 | E17.17 |
| the same, constant tolerance | 0.43 | 0.19 | E17.17 |
| faults that cost more than one point of accuracy, reported within 1000 inferences, band | 0.98 | 0.94 | E14.10 |
| the same, constant tolerance | 0.90 | 0.85 | E14.10 |
| changes of devices, drift, converters, temperature and images under which the rate stays below 1 %, width from the law | 19 of 33 | 15 of 21 | E16.5, E16.6, E18.7 |
| the same, width from the median of the array | 24 of 33 | 19 of 21 | E16.5, E16.6, E18.7 |
| the same, constant tolerance | 3 of 33 | 18 of 21 | E16.5, E16.6, E18.7 |

A single deviating data device stays below the limit of detection at every age
(E10): with 16 columns a rule on the residuals needs a deviation of 3.6
times the largest conductance at t0 and of 2.1 times at 10^6 t0. A fault that is present when the
probe is read enters the centre. Reads of single rows and 32 stored test
inferences at the renewal find most of these faults (E14.6, E17.9, E17.18), one
stuck data device at 10^4 t0 in 0.73 of the arrays of the ResNet-18 and in 0.64
of those of the transformer (E17.20). The last matrix of each network reports
more healthy windows than the others, 3.0 % and 7.4 % at 10^6 t0 (E17.21), and
has less than 0.01 % of the checks of an image. The checker takes 1342 gate
equivalents per group (E6.9).

## Repository layout

Every experiment has an id (E1, E1.1, ..., E18.7), and each top-level directory
holds one folder per id, so everything about an experiment is found under the
same folder name.

```
PCM_DriftCheck/
├── experiments/<id>/    plan (E*_config.py), script and protocol (E*_protocol.md; the experiments
│   │                    of the first series, E1 to E6, E6.1 and E8 to E8.2, have no protocol)
│   ├── independent/     independent check, written from the protocol alone
│   └── training/        E14 only: training of the two networks (scripts and Colab notebooks)
├── results/<id>/<run>/  tables and configuration of each formal run, output of the independent check
│   └── partial/         one file per configuration or job, written as the run progresses
├── logs/<id>/           log of every run
├── rtl/<id>/            design files: E6 checker, E6.3 checker with writable band tables, E6.5 checker
│                        with probe correction and CUSUM, E6.6, E6.7 and E6.9 checkers with window
│                        sums, E8.2 online estimators (cost reference)
├── tb/<id>/             testbenches and vectors of the same designs
├── synth/<id>/          yosys and OpenSTA scripts; netlists and timing reports in out/
├── src/pcm_drift/       shared library: drift_model, devices, measured_model, crossbar,
│                        encodings, checksum, faults, metrics, model, io_utils, provenance
└── third_party/         unmodified aihwkit 1.2.0 noise-model files (MIT), read by the E9 check G1
```

`<run>` is the start time of the run (YYYYMMDD_HHMM, JST), a suffix `_smoke`
marks pipeline checks. Running an experiment writes `results/<id>/<run>/` and
`logs/<id>/<id>_<run>.log`, never overwriting an earlier run. The record
directories of E1 to E8 (E6.1, E8.1 and E8.2 included) are produced locally and
are not part of this repository; their logs are, so the gate verdicts stay
visible. From E1.1 and E3.1 on, the tables and the configuration of each formal
run are in `results/`, and its per-array records (`.npz`) are in the release
`run-records`.

`src/pcm_drift` holds the drift model and the crossbar simulator, shared by all
experiments so that every comparison runs on the same code. Each script loads
its plan, calls the library and writes one run directory; later experiments
import the plans and functions of earlier ones by file name.

The file hashes in the `config.json` of a run are those of the files at the time
of that run; `pcm_drift.provenance` finds the version with a given hash in the
git history.

## Experiments

| id | script | question | formal run |
|---|---|---|---|
| [E1](experiments/E1) | [`E1_naive_checksum_failure.py`](experiments/E1/E1_naive_checksum_failure.py) | how does a fixed threshold fail under drift, and how do the three encodings differ | `20260829_1239`: [log](logs/E1/E1_20260829_1239.log) |
| [E1.1](experiments/E1.1) | [`E1_1_residual_scale.py`](experiments/E1.1/E1_1_residual_scale.py) | E1's fault-free residual statistics and constant-threshold rate on 500 arrays, with intervals over arrays | `20261220_0404`: [tables](results/E1.1/20261220_0404), [log](logs/E1.1/E1.1_20261220_0404.log) |
| [E2](experiments/E2) | [`E2_residual_model_validation.py`](experiments/E2/E2_residual_model_validation.py) | does the closed-form residual variance law match simulation | `20260829_1344`: [log](logs/E2/E2_20260829_1344.log) |
| [E2.1](experiments/E2.1) | [`E2_1_model_scale.py`](experiments/E2.1/E2_1_model_scale.py) | the same law against the 500-array record of E1.1, with intervals over arrays | `20261220_0523`: [tables](results/E2.1/20261220_0523), [log](logs/E2.1/E2.1_20261220_0523.log) |
| [E3](experiments/E3) | [`E3_validity_domain_scan.py`](experiments/E3/E3_validity_domain_scan.py) | detection limits, the segmentation and scale criteria, budget backtest | `20260830_0124`: [log](logs/E3/E3_20260830_0124.log) |
| [E3.1](experiments/E3.1) | [`E3_1_backtest_scale.py`](experiments/E3.1/E3_1_backtest_scale.py) | E3's budget backtest with an independent calibration ensemble (500 arrays) and 500 evaluation arrays (2000 for the main configuration): two-stage intervals, spread over groups and arrays, system-level alarm rates | `20261220_0404`: [tables](results/E3.1/20261220_0404), [log](logs/E3.1/E3.1_20261220_0404.log) |
| [E3.2](experiments/E3.2) | [`E3_2_ratio_robustness.py`](experiments/E3.2/E3_2_ratio_robustness.py) | false-alarm control on the provisional grid: reference cells, a scale-mixture threshold, the check before the ratio scaling and an all-ones probe, against E3.1's band, with two-stage intervals | `20261220_1145`: [tables](results/E3.2/20261220_1145), [log](logs/E3.2/E3.2_20261220_1145.log) |
| [E3.3](experiments/E3.3) | [`E3_3_clock_error.py`](experiments/E3.3/E3_3_clock_error.py) | what an error of the clock does: the law taken at 0.1 to 10 times the true age, on 1000 new arrays of the measured model, for the band and for the probe-corrected rules | `20261224_0328`: [tables](results/E3.3/20261224_0328), [log](logs/E3.3/E3.3_20261224_0328.log) |
| [E4](experiments/E4) | [`E4_baseline_comparison.py`](experiments/E4/E4_baseline_comparison.py) | the three decision rules against each other | `20260830_0150`: [log](logs/E4/E4_20260830_0150.log) |
| [E5](experiments/E5) | [`E5_fault_class_coverage.py`](experiments/E5/E5_fault_class_coverage.py) | coverage by fault class and the sign-flip confusability edge | `20260830_0349`: [log](logs/E5/E5_20260830_0349.log) |
| [E5.1](experiments/E5.1) | [`E5_1_fault_classes.py`](experiments/E5.1/E5_1_fault_classes.py) | E5's fault classes on 500 arrays with intervals, and the fault classes of E9.1 under the provisional statistics | `20261220_1354`: [tables](results/E5.1/20261220_1354), [log](logs/E5.1/E5.1_20261220_1354.log) |
| [E5.2](experiments/E5.2) | [`E5_2_sign_reference.py`](experiments/E5.2/E5_2_sign_reference.py) | the sign reference of encoding c: E5's PCM reference cell against two fixed thresholds and a time-aware threshold, the edge t_c in model and simulation | `20261220_1348`: [tables](results/E5.2/20261220_1348), [log](logs/E5.2/E5.2_20261220_1348.log) |
| [E6](experiments/E6) | [`E6_checker_flow.py`](experiments/E6/E6_checker_flow.py) | RTL of the digitized checker, bit-true behaviour, area and timing | `20260830_1309`: [log](logs/E6/E6_20260830_1309.log) |
| [E6.1](experiments/E6.1) | [`E6_1_synth_fix.py`](experiments/E6.1/E6_1_synth_fix.py) | synthesis of the self-contained checker with the 32-interval band evaluator, area and timing | `20261220_0230`: [log](logs/E6.1/E6.1_20261220_0230.log) |
| [E6.2](experiments/E6.2) | [`E6_2_bittrue_scale.py`](experiments/E6.2/E6_2_bittrue_scale.py) | E6's design procedure and bit-true backtest at ensemble scale (500 calibration and 500 evaluation arrays): digitized against float false-alarm rates at 6, 8 and 10 bits with intervals | `20261220_1350`: [tables](results/E6.2/20261220_1350), [log](logs/E6.2/E6.2_20261220_1350.log) |
| [E6.3](experiments/E6.3) | [`E6_3_block_band.py`](experiments/E6.3/E6_3_block_band.py) | the block-aware band of E14 in hardware: writable band tables ({base, dlt} per segment, or node values only) loaded per array with theta0 rho_w(t); table error against each block's band for 8, 16 and 32 segments and 3 or 5 fraction bits, bit-true RTL simulation, sky130 synthesis and timing against the E6.1 checker | `20261221_1430`: [tables](results/E6.3/20261221_1430), [log](logs/E6.3/E6.3_20261221_1430.log) |
| [E6.4](experiments/E6.4) | [`E6_4_mixed_width.py`](experiments/E6.4/E6_4_mixed_width.py) | the digitized checker with 10-bit checksum columns and 8-bit data columns, and with every column at 10 bits, through E6's design procedure and the PWL band evaluator, backtested on E3.1's arrays against the float band | `20261220_1914`: [tables](results/E6.4/20261220_1914), [log](logs/E6.4/E6.4_20261220_1914.log) |
| [E6.5](experiments/E6.5) | [`E6_5_probe_checker.py`](experiments/E6.5/E6_5_probe_checker.py) | the probe-corrected band and CUSUM of E14.1 in hardware: widths and an integer model on E14.1's 560 arrays against the float rule, bit-true RTL simulation, sky130 area, timing and power against the checker of E6.1 | `20261224_0617`: [tables](results/E6.5/20261224_0617), [log](logs/E6.5/E6.5_20261224_0617.log) |
| [E6.6](experiments/E6.6) | [`E6_6_window_checker.py`](experiments/E6.6/E6_6_window_checker.py) | the rule of E15.1 in hardware: widths and an integer model on E15.1's arrays against the float rule, bit-true RTL simulation, every register bit stuck at 0 and at 1 with a self-test for the renewal, sky130 area, timing and power against the checker of E6.1 and against a monitor of the converter bits | `20261224_1559`: [tables](results/E6.6/20261224_1559), [log](logs/E6.6/E6.6_20261224_1559.log) |
| [E6.7](experiments/E6.7) | [`E6_7_stage_checker.py`](experiments/E6.7/E6_7_stage_checker.py) | the rule of E17 in hardware: wider sums for limits per stage, a limit on a single inference, integer model on E17's arrays, bit-true RTL simulation, register faults with a self-test, sky130 area, timing and power | `20261225_0725`: [tables](results/E6.7/20261225_0725), [log](logs/E6.7/E6.7_20261225_0725.log); `20261225_0705`, a first run with another self-test: [tables](results/E6.7/20261225_0705) |
| [E6.8](experiments/E6.8) | [`E6_8_register_faults.py`](experiments/E6.8/E6_8_register_faults.py) | stuck-at faults in the registers of E6.7's checker, judged window by window on one array per stage, and the self-test as in use at two margins | `20261225_0938`: [tables](results/E6.8/20261225_0938), [log](logs/E6.8/E6.8_20261225_0938.log) |
| [E6.9](experiments/E6.9) | [`E6_9_quarter_checker.py`](experiments/E6.9/E6_9_quarter_checker.py) | E6.7's checker for limits at a quarter of the share and for inputs with both signs: wider sums, a signed mean input code, integer model on 549 arrays of the ResNet-18 and 672 of the transformer at four ages, bit-true RTL simulation, register faults with a self-test, sky130 area, timing and power | `20261229_2044`: [tables](results/E6.9/20261229_2044), [log](logs/E6.9/E6.9_20261229_2044.log) |
| [E8](experiments/E8) | [`E8_published_baselines.py`](experiments/E8/E8_published_baselines.py) | the band against the published decision rules (exact equality, constant tolerance, mean tracking, online variance-adaptive thresholds) on the E3 ensembles and the E4 fault set | `20261220_0231`: [log](logs/E8/E8_20261220_0231.log) |
| [E8.1](experiments/E8.1) | [`E8_1_transient.py`](experiments/E8.1/E8_1_transient.py) | exploratory: excess alarms after a fault appears, band vs online estimators | `20261220_0233`: [log](logs/E8.1/E8.1_20261220_0233.log) |
| [E8.2](experiments/E8.2) | [`E8_2_online_hw.py`](experiments/E8.2/E8_2_online_hw.py) | RTL, bit-true check and synthesis of the online estimators as a cost reference | `20261220_0233`: [log](logs/E8.2/E8.2_20261220_0233.log) |
| [E8.3](experiments/E8.3) | [`E8_3_rule_comparison.py`](experiments/E8.3/E8_3_rule_comparison.py) | the decision rules of E4 and E8, constant tolerances from an age table, CUSUM rules and a per-group band with an additive drift term on the arrays of E3.1: false alarms with two-stage intervals, and detection of device offsets, E4's fault and column faults per inference, with latencies and at the group level | `20261220_1605`: [tables](results/E8.3/20261220_1605), [log](logs/E8.3/E8.3_20261220_1605.log) |
| [E8.4](experiments/E8.4) | [`E8_4_transient_scale.py`](experiments/E8.4/E8_4_transient_scale.py) | E8.1's transient after a fault appears within a stream, on the arrays of E3.1 with intervals: the band, the probe, the EWMA and CUSUM rules, both readouts, E4's fault and a checksum column that reads 0, abrupt or as a ramp | `20261220_1833`: [tables](results/E8.4/20261220_1833), [log](logs/E8.4/E8.4_20261220_1833.log) |
| [E9](experiments/E9) | [`E9_measured_statistics.py`](experiments/E9/E9_measured_statistics.py) | the band under measurement-fitted PCM statistics (HERMES one and two devices, the earlier IBM model, RESET at 0) with read noise: law check, false-alarm rates with two-stage intervals, paired contrasts (check G1 against the aihwkit source: `E9_g1_aihwkit.py`, `20261220_0516`, results and log under `E9_G1`) | `20261220_0518`: [tables](results/E9/20261220_0518), [log](logs/E9/E9_20261220_0518.log) |
| [E9.1](experiments/E9.1) | [`E9_1_fault_classes.py`](experiments/E9.1/E9_1_fault_classes.py) | fault classes of the differential encoding under the measured statistics (devices, rows, bit and word lines, inputs, column readout and ADC, abnormal drift, the reference cell, bridges): detection within a window at a controlled false-alarm rate, the time range of detection and d_min, analog and 8-bit digitized datapaths | `20261220_1333`: [tables](results/E9.1/20261220_1333), [log](logs/E9.1/E9.1_20261220_1333.log) |
| [E9.2](experiments/E9.2) | [`E9_2_measured_rules.py`](experiments/E9.2/E9_2_measured_rules.py) | the decision rules of E8.3 under the measured statistics (hermes1, both read-noise treatments of E11, both readouts): false alarms with two-stage intervals, and detection of E11's faults and of device offsets per inference, with latencies and at the group level | `20261220_1658`: [tables](results/E9.2/20261220_1658), [log](logs/E9.2/E9.2_20261220_1658.log) |
| [E9.3](experiments/E9.3) | [`E9_3_operating_point.py`](experiments/E9.3/E9_3_operating_point.py) | at which nominal rate, from 3 % to 0.01 %, the constant tolerance, the band and the probe-corrected rules should run when a group is judged by its alarms in a window; 1000 new arrays of the measured model, window false-alarm rate exactly 1 % | `20261224_0231`: [tables](results/E9.3/20261224_0231), [log](logs/E9.3/E9.3_20261224_0231.log) |
| [E9.4](experiments/E9.4) | [`E9_4_encodings.py`](experiments/E9.4/E9_4_encodings.py) | the bias mapping, the differential pair and sign-magnitude under the measured statistics: mean and spread of the residual, and sign devices that drift across a reference device or a threshold that follows the age | `20261225_1540`: [tables](results/E9.4/20261225_1540), [log](logs/E9.4/E9.4_20261225_1540.log) |
| [E9.5](experiments/E9.5) | [`E9_5_exact_equality.py`](experiments/E9.5/E9_5_exact_equality.py) | exact equality of the rounded checksum output and the rounded sum at 1 to 12 bits under the measured statistics: false alarms, the law that explains them, detection against a limit with the same false alarms, and counts of unequal codes over 100 inferences | `20261227_2053`: [tables](results/E9.5/20261227_2053), [log](logs/E9.5/E9.5_20261227_2053.log) |
| [E9.6](experiments/E9.6) | [`E9_6_measured_values.py`](experiments/E9.6/E9_6_measured_values.py) | the device models of the simulations beside published measurements: spread after programming, drift exponent, and decrease and spread after 14 h | `20261229_2044`: [tables](results/E9.6/20261229_2044), [log](logs/E9.6/E9.6_20261229_2044.log) |
| [E10](experiments/E10) | [`E10_detection_bound.py`](experiments/E10/E10_detection_bound.py) | a bound on detection for every rule that observes the checksum residuals of one read state (row law from sampled devices), d_min(t), and what a pre-fault reference, two read states and design measures change (check G1 against simulated rows) | `20261220_0851`: [tables](results/E10/20261220_0851), [log](logs/E10/E10_20261220_0851.log) |
| [E10.1](experiments/E10.1) | [`E10_1_probe_bound.py`](experiments/E10.1/E10_1_probe_bound.py) | the bound of E10 for an observer who also holds one probe read from before the fault, with independent, correlated and identical read noise | `20261225_0949`: [tables](results/E10.1/20261225_0949), [log](logs/E10.1/E10.1_20261225_0949.log) |
| [E10.2](experiments/E10.2) | [`E10_2_linear_codes.py`](experiments/E10.2/E10_2_linear_codes.py) | the detection bound of one deviating device for every linear code with a given number of check values, and eleven codes: weighted sums, several sums over the same columns, sums over rows, both directions; check values in devices or exact | `20261227_2053`: [tables](results/E10.2/20261227_2053), [log](logs/E10.2/E10.2_20261227_2053.log) |
| [E11](experiments/E11) | [`E11_false_alarm_control.py`](experiments/E11/E11_false_alarm_control.py) | false-alarm control under the measured statistics: reference cells, a scale-mixture threshold, the check before the ratio scaling, input-normalized and per-group bands, predicted, measured and probed group means, a digital checksum; two read-noise treatments, a fresh ensemble for the primary claims, a law-mismatch variant, detection of four faults, overhead | `20261220_1107`: [tables](results/E11/20261220_1107), [log](logs/E11/E11_20261220_1107.log) |
| [E12](experiments/E12) | [`E12_verification.py`](experiments/E12/E12_verification.py) | what an alarm costs: verification of an alarmed group against golden column values (the stored weights, or a readback of the programmed devices), the share of faults found within 2000 inferences and the verifications until then, against blind periodic testing with the same budget and against a refresh as a change test | `20261221_0203`: [tables](results/E12/20261221_0203), [log](logs/E12/E12_20261221_0203.log) |
| [E12.1](experiments/E12.1) | [`E12_1_probe_verification.py`](experiments/E12.1/E12_1_probe_verification.py) | whether an alarm of the probe-corrected rules is confirmed, on the arrays of E14.1: every alarm verified or only a window decision, against the stored weights or by reading the probe again; faults found within 8000 inferences, first times, verifications per 1000 inferences | `20261224_0608`: [tables](results/E12.1/20261224_0608), [log](logs/E12.1/E12.1_20261224_0608.log) |
| [E12.2](experiments/E12.2) | [`E12_2_policies.py`](experiments/E12.2/E12_2_policies.py) | time until a fault is confirmed, false confirmations and products of the rule of E15.1, of column checks at regular intervals with the same number of products, of repeated probe reads and of a monitor of the converter bits; faults that stay and faults that last 50 to 500 inferences | `20261224_1654`: [tables](results/E12.2/20261224_1654), [log](logs/E12.2/E12.2_20261224_1654.log) |
| [E12.3](experiments/E12.3) | [`E12_3_confirmation.py`](experiments/E12.3/E12_3_confirmation.py) | the policies of E12.2 in the running network of E17: a second check before a group is declared faulty, a monitor of the converter bits with a window of 100, faults that begin at any inference | `20261225_0145`: [tables](results/E12.3/20261225_0145), [log](logs/E12.3/E12.3_20261225_0145.log) |
| [E12.4](experiments/E12.4) | [`E12_4_continuous.py`](experiments/E12.4/E12_4_continuous.py) | continuous operation without a fault on 1000 images per chip: healthy groups reported, caught and declared per image with three second checks; a probe input and two converter references every 100 inferences against the checksum | `20261225_0541`: [tables](results/E12.4/20261225_0541), [log](logs/E12.4/E12.4_20261225_0541.log) |
| [E12.5](experiments/E12.5) | [`E12_5_intervals.py`](experiments/E12.5/E12_5_intervals.py) | test reads every 12 to 500 inferences against the checksum column, at equal numbers of conversions and otherwise; faults that stay and errors that last 1 to 200 inferences; a checksum formed in digital | `20261225_0742`: [tables](results/E12.5/20261225_0742), [log](logs/E12.5/E12.5_20261225_0742.log) |
| [E12.6](experiments/E12.6) | [`E12_6_schedule.py`](experiments/E12.6/E12_6_schedule.py) | the comparison of E12.5 with the best rule for the checksum column, test reads spread over their interval, noise in every conversion, limits set for noise and age, up to 10^6 t0 | `20261225_0833`: [tables](results/E12.6/20261225_0833), [log](logs/E12.6/E12.6_20261225_0833.log) |
| [E12.7](experiments/E12.7) | [`E12_7_law_width.py`](experiments/E12.7/E12_7_law_width.py) | time and verifications until a fault is found, for the band with the width from the variance law, at the full and at half the share, against the test reads; whole images without a fault | `20261225_1731`: [tables](results/E12.7/20261225_1731), [log](logs/E12.7/E12.7_20261225_1731.log) |
| [E12.8](experiments/E12.8) | [`E12_8_median_time.py`](experiments/E12.8/E12_8_median_time.py) | median time and number of verifications until a fault is found, beside the verifications without a fault, for a constant tolerance, the band and test reads, with the limits of t0 and at equal shares | `20261227_0122`: [tables](results/E12.8/20261227_0122), [log](logs/E12.8/E12.8_20261227_0122.log) |
| [E12.9](experiments/E12.9) | [`E12_9_more_arrays.py`](experiments/E12.9/E12_9_more_arrays.py) | time and verifications until a fault is found, and errors that last 1 to 200 inferences, on 976 arrays; whole images without a fault on 549; also with limits at a quarter of the share and with the width from the median | `20261229_0220`: [tables](results/E12.9/20261229_0220), [log](logs/E12.9/E12.9_20261229_0220.log) |
| [E12.10](experiments/E12.10) | [`E12_10_fixed_width.py`](experiments/E12.10/E12_10_fixed_width.py) | what the moving width gives beside the moving centre: a width that stays at that of t0 around the renewed centre, with the same limits and with as many reports, and test reads at a quarter of their share, until a fault is found, both networks | `20261230_1555`: [tables](results/E12.10/20261230_1555), [log](logs/E12.10/E12.10_20261230_1555.log) |
| [E12.11](experiments/E12.11) | [`E12_11_whole_images.py`](experiments/E12.11/E12_11_whole_images.py) | whole images without a fault: healthy groups reported, verified and declared faulty, the ResNet-18 at 10^6 t0 and the transformer at four ages | `20261230_2225`: [tables](results/E12.11/20261230_2225), [log](logs/E12.11/E12.11_20261230_2225.log) |
| [E13](experiments/E13) | [`E13_correlated_deviations.py`](experiments/E13/E13_correlated_deviations.py) | device deviations shared by a row, a column or the whole array (programming deviation or drift exponent, shared fraction 0.1 to 0.5): the covariance term that the variance law of E2 leaves out, against simulated arrays, and the band's false-alarm rate with the law that ignores the term and with the law that includes it, on the provisional and the measured model | `20261220_1907`: [tables](results/E13/20261220_1907), [log](logs/E13/E13_20261220_1907.log) |
| [E13.1](experiments/E13.1) | [`E13_1_probe_correlated.py`](experiments/E13.1/E13_1_probe_correlated.py) | the probe-corrected rules under E13's shared deviations when the shared fraction is not known: scale over the age from the law for independent devices, or measured on 256 test inputs; false-alarm rate and window power | `20261224_0303`: [tables](results/E13.1/20261224_0303), [log](logs/E13.1/E13.1_20261224_0303.log) |
| [E14](experiments/E14) | [`E14_workload.py`](experiments/E14/E14_workload.py) | the band on 70 blocks of a ResNet-18 trained on CIFAR-10 (conventionally, and retrained with forward noise and per-layer clipping), with the network's own activations as inputs; E11's rho(t) against rho(t) from the block's own weights; faults of one group per block and faults in every tile, against the accuracy cost of the device noise | `20261221_0007`: [tables](results/E14/20261221_0007), [log](logs/E14/E14_20261221_0007.log) |
| [E14.1](experiments/E14.1) | [`E14_1_probe_rules.py`](experiments/E14.1/E14_1_probe_rules.py) | the residual corrected by a probe input, checked by the band and by a CUSUM, on 560 arrays of the retrained network (E14's blocks, eight device draws each) with 8-bit data and 10-bit checksum columns and activations in their order of arrival; open bit lines and stuck ADC bits, detection against the accuracy cost of the same faults in every tile and one at a time | `20261224_0223`: [tables](results/E14.1/20261224_0223), [log](logs/E14.1/E14.1_20261224_0223.log) |
| [E14.2](experiments/E14.2) | [`E14_2_faults.py`](experiments/E14.2/E14_2_faults.py) | 34 fault classes of data and checksum columns, converters and rows with the rule of E15.1: found in use, found by comparing a renewal of the probe with the one before, and after a renewal that took place with the fault; accuracy with one fault in every tile | `20261224_1521`: [tables](results/E14.2/20261224_1521), [log](logs/E14.2/E14.2_20261224_1521.log) |
| [E14.3](experiments/E14.3) | [`E14_3_costly_faults.py`](experiments/E14.3/E14_3_costly_faults.py) | detection of the 630 single faults whose accuracy loss E14.1 measured, with the rule of E15.1 against a constant tolerance, weighted by their loss; rates of false reports per stage of the network and per image, and the products of their verification | `20261224_1620`: [tables](results/E14.3/20261224_1620), [log](logs/E14.3/E14.3_20261224_1620.log) |
| [E14.4](experiments/E14.4) | [`E14_4_costly_faults.py`](experiments/E14.4/E14_4_costly_faults.py) | the 630 faults of E14.3 with the check of E17 in the running network: detection weighted by the accuracy loss, one pair of limits against limits per stage | `20261225_0110`: [tables](results/E14.4/20261225_0110), [log](logs/E14.4/E14.4_20261225_0110.log) |
| [E14.5](experiments/E14.5) | [`E14_5_renewals.py`](experiments/E14.5/E14_5_renewals.py) | faults that grow over 1, 4 or 12 renewals and renewals after a temperature change: comparison with the renewal before, with that of t0 and with the stored weights | `20261225_0300`: [tables](results/E14.5/20261225_0300), [log](logs/E14.5/E14.5_20261225_0300.log) |
| [E14.6](experiments/E14.6) | [`E14_6_row_reads.py`](experiments/E14.6/E14_6_row_reads.py) | one read of every row at a renewal compared with the stored weights: E14.2's faults and further bits of an input register, with and without noise of the conversions, against the comparison of the test inferences | `20261225_0726`: [tables](results/E14.6/20261225_0726), [log](logs/E14.6/E14.6_20261225_0726.log) |
| [E14.7](experiments/E14.7) | [`E14_7_accuracy_cost.py`](experiments/E14.7/E14_7_accuracy_cost.py) | accuracy lost to one fault in the running network of E17.2 at 10^4 t0: 4392 faults of a column and 732 of a row; which of the faults that cost more than one point a constant tolerance and the band report, and what the faults without a report cost | `20261226_1658`: [tables](results/E14.7/20261226_1658), [log](logs/E14.7/E14.7_20261226_1658.log) |
| [E14.8](experiments/E14.8) | [`E14_8_same_devices.py`](experiments/E14.8/E14_8_same_devices.py) | the faults of E14.7 with the check on the devices of the chip itself, every fault on further images: which faults cost more than one point, which of them a constant tolerance and the band report, and the largest loss among the faults that the band mostly misses | `20261227_0020`: [tables](results/E14.8/20261227_0020), [log](logs/E14.8/E14.8_20261227_0020.log) |
| [E14.9](experiments/E14.9) | [`E14_9_transient_cost.py`](experiments/E14.9/E14_9_transient_cost.py) | accuracy lost when one bit of a data converter is inverted for 1, 10 or 100 inputs of a tile, or for a whole image, in the running network | `20261228_2123`: [tables](results/E14.9/20261228_2123), [log](logs/E14.9/E14.9_20261228_2123.log) |
| [E14.10](experiments/E14.10) | [`E14_10_smaller_shares.py`](experiments/E14.10/E14_10_smaller_shares.py) | which of the faults that cost accuracy the band and a constant tolerance report with limits at the full, half and quarter share and at equal shares, on 976 arrays of the ResNet-18 and in the transformer; faults of a row on 549 arrays | `20261229_0444`: [tables](results/E14.10/20261229_0444), [log](logs/E14.10/E14.10_20261229_0444.log) |
| [E14.11](experiments/E14.11) | [`E14_11_other_ages.py`](experiments/E14.11/E14_11_other_ages.py) | the 409 faults that cost more than one point of accuracy at 10^4 t0 in the two networks: what they cost at t0 and at 10^6 t0, and the share of them that the band reports at four ages | `20261230_0242`: [tables](results/E14.11/20261230_0242), [log](logs/E14.11/E14.11_20261230_0242.log) |
| [E14.12](experiments/E14.12) | [`E14_12_first_and_last.py`](experiments/E14.12/E14_12_first_and_last.py) | faults in the first and the last matrix of both networks: accuracy lost, reported by the band, by the comparison with known products and by row reads | `20261230_2304`: [tables](results/E14.12/20261230_2304), [log](logs/E14.12/E14.12_20261230_2304.log) |
| [E14.13](experiments/E14.13) | [`E14_13_few_and_fixed.py`](experiments/E14.13/E14_13_few_and_fixed.py) | the 409 faults that cost accuracy with widths from 32 test inferences, with a law that takes its inputs from these alone, and with a width that stays at that of t0 around the moving centre, at the same limits and at equal rates | `20261230_2132`: [tables](results/E14.13/20261230_2132), [log](logs/E14.13/E14.13_20261230_2132.log) |
| [E15](experiments/E15) | [`E15_rule_design.py`](experiments/E15/E15_rule_design.py) | what the check should subtract from the residual (nothing, one probe, four probes, an offset learned from normal inferences, a checksum formed in digital), how it should follow the spread (constant, measured at the renewal, device model) and how it should decide (band, CUSUM, sums of a window), with limits from development arrays only, on tiles, images and a network that no earlier experiment used | `20261224_1304`: [tables](results/E15/20261224_1304), [log](logs/E15/E15_20261224_1304.log) |
| [E15.1](experiments/E15.1) | [`E15_1_group_spread.py`](experiments/E15.1/E15_1_group_spread.py) | E15's rule with the spread of the statistic measured per group instead of for the whole array, on tiles, device draws and images that E15 did not use | `20261224_1428`: [tables](results/E15.1/20261224_1428), [log](logs/E15.1/E15.1_20261224_1428.log) |
| [E16](experiments/E16) | [`E16_nonideal.py`](experiments/E16/E16_nonideal.py) | the rule of E15.1 with its limits on arrays and converters that depart from those of the limits: two other device models, cells that did not converge, shared deviations, read noise with other correlations, gain errors, compression and offsets of the converters, temperature changes of 5 to 20 K, and all together | `20261224_1448`: [tables](results/E16/20261224_1448), [log](logs/E16/E16_20261224_1448.log) |
| [E16.1](experiments/E16.1) | [`E16_1_departures.py`](experiments/E16.1/E16_1_departures.py) | the departures of E16 with the check and the limits per stage of E17, and changed images in use: darker, brighter, noisy, one image all the time | `20261225_0206`: [tables](results/E16.1/20261225_0206), [log](logs/E16.1/E16.1_20261225_0206.log) |
| [E16.2](experiments/E16.2) | [`E16_2_conversion.py`](experiments/E16.2/E16_2_conversion.py) | noise of every conversion, half of the read noise new in each inference, line resistance of the columns, an 8-bit checksum converter and moved offsets with one or 16 reads of the zero input, with the check and the limits of E17 | `20261225_0711`: [tables](results/E16.2/20261225_0711), [log](logs/E16.2/E16.2_20261225_0711.log) |
| [E16.3](experiments/E16.3) | [`E16_3_computed_width.py`](experiments/E16.3/E16_3_computed_width.py) | the departures of E16.1 and E16.2 with the width of the band from the variance law in place of the one measured at every renewal, and with the law of the device in use | `20261225_1625`: [tables](results/E16.3/20261225_1625), [log](logs/E16.3/E16.3_20261225_1625.log) |
| [E16.4](experiments/E16.4) | [`E16_4_read_noise.py`](experiments/E16.4/E16_4_read_noise.py) | none, half or all of the read noise new in every input, with the limits and the variance law unchanged | `20261225_1722`: [tables](results/E16.4/20261225_1722), [log](logs/E16.4/E16.4_20261225_1722.log) |
| [E16.5](experiments/E16.5) | [`E16_5_more_arrays.py`](experiments/E16.5/E16_5_more_arrays.py) | under which of 31 departures of arrays, converters, temperature and images the band keeps 1 % at every age: 549 arrays, limits at the full, half and quarter share, the width from the law, the median and the measured spread, a constant tolerance, and law and limits of the changed devices | `20261227_1700`: [tables](results/E16.5/20261227_1700), [log](logs/E16.5/E16.5_20261227_1700.log) |
| [E16.6](experiments/E16.6) | [`E16_6_late_drift.py`](experiments/E16.6/E16_6_late_drift.py) | drift that leaves the fitted power law after the first day, in both networks: it stops, it is half as fast again, or every device gets a new exponent, with the limits and the law of the fitted devices | `20270102_1918`: [tables](results/E16.6/20270102_1918), [log](logs/E16.6/E16.6_20270102_1918.log) |
| [E17](experiments/E17) | [`E17_running_network.py`](experiments/E17/E17_running_network.py) | the check in the running network: tile inputs from the drifting chip, layer gains from a probe read, limits per stage of the network, test inferences right after the probe, and errors of a single inference | `20261224_2358`: [tables](results/E17/20261224_2358), [log](logs/E17/E17_20261224_2358.log) |
| [E17.1](experiments/E17.1) | [`E17_1_window.py`](experiments/E17.1/E17_1_window.py) | the window of the decision with the check of E17: ten windows of 100 inferences, one of 1000, or both, at the same share of healthy groups reported | `20261225_0409`: [tables](results/E17.1/20261225_0409), [log](logs/E17.1/E17.1_20261225_0409.log) |
| [E17.2](experiments/E17.2) | [`E17_2_band_width.py`](experiments/E17.2/E17_2_band_width.py) | centre and width of the tolerance band in the running network, on eight new chips: centre at zero or at a probe, width of t0, from the variance law or measured at the last renewal | `20261225_1413`: [tables](results/E17.2/20261225_1413), [log](logs/E17.2/E17.2_20261225_1413.log) |
| [E17.3](experiments/E17.3) | [`E17_3_fault_before_renewal.py`](experiments/E17.3/E17_3_fault_before_renewal.py) | the 34 fault classes present before the last renewal of the band or after it, with the width from the variance law and with the width measured at the renewal; reports of the groups without a fault one by one | `20261225_1442`: [tables](results/E17.3/20261225_1442), [log](logs/E17.3/E17.3_20261225_1442.log) |
| [E17.4](experiments/E17.4) | [`E17_4_online_width.py`](experiments/E17.4/E17_4_online_width.py) | exact equality, a constant tolerance and widths estimated in use against the band, on the arrays of E17.2; what each rule still reports of a fault that stays | `20261225_1518`: [tables](results/E17.4/20261225_1518), [log](logs/E17.4/E17.4_20261225_1518.log) |
| [E17.5](experiments/E17.5) | [`E17_5_terms.py`](experiments/E17.5/E17_5_terms.py) | the terms of the variance law with a probe on modelled arrays of the 61 tiles, and the product that the law leaves out | `20261225_1629`: [tables](results/E17.5/20261225_1629), [log](logs/E17.5/E17.5_20261225_1629.log) |
| [E17.6](experiments/E17.6) | [`E17_6_more_chips.py`](experiments/E17.6/E17_6_more_chips.py) | the rules of E17.2 on eight more chips, 976 arrays with those of E17.2, and with limits at half the share of the healthy windows | `20261225_1704`: [tables](results/E17.6/20261225_1704), [log](logs/E17.6/E17.6_20261225_1704.log) |
| [E17.7](experiments/E17.7) | [`E17_7_tile_median.py`](experiments/E17.7/E17_7_tile_median.py) | the width of the band from the median over the groups of a tile, without a device model, against the variance law: healthy groups, faults present at a renewal, changed arrays and temperatures | `20261225_1816`: [tables](results/E17.7/20261225_1816), [log](logs/E17.7/E17.7_20261225_1816.log) |
| [E17.8](experiments/E17.8) | [`E17_8_shared_converter.py`](experiments/E17.8/E17_8_shared_converter.py) | a converter shared by many columns fails, so that the fault reaches every group of a tile: the width of the band from the variance law, from the median over the groups with and without a cap, and from other chips, and the comparison of the median with the law at a renewal | `20261227_1406`: [tables](results/E17.8/20261227_1406), [log](logs/E17.8/E17.8_20261227_1406.log) |
| [E17.9](experiments/E17.9) | [`E17_9_more_arrays.py`](experiments/E17.9/E17_9_more_arrays.py) | the comparisons of E14.6, E16.4, E17, E17.3, E17.4, E17.7 and E17.8 on 976 arrays instead of 488, their claims on all chips and on the new ones alone, and the comparison at a renewal under the conditions of E16.5 | `20261229_0121`: [tables](results/E17.9/20261229_0121), [log](logs/E17.9/E17.9_20261229_0121.log) |
| [E17.10](experiments/E17.10) | [`E17_10_renewal_interval.py`](experiments/E17.10/E17_10_renewal_interval.py) | the band renewed at every doubling of the age, every fourfold, tenfold or hundredfold, or never after t0: false reports, detection, and the accuracy of the network that takes its layer factors from the same renewals | `20261228_2354`: [tables](results/E17.10/20261228_2354), [log](logs/E17.10/E17.10_20261228_2354.log) |
| [E17.11](experiments/E17.11) | [`E17_11_limits_from_few_chips.py`](experiments/E17.11/E17_11_limits_from_few_chips.py) | limits set on 1, 2, 4 or 8 development chips, every choice of them, in both networks: false reports and detection on other chips | `20261228_2137`: [tables](results/E17.11/20261228_2137), [log](logs/E17.11/E17.11_20261228_2137.log) |
| [E17.12](experiments/E17.12) | [`E17_12_group_size.py`](experiments/E17.12/E17_12_group_size.py) | 8, 16 or 32 data columns per checksum column in the running network, with limits and widths set for each size: false reports and detection, also at the same number of reports per tile | `20261229_0103`: [tables](results/E17.12/20261229_0103), [log](logs/E17.12/E17.12_20261229_0103.log) |
| [E17.13](experiments/E17.13) | [`E17_13_quarter_share.py`](experiments/E17.13/E17_13_quarter_share.py) | limits at a quarter of the share, from the records of both networks: false reports per group, tile and image and how they spread over the groups, the 34 fault classes after and before a renewal, and shared converters on 976 arrays | `20261229_2102`: [tables](results/E17.13/20261229_2102), [log](logs/E17.13/E17.13_20261229_2102.log) |
| [E17.14](experiments/E17.14) | [`E17_14_between_renewals.py`](experiments/E17.14/E17_14_between_renewals.py) | the band between two renewals in the two networks: false reports and detection just after a renewal, in the middle of the interval and just before the next one, at 21 ages, with the width held or following the age | `20261230_1102`: [tables](results/E17.14/20261230_1102), [log](logs/E17.14/E17.14_20261230_1102.log) |
| [E17.15](experiments/E17.15) | [`E17_15_test_inferences.py`](experiments/E17.15/E17_15_test_inferences.py) | how many test inferences the width of the band needs at t0 and at a renewal (8 to 256), faults that are present at a renewal or since t0, and a check of the test inferences against their products with the stored weights, in both networks | `20261230_0054`: [tables](results/E17.15/20261230_0054), [log](logs/E17.15/E17.15_20261230_0054.log) |
| [E17.16](experiments/E17.16) | [`E17_16_partial_tiles.py`](experiments/E17.16/E17_16_partial_tiles.py) | false reports and detection on tiles that a matrix does not fill (all seven of the ResNet-18, 96 of the transformer) with the limits of the full tiles, and the rate of both networks with all their tiles | `20261230_0129`: [tables](results/E17.16/20261230_0129), [log](logs/E17.16/E17.16_20261230_0129.log) |
| [E17.17](experiments/E17.17) | [`E17_17_whole_setting.py`](experiments/E17.17/E17_17_whole_setting.py) | the recommended setting as a whole, fixed beforehand, on new chips and images and every shape of tile: 32 test inferences, limits at a quarter, moving centre and width, comparison with known products, just after a renewal, in the middle and at the end of the interval, both networks | `20261230_2024`: [tables](results/E17.17/20261230_2024), [log](logs/E17.17/E17.17_20261230_2024.log) |
| [E17.18](experiments/E17.18) | [`E17_18_shared_check.py`](experiments/E17.18/E17_18_shared_check.py) | a converter that serves many columns, there at a renewal or since t0: the comparison of the test inferences with their products over the median of the tile, over a size kept from t0 and over a computed one, and the band with both widths, both networks | `20261230_2002`: [tables](results/E17.18/20261230_2002), [log](logs/E17.18/E17.18_20261230_2002.log) |
| [E17.19](experiments/E17.19) | [`E17_19_checksum_scale.py`](experiments/E17.19/E17_19_checksum_scale.py) | the scale of the checksum column: one to four times the mean of its columns, with the clipped values, the range of its converter, false reports and faults of both kinds of column, both networks | `20261230_2108`: [tables](results/E17.19/20261230_2108), [log](logs/E17.19/E17.19_20261230_2108.log) |
| [E17.20](experiments/E17.20) | [`E17_20_renewal_reads.py`](experiments/E17.20/E17_20_renewal_reads.py) | the reads of a renewal, single rows and 32 test inferences, against 34 fault classes and bit 6 of an input in both networks, with ideal converters and with noise of one step and 1, 4 or 16 reads of every row; the band against all classes in the transformer | `20270102_1728`: [tables](results/E17.20/20270102_1728), [log](logs/E17.20/E17.20_20270102_1728.log) |
| [E17.21](experiments/E17.21) | [`E17_21_first_and_last.py`](experiments/E17.21/E17_21_first_and_last.py) | healthy windows reported in the first and the last matrix of both networks on 512 to 576 arrays each, at three ages, with the width from the law, from the median and with a constant one | `20270102_1752`: [tables](results/E17.21/20270102_1752), [log](logs/E17.21/E17.21_20270102_1752.log) |
| [E18](experiments/E18) | [`E18_second_network.py`](experiments/E18/E18_second_network.py) | the check in a second network, a vision transformer on CIFAR-100 whose inputs have both signs: false reports and detection of the band, of a constant width and of three factors for the probe at four ages, and the limits of the ResNet-18 on its windows | `20261228_0318`: [tables](results/E18/20261228_0318), [log](logs/E18/E18_20261228_0318.log) |
| [E18.1](experiments/E18.1) | [`E18_1_fault_cost.py`](experiments/E18.1/E18_1_fault_cost.py) | what one fault costs in the vision transformer: accuracy lost to 6048 single faults on eight chips, those with more than one point measured on 2000 further images, and the share of them that the band, a constant width and the median report | `20261228_0551`: [tables](results/E18.1/20261228_0551), [log](logs/E18.1/E18.1_20261228_0551.log) |
| [E18.2](experiments/E18.2) | [`E18_2_input_signs.py`](experiments/E18.2/E18_2_input_signs.py) | the inputs of the ResNet-18 with random signs, those of the transformer without their signs or with the positive ones only, and inputs and stored values of the two networks exchanged: which way a constant width fails, and when an open data line is found | `20261228_0516`: [tables](results/E18.2/20261228_0516), [log](logs/E18.2/E18.2_20261228_0516.log) |
| [E18.3](experiments/E18.3) | [`E18_3_two_steps.py`](experiments/E18.3/E18_3_two_steps.py) | inputs with both signs applied in two steps, the positive and the negative parts one after the other: the check of the first step, of either, and of their difference, against one step | `20261228_2053`: [tables](results/E18.3/20261228_2053), [log](logs/E18.3/E18.3_20261228_2053.log) |
| [E18.4](experiments/E18.4) | [`E18_4_renewal_interval.py`](experiments/E18.4/E18_4_renewal_interval.py) | the renewal intervals of E17.10 in the transformer: false reports, detection and accuracy | `20261229_0357`: [tables](results/E18.4/20261229_0357), [log](logs/E18.4/E18.4_20261229_0357.log) |
| [E18.5](experiments/E18.5) | [`E18_5_row_faults.py`](experiments/E18.5/E18_5_row_faults.py) | faults of a row and of its input register in the transformer: accuracy lost, reports of the band, and reads of single rows with inputs of one and of both signs at a renewal, on 504 arrays | `20261229_2217`: [tables](results/E18.5/20261229_2217), [log](logs/E18.5/E18.5_20261229_2217.log) |
| [E18.6](experiments/E18.6) | [`E18_6_time_to_find.py`](experiments/E18.6/E18_6_time_to_find.py) | inferences and verifications until a fault is found in the transformer, with limits at the full share and at a quarter, verifications without a fault, and errors that last 1 to 200 inferences, on 672 arrays at four ages | `20261230_0035`: [tables](results/E18.6/20261230_0035), [log](logs/E18.6/E18.6_20261230_0035.log) |
| [E18.7](experiments/E18.7) | [`E18_7_departures.py`](experiments/E18.7/E18_7_departures.py) | changed devices, temperature, converters, lines and images in the second network, with the limits kept: which of 18 changes leave the false reports below 1 %, and what is still found | `20261230_2141`: [tables](results/E18.7/20261230_2141), [log](logs/E18.7/E18.7_20261230_2141.log) |

E6 synthesized `checker_top` without its `NSL` parameter, so
`synth/E6/out/checker_top_8_4.v` carries the RTL default of 16 band-evaluator
entries (t/t0 <= 1e4), whereas the verified design (`tb/E6/tb_checker_top.v`,
`E6Config.n_seg_log = 5`) has 32. E6.1 synthesizes `checker_top` with `NSL = 5`
through the same flow (790 cells, 7333.28 um2, 1953.7 GE), reproduces the E6
netlist as a control (736 cells, 6944.16 um2), and reports the worst setup slack
of both netlists with OpenSTA (3.028 ns at a 10 ns clock, typical corner, ideal
clock, no parasitics). The E6 code and record are left as they were run.

E1.1 and E3.1 reproduce E1 and E3 value for value on their arrays and seeds
(check R0 in `experiments/E1.1/E1_1_protocol.md` and `experiments/E3.1/E3_1_protocol.md`)
and replace their 20-array numbers, and E2.1 repeats E2 on the E1.1 record; each protocol was committed before its
formal run, and each run is checked by an independent script written from the
protocol alone (`experiments/<id>/independent/`; its output is saved as
`independent_check.txt` in the run directory, for E5.1 in two parts). Where such a script was
corrected after its first report, that report is kept as
`independent_check_first.txt`, and the protocol says what was wrong. The
results are summarised at the end of each protocol.

E8 reproduces the E4 rows bit for bit (gates G1, G2) and the E3 encoding-a band
rows (gate G4); its gate verdicts are in its log. E7 is a reserved number
(online parameter estimation) and has not been run.

The last column of the table names the formal run of each experiment.

## Reproducing

```bash
conda activate pcm_sim          # python 3.10, numpy 2.0
pip install -e .                # or add src/ to PYTHONPATH

python experiments/E1/E1_naive_checksum_failure.py
python experiments/E2/E2_residual_model_validation.py
python experiments/E3/E3_validity_domain_scan.py
python experiments/E4/E4_baseline_comparison.py
python experiments/E5/E5_fault_class_coverage.py
python experiments/E6/E6_checker_flow.py --eda auto
python experiments/E6.1/E6_1_synth_fix.py --eda auto
python experiments/E8/E8_published_baselines.py --e3 results/E3/20260830_0124 --e4 results/E4/20260830_0150
python experiments/E8.1/E8_1_transient.py --e8 results/E8/20261220_0231
python experiments/E8.2/E8_2_online_hw.py --e8 results/E8/20261220_0231
```

The header of each later script (E1.1, E2.1, E3.1 and on) gives its commands,
with `--smoke` for a short pipeline check where there is one. What a script
reads from earlier runs is in the release `run-records`, whose text says where
each archive unpacks: per-array records in `results/<id>/<run>/records/`, the
network weights and the test set of E14 to E17.21 in `data/E14/`, those of E18 to E18.7 in `data/E18/`
(the second also for E12.10, E12.11, E14.10 to E14.13, E16.6 and E17.13 to E17.21). A check reads the
tables and records of its run:

```bash
python experiments/E3.3/independent/e33_check.py --run results/E3.3/20261224_0328
```

The checks of the runs on the trained network from E14.1 on, of E6.5 to E6.9 and
of E12.1 to E12.11 also read the 8-bit input codes of a run
(`results/<id>/<run>/partial/*.npz`), which are in the release too: their own,
or those of E17 for the runs on its arrays (E6.7, E6.8, E12.3 to E12.8, E14.5,
E14.6, E16.2, E16.4, E17.5), of E17.2 for E17.3 and E17.4, and of E17 and E16.1 for E16.3,
which also reads the records of E16.1, E16.2 and E17.2. The check of E9.5 reads the records of E9 and its own `records/`, that of E10.2 only tables. The check of E16.5 reads the codes and
records of E17 and E17.2, the plans of E16.1 and E16.2, the table `references.csv` of E17.8 and its own `records/` and `partial/`; the script makes `partial/` again. The check of E16.4 also reads the
records of E17.2, that of E17.6 the records and codes of E17 and E17.2, that of E12.7 the
inputs that E12.4 kept, that of E12.8 the records of E17, E17.2 and E12.7, that of E17.7 only the records of the runs that it names, that of E14.7 its own
`partial/`, the records of E17, E17.2 and E17.3 and the tables of E17.7, that of E17.8 its own
`records/`, the records of E16.1 to E16.3, E17.2, E17.3 and E17.6, the codes of E17 and E17.2 and the tables of E17.7, and that of E14.8 its own
`partial/` and `records/`, `partial/` of E14.7, E17 and E17.2 and the records of E17, E17.2 and E17.3. The check of E18 reads its own `records/` and `partial/`. The input codes in `partial/`
(2.5 GB) are not in the release; the script writes them again within minutes. That of E18.2 reads
these codes, those of E17.2 and its own `records/`. That of E18.1 reads its own `partial/`,
the `records/` and `partial/` of E18 and `data/E18/`. The checks of E12.9, E14.9, E14.10, E17.9, E17.10
and E17.12 read their own `records/` or `partial/`, the codes and records of E17, E17.2 and E17.6, and those of the runs that
they extend: E12.9 those of E12.3 to E12.8, E14.9 `partial/` of E14.7, E14.10 those of E14.7, E14.8, E18 and E18.1, E17.9 those of E14.6, E16.4, E16.5, E17.3,
E17.4 and E17.8. That of E17.11 reads the records of E17, E17.2, E17.6 and E18; those of E18.3 and E18.4 read their own
`records/` and the codes and records of E18. The check of E6.9 reads its own `records/` and the codes and records of E17.2, E17.6 and E18,
that of E17.13 its own `records/`, the records of E17, E17.2, E17.6, E17.9 and E18 and the codes of E17.2 and E17.6, that of E9.6 only tables. Those of E17.14 and E17.15 read their own `records/`, the codes and records of E17, E17.2, E17.6 and E18, and
E17.15 the records of E17.9; that of E17.16 its own `records/`, the records of E17, E17.2, E17.6 and E18 and the design of E18. That of E14.11 reads its own `partial/` and `records/`,
`partial/` of E14.7, E14.8, E14.10 and E18.1, the records of E14.8 and E14.10 and the codes and records of E17, E17.2, E17.6 and E18. That of E18.5 reads its own `partial/` and `records/` and the records of E18, that of E18.6 its own
`records/`, and both the codes of E18. Those of E12.10, E12.11, E14.12, E14.13, E16.6, E17.17 to E17.21 and E18.7 read their own records and the codes and records of the runs that their `config.json` names.
The script of E17.9 joins its new arrays with the records of the earlier runs again when it is started with `--resume`. Codes
computed again can differ where an activation lies on a rounding limit, and the check then
reports differences.

E14.7 compiles one file, which E14.8 to E14.13 use too, and E18 another one, which E12.10, E12.11, E14.10 to E14.13, E16.6, E17.13 to E17.21 and E18.1 to E18.7 use; they need a C compiler (`cc`). E6, E6.1, E6.3, E6.5 to E6.9 and E8.2 also need Icarus Verilog, yosys and OpenSTA (E6.1:
yosys and OpenSTA; E6.8: Icarus Verilog; E8.2: Icarus Verilog and yosys, called directly). With yosys 0.33 the E6 netlist
`synth/E6/out/drift_checker_8_4_c1.v` is reproduced byte for byte. The liberty file
`sky130_fd_sc_hd__tt_025C_1v80.lib` is **not** included here; take it from the
open sky130 PDK and place it in `synth/`. On Windows these tools
were invoked through WSL2 (`--eda auto` resolves this).

## Notes on reproducibility

Seeds are fixed, so every reported number is bit-reproducible across
independent runs on the same platform. Across platforms the only observed
difference is last-bit rounding of `exp` and `log` in libm: `eps_curve.csv`
agrees to about `1.5e-8` absolute, everything else is byte identical.

The model shares no fitted parameter with the simulator. Comparisons in E2 are
zero-fit over 432 grid cells.
