# E12 protocol: what an alarm costs, and how long a fault takes to be found

Plan: `experiments/E12_config.py`; code: `experiments/E12_verification.py`; independent check: `experiments/E12_independent/e12_check.py`. E11's main variant (`hermes1`, g_min 0.05, E9's arrays and streams), E11's laws and E11's calibrated theta0 (run 20261220_1107) are inputs and unchanged.

## Why
- A band controls how often a fault-free group alarms; what an alarm then costs, and how many inferences pass before a fault is found, depends on what follows the alarm. The detection probability per inference alone does not say that: a fault that alarms rarely can still be found quickly if the check that follows an alarm is sensitive, and a check run on a fixed schedule might do as well with the same budget.

## Definitions
- **Arrays**: E11's calibration arrays (E9 branch 31, the first 500) and evaluation arrays (E9 branch 41, the first 1000) of hermes1, 2000 inferences each, built and read with E11's draws in E11's order (one read state per time point; a new read for every inference); time points t/t0 = 10^0 ... 10^6.
- **Band**: E11's `band_direct`, theta0 of E11 (class plain, per read treatment) times E11's base factor; within E11's false-alarm criterion for both read treatments.
- **Faults**: E11's four faults of group 0 (checksum column open; data column 0 open; the positive device of row 0 in the checksum column, or in data column 0, stuck at the farther of g_min and 1), present at the time point evaluated.
- **Verification** of a group on an inference: each of its 16 data columns and its checksum column is compared with its golden value; the group fails if any column differs by more than the tolerance of its type. Column outputs are x . (G+ - G-) (per time point: the read state; per inference: the noise-free conductances plus the read noise of the column for that inference, from `SeedSequence([20261238, 3, branch, array])`), multiplied by the array's drift compensation, the ratio of the golden summed current to the measured summed current of all devices of the fault-free array (per time point: of the read state; per inference: of the noise-free conductances; the change of that current by a fault, at most one column of 128 devices among 34816, is not modeled). Golden values:
  - `weights`: the stored weights, x . (g+ - g-) of the programming targets, summed current of the targets;
  - `readback`: a readback of the programmed devices at t0 with its own read noise (`SeedSequence([20261238, 4, branch, array])`), x . (G+ - G-) of the readback, its summed current.
- **Tolerance**: per golden, read treatment, time point and column type (data, checksum), the 1 - alpha_v / 17 quantile (alpha_v = 10^-3; method 'higher', exactly) of |error| over every column of that type of the 500 calibration arrays and their 2000 inferences, fault-free. A fault-free group then fails verification with probability at most about alpha_v.
- **Policies** (per evaluation array, fault and time point):
  - alarm-then-verify: every alarm of a group is verified on the inference that alarmed; the fault is found at the first alarm of group 0 that fails verification. Verifications until then: alarms of every group up to that inference;
  - blind periodic testing with the same budget: group 0 is tested every round(1 / FPR) inferences, FPR the group rate of E11's band (fpr.csv), from a random phase (`SeedSequence([20261238, 8, array])`); the fault is found at the first test that fails. Verifications until then: tests of group 0 times 8 (one group per test in turn);
  - refresh as a change test: an alarm reprograms the array and group 0 is watched for k = 1, 10 or 100 inferences at t0; the fault is found when one of them alarms. Alarm rates after a refresh are counted on 2000 inferences of the array reprogrammed with new draws (`SeedSequence([20261238, 5, array])`) and new inputs (`SeedSequence([20261238, 6, array])`); the time to find a fault comes from a model of independent inferences per array with these rates (first alarm at the fault's age, then refreshes until a watch alarms; 400 draws per array, `SeedSequence([20261238, 7])`).
- **Metrics**: the per-inference alarm probability of group 0; the share of its alarms that fail verification; the share of arrays where the fault is found within the 2000 inferences, per policy, with BCa intervals over arrays (2000 replicates, `SeedSequence([20261238, 11])`); the median and 90th percentile of the time to find it and of the verifications until then, over the arrays where it is found; fault-free: the group rate, the share of fault-free groups and of fault-free alarms that fail verification, verifications per 1000 inferences per array (mean, median, 90th percentile, largest); refresh: the share of watches that confirm, false confirmations of a healthy group, the share found within 2000 inferences, the median and 90th percentile of the time (method 'higher', infinite where more than that share of draws never finds the fault), the median number of refreshes, and the refreshes per 1000 fault-free inferences (every alarm refreshes, so the fault-free verification budget).

## Primary claims (per-time read treatment, t/t0 = 10^6; two-sided p by inverting the BCa interval, Holm over the four)
- P1: share found within 2000 inferences, alarm-then-verify minus blind, checksum column open, golden `weights`.
- P2: the same, checksum device stuck, golden `weights`.
- P3: the same, data column open, golden `readback`.
- P4: share found within 2000 inferences under alarm-then-verify, data column open, golden `readback` minus golden `weights`.

## Checks
- R0: the fault-free alarm counts of every group, and the alarm counts of group 0 under every fault, of every evaluation array, time point and read treatment equal E11's records (`results/E11/20261220_1107/records/hermes1.npz`, keys `<read>__band_direct__cnt` and `<read>__band_direct__det_<fault>`).
- R1: fault-free alarms that fail verification at most a few alpha_v.
- R2: array 0 recomputed inside the run; alarm and verification counts equal.
- R3: the independent check (`E12_independent/e12_check.py`) rebuilds the tolerances, a subset of arrays (counts, first times, verifications until found), the refresh counts of a subset of arrays, every table value from the records, and the primary claims.
- R4: every number in this Record traces to a table or the log.

## Known before the freeze
- Smoke run (20 calibration and 30 evaluation arrays, 400 inferences): R2 identical. With the stored weights as golden, the data-column tolerance (2.5 at t0, 5.9 at 10^6 t0, in conductance units of the column output) is above the median magnitude of a data column output (1.9): the programming error of 128 devices dominates the column error, so a single device or an open data column often passes verification against the weights; against a readback it does not. With the readback golden, blind testing found an open data column more often than alarm-then-verify at early ages (0.90 against 0.40 at t0), because the band rarely alarms for it while the verification itself is sensitive.
