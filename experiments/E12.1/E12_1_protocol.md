# E12.1 protocol: verification after the alarms of the probe-corrected rules

Plan: `experiments/E12.1/E12_1_config.py`; code: `experiments/E12.1/E12_1_probe_verification.py`; independent check: `experiments/E12.1/independent/e121_check.py`. Arrays, activations, converters, probes, laws and thresholds are those of E14.1 run 20261224_0223 (its records; one read state per age, direct readout); nothing is calibrated again except the tolerance of the column check.

## Why
- E12 verified each alarm of the band by comparing the columns of the group with the stored weights. An open data column was found less often than by testing on a schedule, because the band seldom alarms for it. The probe-corrected rules alarm for such faults; whether they are then found depends on the verification.
- The probe itself is a verification that needs no stored weights: read again after an alarm, it is compared with its residual of half the age, for all groups of the tile at once.

## Definitions
- **Arrays**: E14.1's 70 blocks x 8 draws, 8000 evaluation inferences in order of arrival, t/t0 = 1, 10^2, 10^4, 10^6. Faults of one group per array at E14.1's sites, present after the last probe: the data line open, the data column open, a data device stuck, the checksum column open, a checksum device stuck, bit 7, 6, 5 or 4 of the ADC of one data column stuck at 0 or 1.
- **Alarms** (`source`): E14.1's `band`, `bandw_pm`, `comb_pm` (probe of the same age) and `comb_pm_half` (probe of half the age), with E14.1's limits per array.
- **Trigger**: `alarm`, every alarm of a group; `window`, k alarms of the group within its last 100 inferences, after which its count restarts; k from E14.1's calibration runs at t0 (at most 1 % of the fault-free runs of 100 inferences).
- **Verification** (`check`) of the group on the inference that triggers it:
  - `columns`: each of its 17 column outputs (codes of the converter times the step, times the drift compensation, the ratio of the summed target conductance to the summed read conductance of the fault-free array) against x . (g+ - g-) of the targets; the group fails if a column is off by more than the tolerance of its type: per block and age, the 1 - alpha_v / 17 quantile (alpha_v = 10^-3, method 'higher', exactly) of the error over E14.1's 16 further draws and the calibration inferences;
  - `probe`: both probes (constant and mean input) read again in the same read state; the group fails if either residual differs from that of half the age by more than 3.48 times the spread of this difference over the 16 further draws (alpha_v = 10^-3 for the two together under a normal law). At t0 the earlier probe is the same read, so a fault-free group never fails;
  - `both`: the two together; the group fails if either does.
- **Found**: the first triggered verification of the faulty group that fails, within the 8000 inferences. With the read state fixed, the probe check of a fault always gives the same answer; the fault is then found at the first trigger or not at all.
- **Cost**: triggers per 1000 inferences of a fault-free array; false confirmations per 10^6 inferences; added work in units of one inference of the tile: a column check is 17 x 128 multiplications against 128 x C of the tile, a probe check two reads of the tile, shared by all groups that trigger on the same inference.
- **Schedule** (reference): both probes read every 100, 1000 or 10000 inferences without waiting for an alarm; a fault is found at the next read or not at all.
- **Intervals**: BCa over the 70 blocks (2000 replicates, `SeedSequence([20261242, 11])`).

## Primary claims (t/t0 = 10^4; Holm over the five)
- P1: found within 8000 inferences, data line open: `comb_pm`, window, probe minus `band`, alarm, columns (E12's policy).
- P2: bit 6 stuck at 1: `comb_pm`, window, columns minus `band`, alarm, columns. P3: bit 5 stuck at 1: `comb_pm` minus `band`, both with the window trigger and the column check.
- P4: data line open after `comb_pm`, window: probe check minus column check.
- P5: triggers per 1000 inferences of a fault-free array: `comb_pm`, window minus `band`, alarm.

## Checks
- R0: (a) the alarms per window of every source, fault-free and with every fault, equal E14.1's records; (b) E12's alarm counts equal E11's records, with the counts under a fault divided by the 2000 inferences (E11 stores shares; the comparison in E12's log took them as counts and reported False).
- R2: draw 0 of the first block computed again inside the run, equal.
- R3: the independent check rebuilds tolerances, triggers, failures and first times of a subset of arrays, and every table value from the records.
- R4: every number in this Record traces to a table or the log.

## Known before the run
- E12, synthetic arrays, 10^6 t0: open data column found within 2000 inferences in 0.13 with the band and the column check, 0.26 to 0.34 on a schedule. E14.1's trials: the constant probe shows an open data line in 0.8 to 0.9 of the arrays, a stuck ADC bit much less often, because the bit is seldom active in the probe's codes. A trial on 8 arrays with another seed: with every alarm verified, about 60 to 90 verifications per 1000 inferences of an array at 10^4 t0, with the window trigger about 1; the column check found the stuck ADC bits, the probe check the open data line.

## Record
- Formal run `20261224_0608` (frozen at commit 997015a), 241 s. Outputs in `results/E12.1/20261224_0608/`, log `logs/E12.1/E12.1_20261224_0608.log`. The smoke run of the frozen code (`20261224_0539_smoke`) and its check passed.
- R0: (a) PASS; (b) PASS, 168 000 values, 0 differ. R2 PASS. R3 (`e121_check.py`): PASS. R4 PASS.
- Numbers at 10^4 t0 unless stated; found = within 8000 inferences.
- P1: -0.239 (-0.279 to -0.204), Holm 0.0025: with the probe check the open data line is found less often after the window trigger of `comb_pm` (0.712) than by verifying every alarm of the band against the stored weights (0.952). P4: the probe check finds it less often than the column check after the same trigger, -0.143 (-0.182 to -0.104), Holm 0.0025. The probe check cannot replace the stored weights: with the read state fixed it misses the same arrays every time, and it finds a stuck ADC bit in 0.01 to 0.75 of the arrays.
- P2 (bit 6 stuck at 1): -0.002 (-0.011 to 0.000), Holm 0.158: no difference shown. P3 (bit 5 stuck at 1): +0.230 (+0.186 to +0.279), Holm 0.0025 (0.991 against 0.761).
- P5: 2.0 verifications per 1000 inferences of a fault-free array instead of 154.3, -152.3 (-191.8 to -130.8), Holm 0.0025.
- Column check after the window trigger, `band` against `comb_pm` (`comb_pm_half`): data line open 0.588, 0.855 (0.830), median time 2698, 304 (340) inferences; bit 5 stuck at 1 0.761, 0.991 (0.962), 569, 74 (84); bit 6 stuck at 1 0.996, 0.998 (0.996), 25, 19 (19); checksum device stuck 0.936, 0.945 (0.943). At 10^6 t0 the open data line: 0.430, 0.679 (0.648).
- Verifications per 1000 inferences of a fault-free array with the window trigger at t0, 10^2, 10^4, 10^6 t0: `band` 1.2, 4.1, 9.4, 14.0; `comb_pm` 1.2, 1.6, 2.0, 2.5; `comb_pm_half` 1.2, 2.8, 2.8, 3.0. False confirmations with the column check at 10^4 t0, per 10^6 inferences: `band`, every alarm 2348; `comb_pm`, window 71.
- Added work of the column checks after the window trigger of `comb_pm`: 0.03 % of the inferences' own work at 10^4 t0; with the probe check 0.4 %.
- The same check confirms healthy groups. Within the 8000 inferences at 10^4 t0 it does so for 0.042 of them after the window trigger of `comb_pm` (0.048 `comb_pm_half`, 0.067 `band`) and for 0.443 when every alarm of the band is verified. After a window trigger of `comb_pm` 3.5 % of the checks of healthy groups fail instead of the 0.1 % of a check at a random inference, since the alarm and the column error come from the same devices and the same input. The found shares above contain these confirmations; a stuck data device (0.050 after the window trigger of `comb_pm`) is therefore not found.

## Added after the run: the same number of column checks at blind times
- Not among the claims. `E12_1_blind_tests.py` compares each policy with column checks at a fixed period and random phase that cost as many checks per fault-free group; the definition is in its header. Table `blind.csv`; `independent/e121_blind_check.py` walks through the schedule for 20 000 phases and recomputes the intervals: PASS.
- `comb_pm`, window (2.3 checks per group in 8000 inferences): data line open 0.855 against 0.368 at blind times (+0.487, +0.448 to +0.531); bit 5 stuck at 1 0.991 against 0.646 (+0.346, +0.324 to +0.367); bit 6 stuck at 1 0.998 against 0.635; checksum device stuck 0.945 against 0.116.
- `band`, window (10.6 checks): data line open 0.588 against 0.659 (-0.072, -0.121 to -0.020), bit 5 stuck at 1 0.761 against 0.934 (-0.174, -0.226 to -0.129): for these faults the alarms of the band say no more than the clock, as in E12. `band`, every alarm (174 checks): 0.952 against 0.927 for the open data line.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
