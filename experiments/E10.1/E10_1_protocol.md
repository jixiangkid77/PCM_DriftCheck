# E10.1 protocol: the detection bound of E10 for an observer who holds one probe

Plan: `experiments/E10.1/E10_1_config.py`; code: `experiments/E10.1/E10_1_probe_bound.py`; independent check: `experiments/E10.1/independent/e101_check.py`. Device models, arrays, row statistics and the Gaussian form of the bound are those of E10.

## Why
- The bound of E10 covers rules without data from before the fault. The rule of E15 to E17 holds one such value per group, the residual of a probe input read at the last renewal, so that bound does not cover it as it stands.

## Definitions
- **Observer**: knows the stored weights, the device statistics and every row defect D_i(t) after the fault, and holds P = sum_k p_k D_k(t1) from before it, with the probe input p uniform on [0, 1), one per array.
- **What the probe tells about row i**: with the other rows known at t, P leaves p_i D_i(t1) plus a remainder of variance N_i = sum over k != i of p_k^2 (s_k^2(t1) - c_k^2 / s_k^2(t)), where s_k^2 is the variance of a row defect given the weights and c_k its covariance between t1 and t. The variance of D_i(t) falls by the share (p_i c_i)^2 / (p_i^2 s_i^2(t1) + N_i) / s_i^2(t).
- **d_min**: as in E10 (one data device, Gaussian row law, known row, alpha = 1 %, 90 %), averaged over every row and group of the 50 arrays; without a probe, with the probe, and with every row known at t1.
- **Age of the probe**: t1 = 0.5 t, the oldest between renewals at doublings of the age, and 0.9 t.
- **Read noise** at t1 and t, as in E10: independent draws (`0`, the setting of E15 to E17, where every renewal and every use is a read state of its own), correlated as a random walk (`F`), identical (`1`).
- **Models**: the four measured cases of E10, every t of E10 after t0.

## Checks
- R3: the independent check computes the device moments on another quadrature, repeats every row of the table, and compares the share of the variance that the probe removes with sampled devices. R4: every number in this Record traces to the table.

## Known before the run
- Trial on 4 arrays, hermes1 at 10^4 t0: d_min 2.29 without a probe; with one at half the age 2.26 (independent reads), 1.68 (random walk), 1.40 (identical).

## Record
Formal run `20261225_0949` (150 rows). Independent check PASS: every row repeated with a largest relative difference of 1.4e-4; share of the variance that the probe removes 0.151, 0.141, 0.799, 0.891 on sampled devices against 0.149, 0.142, 0.798, 0.890.

**d_min of a data device, in units of the conductance range, hermes1** (`bound.csv`)

| t/t0 | none | probe at 0.5 t: independent, random walk, identical | probe at 0.9 t: independent, random walk, identical | every row known at 0.5 t, independent |
|---|---|---|---|---|
| 10^2 | 2.77 | 2.73, 2.10, 1.81 | 2.73, 1.52, 0.70 | 1.40 |
| 10^4 | 2.30 | 2.27, 1.70, 1.41 | 2.27, 1.22, 0.49 | 1.18 |
| 10^6 | 2.00 | 1.98, 1.44, 1.14 | 1.98, 1.03, 0.34 | 1.01 |

- **Independent read states**: the probe lowers d_min by 0.2 to 1.7 % over the four models and all ages; the smallest value is 1.47 (hermes2 at 10^6 t0). The bound of E10 then holds for a rule with one probe as well.
- **Correlated read states**: with read noise that accumulates as a random walk the probe is worth more the later it was read: 13 to 52 % lower over the table, 0.78 at the least (hermes2 at 10^6 t0, probe at 0.9 t). With identical read noise it falls to 0.24. For these settings the statement "no soft error within the range is found with 90 %" does not cover a rule with a probe.
- The observer of the bound knows every row after the fault and subtracts it from the old probe; the rule of E17 sees sums over the rows and does not.
