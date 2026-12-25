# E10.1 protocol: the detection bound of E10 for an observer who holds one probe

Plan: `experiments/E10.1/E10_1_config.py`; code: `experiments/E10.1/E10_1_probe_bound.py`; independent check: `experiments/E10.1/independent/e101_check.py`. Device models, arrays, row statistics and the Gaussian form of the bound are those of E10.

## Why
- The bound of E10 covers rules without data from before the fault. The rule of E15 to E17 holds one such value per group, the residual of a probe input read at the last renewal, so that bound does not cover it as it stands.

## Definitions
- **Observer**: knows the stored weights, the device statistics and every row defect D_i(t) after the fault, and holds P = sum_k p_k D_k(t1) from before it, with the probe input p uniform on [0, 1), one per array.
- **What the probe tells about row i**: with the other rows known at t, P leaves p_i D_i(t1) plus a remainder of variance N_i = sum over k != i of p_k^2 (s_k^2(t1) - c_k^2 / s_k^2(t)), where s_k^2 is the variance of a row defect given the weights and c_k its covariance between t1 and t. The variance of D_i(t) falls by the share (p_i c_i)^2 / (p_i^2 s_i^2(t1) + N_i) / s_i^2(t).
- **d_min**: as in E10 (one data device, Gaussian row law, known row, alpha = 1 %, 90 %), averaged over every row and group of the 50 arrays; without a probe, with the probe, and with every row known at t1.
- **Age of the probe**: t1 = 0.5 t, the oldest between renewals at doublings of the age, and 0.9 t.
- **Read noise** at t1 and t, as in E10: independent draws (`0`, the setting of E12 to E17, where every renewal and every use is a read state of its own), correlated as a random walk (`F`), identical (`1`).
- **Models**: the four measured cases of E10, every t of E10 after t0.

## Checks
- R3: the independent check computes the device moments on another quadrature, repeats every row of the table, and compares the share of the variance that the probe removes with sampled devices. R4: every number in this Record traces to the table.

## Known before the run
- Trial on 4 arrays, hermes1 at 10^4 t0: d_min 2.29 without a probe; with one at half the age 2.26 (independent reads), 1.68 (random walk), 1.40 (identical).

## Record
