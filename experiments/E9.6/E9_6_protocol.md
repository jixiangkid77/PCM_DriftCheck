# E9.6 protocol: the device models beside measured values from other work

Plan: `experiments/E9.6/E9_6_config.py`; code: `experiments/E9.6/E9_6_measured_values.py`; independent check: `experiments/E9.6/independent/e96_check.py`. Device models of E9 (`src/pcm_drift/devices.py`).

## Why
- The three models of E9 are published fits to measurements. How their programming spread and drift compare with values that others measured on other chips has not been tabulated.

## Definitions
- **Models**: `hermes1` (the main model), `hermes2`, `pcmlike`. Targets relative to the largest conductance: 0, 0.1 ... 1, and 0.05, 1/6, 1/3, 1/2, 2/3. 400 000 devices per model and target, programmed, with a drift exponent of their own, first read at t0 of the model (200, 300 and 20 s after programming).
- `levels.csv`: standard deviation after programming (uS; % of the largest conductance; % of the target), mean and standard deviation of the drift exponent and their ratio, and for 1, 14 and 24 h after the first read and for 10^2, 10^4 and 10^6 t0 the decrease of the mean conductance without read noise and the spread over the devices of one read with read noise (% of the mean).
- **Measured values** (`comparison.csv`), as the sources state them:
  - V. Joshi et al., Nat. Commun. 11, 2473, 2020, doi 10.1038/s41467-020-16108-9: 10 000 devices at each of 11 levels from 0 to 25 uS; standard deviation of the programmed conductance 0.94 uS in the median over the levels (3.8 % of 25 uS), below 1.2 uS (4.8 %) at every level; drift exponent 0.06 on average.
  - S. R. Nandakumar et al., J. Appl. Phys. 124, 152135, 2018, doi 10.1063/1.5042408: 10 000 devices; mean drift exponent 0.04, falling with the conductance.
  - A. Antolini et al., Materials 14, 1624, 2021, doi 10.3390/ma14071624: 512 cells at each of four levels in a 90 nm technology; spread after programming 5.08, 5.17, 3.16 and 2.42 % at 1/6, 1/3, 1/2 and 2/3; after 14 h a decrease of at most 15 % and a spread below 14 %.
- For the models the mean exponent and the standard deviations are taken over the 11 levels (assumed equally spaced), the two values after 14 h as the largest of the four levels. No test, no gate: the table is descriptive.

## Checks
- R2: first level computed again. R3: the independent check computes every column of `levels.csv` by quadrature from the formulas of the models, written out anew, and `comparison.csv` from `levels.csv`. R4: the input files are unchanged at the end of the run.

## Known before the run
- Pipeline check with 20 000 devices per level: mean exponent 0.055 to 0.057 in the three models; spread after programming at the four levels 14 to 28 % of the target in `hermes1`; decrease after 14 h 30 to 33 %.

## Record
- Formal run `20261229_2044` (frozen at commit 22566b2), 10 s. Outputs in `results/E9.6/20261229_2044/`, log `logs/E9.6/E9.6_20261229_2044.log`. The pipeline check of the code and its check passed.
- R2 PASS. R4 PASS. R3 (`e96_check.py`): PASS after one amendment. The check took the read as normal, while a read of the models ends at zero (`src/pcm_drift/devices.py`). This matters for `pcmlike` at the target 0 only, where the relative read noise reaches about 1; its first report, `independent_check_first.txt`, has the six spreads after a read of this level and nothing else. The run is unchanged.

| quantity | measured | `hermes1` (main model) | `hermes2` | `pcmlike` |
|---|---|---|---|---|
| Joshi 2020: standard deviation after programming, median over 11 levels (% of the largest conductance) | 3.8 | 8.4 | 4.6 | 3.8 |
| largest over the levels | below 4.8 | 9.7 | 5.3 | 4.3 |
| mean drift exponent | 0.06 | 0.057 | 0.057 | 0.055 |
| Nandakumar 2018: mean drift exponent | 0.04 | 0.057 | 0.057 | 0.055 |
| Antolini 2021: spread after programming at 1/6; 1/3; 1/2; 2/3 (% of the target) | 5.1; 5.2; 3.2; 2.4 | 28.3; 20.8; 16.7; 13.8 | 21.4; 14.1; 9.6; 6.7 | 13.4; 9.4; 7.6; 6.3 |
| largest decrease of the mean after 14 h (%) | at most 15 | 31.8 | 30.1 | 33.0 |
| largest spread after 14 h (% of the mean) | below 14 | 32.0 | 24.2 | 23.5 |

- **Drift exponent.** The mean over the levels, 0.055 to 0.057, lies between the two measured means. It falls with the conductance, as Nandakumar et al. report: in `hermes1` from 0.070 at 1/6 to 0.017 at the largest conductance, in `pcmlike` only up to 0.2, constant above. The spread of the exponent is 0.19 to 0.35 of its mean from the target 0.05 on (`hermes1`).
- **Spread and loss.** The main model programs less exactly than either chip, by a factor of 2.2 against Joshi et al. and of 4 to 6 against Antolini et al., and in 14 h it loses more than twice the largest share that the latter saw. `pcmlike` was fitted to devices of the same kind as those of Joshi et al. and agrees with them (3.8 and 3.8 %), which is no independent support.
- **What this says.** The devices of the simulations are not better than those that others measured: larger spread and at least as much drift. It does not say that the residuals of a real array follow the law. The cells of Antolini et al. are of another alloy and were programmed by a procedure of their own. The time from programming to their first read may differ from t0, and their definition of the spread is taken over as stated.
- The measured values cover at most about a day. 10^6 t0 (6.3 years in `hermes1`) is an extrapolation of the fitted power law in every model.
