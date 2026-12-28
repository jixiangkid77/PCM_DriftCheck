# E17.11 protocol: how many programmed chips are needed to set the limits

Plan: `experiments/E17.11/E17_11_config.py`; code: `experiments/E17.11/E17_11_limits_from_few_chips.py`; independent check: `experiments/E17.11/independent/e1711_check.py`. All windows are read from the records of E17, E17.2, E17.6 and E18. Nothing is simulated.

## Why
- The two limits of the band are set once at t0 on development arrays, which are 70 tiles on eight chips in the ResNet-18 (E17) and 84 tiles on eight chips in the transformer (E18). Someone who builds such a system asks how many chips have to be programmed and measured for that, and how much the limits depend on the chips that happen to be measured.

## Definitions
- **Choices**: every choice of 1, 2, 4 and 8 of the eight development chips (8, 28, 70 and 1), with all development tiles. The limits of a stage (ResNet-18) or of a kind of matrix (transformer) are the smallest values that at most the given share of the healthy windows of the chosen arrays at t0 exceed: share `full` 0.5 %, `half` 0.25 %, `quarter` 0.125 % for each of the two window sums.
- **Evaluation** on other chips: ResNet-18, chips 8 to 23 (976 arrays); transformer, its 672 arrays on the chips 0 to 7 (its development chips are others). Ages 1, 10^2, 10^4 and 10^6 t0, renewal at half the age, centre at the last probe read, width `law` or `median`.
- **Reported without a fault** over the network: tiles alike within a stage or kind, these weighted by their group checks per image. **Nine faults** (E17.2): mean over the nine, tiles weighted by the tiles of their layer in the ResNet-18 and by the full tiles of their matrix in the transformer, as in E17.6 and E18.
- `choices.csv`: every choice. `summary.csv`: mean, lowest and highest value over the choices of one size, and the share of the choices that report more than 1 % of the healthy windows. The choices of one size share chips, so the range shows the scatter between chips and is no confidence interval. For eight chips there is one choice, and the scatter between sets of eight is not known.

## Primary claims
- None. The tables describe the scatter over all choices.

## Checks
- R0: with all eight chips and the width of the law the rates and the nine faults equal the tables of E17.6 and E18. R3: the independent check computes every row of both tables again from the records. R4: the input files are unchanged at the end of the run. There is no draw.

## Known before the run
- The rows for eight chips, which are tables of E17.6 and E18. The smoke run computes only these.

## Record
- Formal run `20261228_2137` (frozen at commit 4822ab0), 72 s. Outputs in `results/E17.11/20261228_2137/`, log `logs/E17.11/E17.11_20261228_2137.log`. The smoke run of the code and its check passed.
- R0 PASS (rates and nine faults with eight chips against E17.6 and E18, largest difference 1.1e-16). R4 PASS. R3 (`e1711_check.py`): every row of both tables, PASS.

| largest over the four ages of the healthy windows reported (%): mean over the choices (highest choice) | 1 chip | 2 chips | 4 chips | 8 chips |
|---|---|---|---|---|
| ResNet-18, `law`, `full` | 1.79 (2.14) | 1.66 (1.97) | 1.62 (1.78) | 1.62 |
| ResNet-18, `law`, `half` | 1.08 (1.25) | 0.99 (1.13) | 0.95 (1.04) | 0.93 |
| ResNet-18, `law`, `quarter` | 0.69 (0.80) | 0.60 (0.70) | 0.55 (0.62) | 0.54 |
| ResNet-18, `median`, `quarter` | 0.65 (0.76) | 0.57 (0.67) | 0.52 (0.60) | 0.52 |
| transformer, `law`, `full` | 1.44 (1.64) | 1.40 (1.62) | 1.39 (1.53) | 1.38 |
| transformer, `law`, `half` | 0.78 (0.92) | 0.75 (0.91) | 0.73 (0.83) | 0.71 |
| transformer, `law`, `quarter` | 0.39 (0.46) | 0.38 (0.45) | 0.37 (0.43) | 0.36 |
| transformer, `median`, `quarter` | 0.38 (0.44) | 0.37 (0.44) | 0.35 (0.41) | 0.34 |

| nine faults, 10^4 t0, `law`: mean (lowest to highest choice) | 1 chip | 2 chips | 4 chips | 8 chips |
|---|---|---|---|---|
| ResNet-18, `full` | 0.662 (0.625 to 0.687) | 0.661 (0.640 to 0.677) | 0.660 (0.649 to 0.672) | 0.660 |
| ResNet-18, `quarter` | 0.600 (0.561 to 0.629) | 0.589 (0.548 to 0.621) | 0.582 (0.560 to 0.610) | 0.587 |
| transformer, `full` | 0.424 (0.412 to 0.437) | 0.423 (0.411 to 0.435) | 0.423 (0.414 to 0.433) | 0.423 |
| transformer, `quarter` | 0.344 (0.330 to 0.357) | 0.344 (0.333 to 0.359) | 0.343 (0.336 to 0.351) | 0.342 |

- **With limits at a quarter of the share the value stays below 1 % for every single chip**: at most 0.80 % in the ResNet-18 and 0.46 % in the transformer at every age. These are point values on the evaluated arrays. The intervals over tiles were not computed for the choices; with the width that they have in E16.5 and E18 the single chips of the ResNet-18 would be left open.
- With `half` four of the eight single chips exceed 1 % in the ResNet-18 at 10^6 t0 (mean 1.08 %, up to 1.25 %), nine of the 28 pairs and two of the 70 sets of four; eight chips give 0.93 %. In the transformer no choice exceeds it (up to 0.92 %). With `full` no number of chips keeps 1 % at every age, since the excess comes from the age and not from the limits.
- Limits from fewer chips are a little lower: with one chip and `quarter` 0.57 % of the healthy windows of the ResNet-18 are reported on average at 10^4 t0 against 0.42 % with eight, and `nine` is 0.600 against 0.587. With one chip `nine` scatters by 3 to 4 points either way. At t0 one chip already reports 0.37 against 0.26 %.
- One chip means 70 (ResNet-18) or 84 tiles (transformer) with 4000 inferences each at t0, all of one device model. That other chips come from the same process as the measured one is assumed.
