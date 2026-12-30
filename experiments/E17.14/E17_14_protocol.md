# E17.14 protocol: the band between two renewals

Plan: `experiments/E17.14/E17_14_config.py`; code: `experiments/E17.14/E17_14_between_renewals.py`; independent check: `experiments/E17.14/independent/e1714_check.py`. Networks, chips, devices, draws, sites, inputs and development arrays are those of E17.2 and E17.6 (ResNet-18, chips 8 to 16) and E18 (transformer, chips 0 to 5).

## Why
- In E17.2, E17.6 and E18 the last renewal lies at half the age in use, so every rate is the one just before the next renewal, at 10^2, 10^4 and 10^6 t0. E17.10 calls this moment the worst of an interval. Its pairs at 10^6 t0 say otherwise: with one renewal per factor of four fewer healthy windows are reported than with one per doubling (-0.11 points, -0.18 to -0.04), so the rate can fall within an interval. The rate just after a renewal, in the middle of an interval, and at ages between the decades has not been measured.
- The experiments took the factor of the law for the age in use. A checker that sets its limits at a renewal and holds them until the next one has one factor for the whole interval.

## Definitions
- **Renewals** at 1, 50, 5 x 10^3 and 5 x 10^5 t0 (those of the earlier experiments, in the order of their read states) and at 5, 5 x 10^2 and 5 x 10^4 t0. The next renewal comes at twice this age.
- **Positions**: age in use 1.0, 1.5 and 2.0 times the age of the last renewal: just after it, in the middle, just before the next one. 21 ages from t0 to 10^6 t0. The mean over an interval has the weights 0.25, 0.5, 0.25.
- **Read states**: 1 + 2i at the i-th renewal and 2 + 2i in use, the same at the three positions, so within an interval only the drift differs. For the first four renewals the draws of an array are those of the earlier experiments; a new renewal goes on with i = 4, 5, 6. Factors of the layers, centre of the band and the measured widths come from the renewal.
- **Width** over that of t0: `law_held` (main), the variance law for the end of the interval, set at the renewal; `law`, the law at the age in use, as before; `median`, the median growth of the groups of the tile at the renewal. All with the stored inputs of the renewal. The drift and noise of the probe since the renewal is drawn for every position with the draws of the earlier laws.
- **Limits** from the development arrays at t0, per stage or kind of matrix: `full`, 0.5 % of the healthy windows above each of the two limits; `quarter`, 0.125 %; `matched`, one factor per stage so that 1 % of the healthy windows of this age are reported with the limits `full`.
- **Rates, faults and averages** as in E17.10 and E18.4: 80 windows of 100 inferences per array, 13 faults that appear after the renewal, `nine` the mean of the open data line and the converter bits 4 to 7.
- `kept.csv`: largest rate over the 21 ages, with the largest taken in every replicate; the verdict of every age (`kept`: upper end of the interval at most 1 %; `exceeded`: lower end above 1 %); the largest mean over an interval.
- **Intervals of the estimates**: percentile, 1000 replicates of the tiles within every stage with the limits set again (`SeedSequence([20261420, 11, 0])` for the development tiles, `[20261420, 11, 1]` for the tiles in use; the transformer with its own two streams of the same seed).

## Primary claims (`law_held`; Holm over the six)
- P1 (ResNet-18), P2 (transformer): largest rate of healthy windows over the 21 ages with the limits `quarter`, minus 1 %.
- P3, P4: healthy windows with the limits `full`, just after a renewal minus just before the next one, mean of the renewals at 5 x 10^3, 5 x 10^4 and 5 x 10^5 t0.
- P5, P6: `nine`, `matched`, the same difference.

## Checks
- R0: at the end of the intervals of 50, 5 x 10^3 and 5 x 10^5 t0 and at t0 the windows and the factor of the law equal the records of E17.2 and E18; on chip 16 the inputs were stored on another code path of the matrix library (E17.10), so there the number of equal records is given. R2: one chip and renewal of the transformer computed again. R3: the independent check rebuilds arrays, laws and tables, and runs one chip per network through a network of its own at two ages that no earlier experiment has. R4: the input files are unchanged at the end of the run.

## Known before the run
- E17.10, 10^6 t0, `law`: interval 4 minus interval 2 as above; at 10^4 t0 -0.02 points. A trial on the transformer (chips 0 to 7, `law`, limits `quarter`, 10^6 t0): 0.35 % of the healthy windows just after the renewal and 0.33 % at the end of the interval.
- Rates at the end of the intervals with the limits `quarter` (E17.13): ResNet-18 0.26 to 0.54 %, transformer 0.14 to 0.36 %.
- Smoke run (one chip and eight tiles per network, renewals at 1, 5 x 10^3 and 5 x 10^4 t0): the code runs, R0 and R2 hold; its rates say nothing about the network.

## Record
- Formal run `20261230_1102` (frozen at commit ce2fa8b), one segment, 8799 s: 15 chips and seven renewals, 105 parts, each at three ages. Outputs in `results/E17.14/20261230_1102/`, log `logs/E17.14/E17.14_20261230_1102.log`. The smoke run of the code and its check passed.
- R0: the windows at t0 and at the end of the intervals of 50, 5 x 10^3 and 5 x 10^5 t0 equal the records of E17.2 and E18; on chip 16 217 of 2196 records differ from those of E17.6, the factor of the law by at most 1.3 x 10^-3 (other code path, see Checks). R2: every record of the repeated chip equal. R4 PASS.
- R3 (`e1714_check.py`): PASS.

| P (Holm over the six) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, largest rate of healthy windows over the 21 ages (`quarter`) minus 1 % | -0.40 points | -0.58 to -0.07 | 0.088 |
| P2 transformer, as P1 | -0.66 points | -0.77 to -0.37 | 0.012 |
| P3 ResNet-18, healthy windows (`full`), just after a renewal minus just before the next one | +0.13 points | +0.08 to +0.20 | 0.012 |
| P4 transformer, as P3 | +0.03 points | -0.01 to +0.10 | 0.32 |
| P5 ResNet-18, `nine` (`matched`), as P3 | +0.002 | -0.002 to +0.005 | 0.44 |
| P6 transformer, as P5 | -0.002 | -0.004 to 0.000 | 0.23 |

Just after the renewal / in the middle / just before the next one, `law_held`, limits `quarter`:

| last renewal | healthy windows, ResNet-18 (%) | transformer (%) | `nine`, ResNet-18 | transformer |
|---|---|---|---|---|
| 1 t0 | 0.34 / 0.27 / 0.24 | 0.22 / 0.16 / 0.13 | 0.551 / 0.544 / 0.540 | 0.248 / 0.243 / 0.240 |
| 5 t0 | 0.32 / 0.29 / 0.28 | 0.23 / 0.17 / 0.14 | 0.572 / 0.567 / 0.563 | 0.274 / 0.270 / 0.268 |
| 50 t0 | 0.39 / 0.37 / 0.35 | 0.23 / 0.19 / 0.17 | 0.588 / 0.583 / 0.579 | 0.306 / 0.303 / 0.301 |
| 500 t0 | 0.43 / 0.40 / 0.40 | 0.22 / 0.19 / 0.18 | 0.594 / 0.590 / 0.587 | 0.329 / 0.326 / 0.325 |
| 5 x 10^3 t0 | 0.46 / 0.44 / 0.43 | 0.23 / 0.21 / 0.21 | 0.593 / 0.590 / 0.588 | 0.344 / 0.342 / 0.340 |
| 5 x 10^4 t0 | 0.47 / 0.44 / 0.43 | 0.27 / 0.26 / 0.26 | 0.589 / 0.586 / 0.584 | 0.356 / 0.354 / 0.353 |
| 5 x 10^5 t0 | 0.60 / 0.57 / 0.55 | 0.33 / 0.33 / 0.34 | 0.589 / 0.586 / 0.584 | 0.366 / 0.364 / 0.362 |

| largest rate over the 21 ages (95 % interval), % | `law_held` | `law` | `median` |
|---|---|---|---|
| ResNet-18, `quarter` | 0.60 (0.42 to 0.93) | 0.60 (0.41 to 0.93) | 0.55 (0.39 to 0.82) |
| ResNet-18, `full` | 1.77 (1.35 to 2.43) | 1.75 (1.32 to 2.42) | 1.62 (1.27 to 2.19) |
| transformer, `quarter` | 0.34 (0.23 to 0.63) | 0.34 (0.22 to 0.63) | 0.32 (0.21 to 0.59) |
| transformer, `full` | 1.37 (1.01 to 2.05) | 1.37 (1.01 to 2.04) | 1.27 (0.97 to 1.92) |

- In the ResNet-18 the end of the interval, where the earlier experiments read, is not the age with most false reports: with a held width the rate is highest just after the renewal at all seven renewals, by 0.03 to 0.09 points with `quarter` (0.10 to 0.40 with `full`). In the transformer this holds up to 5 x 10^3 t0 (0.09 falling to 0.03 points); from 5 x 10^4 t0 on the interval includes zero, and at 5 x 10^5 t0 the rate rises within the interval, so the largest rate of its 21 ages is the one at 10^6 t0 (with `law` 0.31 to 0.34 %).
- Part of this is the choice of the width: `law_held` keeps the width of the end of the interval, the narrowest. Up to 500 t0 most or all of the excess comes from it; with `law` the difference is -0.03 to +0.01 points in the ResNet-18 and +0.01 to +0.02 in the transformer.
- With the limits `quarter` the rate of the network is below 1 % at all 21 ages with each of the three widths. For the ResNet-18 the interval of the largest rate ends below 1 %, but the test does not hold after the correction for six claims. The 1 % is that of the network: the third stage of the ResNet-18 has 0.95 % (0.48 to 1.64) just after the renewal at 5 x 10^5 t0, `qkv` 0.51 % (0.21 to 1.11).
- At equal rate of healthy windows `nine` just after a renewal and just before the next one differs by at most 0.003 in the ResNet-18, single faults by up to 0.04. In the transformer it grows within the interval while the array is young (0.020 at t0, 0.005 at 5 x 10^3 t0) and no longer at 5 x 10^5 t0.
- The width can be set once at the renewal: held or following the age, the largest rates agree to 0.02 points. At single ages the held width reports more, up to 0.10 points with `quarter` and 0.39 with `full` (ResNet-18, t0).
- The transformer loses accuracy within every interval (0.770 to 0.734, 0.706 to 0.647 and 0.595 to 0.531 from the renewals at 5 x 10^3, 5 x 10^4 and 5 x 10^5 t0 on), so the accuracies of E18 and E18.4 are the lowest of their intervals.
- Limits: one renewal per doubling of the age, nine of the 16 and six of the 8 chips. For longer intervals the course within the interval was not run.
