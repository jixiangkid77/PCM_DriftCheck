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
- Pending.
