# E17.10 protocol: how often the band has to be renewed

Plan: `experiments/E17.10/E17_10_config.py`; code: `experiments/E17.10/E17_10_renewal_interval.py`; independent check: `experiments/E17.10/independent/e1710_check.py`. Network, chips, devices, draws, sites, windows and development arrays are those of E17.2 (chips 8 to 15) and E17.6 (chip 16).

## Why
- In the experiments with the network the last renewal is at half the age in use, which means one renewal at every doubling of the age: 20 up to 10^6 t0. E14.1 compared one probe read per decade with one per doubling, for an earlier rule and with inputs that did not follow the drift of the network. A user has to know what a longer interval costs, also in accuracy, since the factors of the layers that hold the accuracy come from the same probe reads.

## Definitions
- **Interval** r: the age in use is r times the age of the last renewal, which is the moment just before the next one is due. r = 2 (that of the other experiments), 4, 10 and 100, and `0`, no renewal after the one at t0. The last renewal is at max(t / r, 1) t0. `renewals_until_1e6`: ceil(ln 10^6 / ln r), and 0 for `0`. Every rate and accuracy is thus the one at the end of an interval, where it is worst, and not its mean. At 10^2 t0 the intervals 100 and `0` are the same case.
- **At a renewal** every layer takes one factor from the probe read, and every group takes the centre of its band and, for `median`, its width. Both stay until the next renewal. The inputs of a tile, at the renewal and in use, are those of the network with the factors of that renewal, so they differ between the intervals.
- **Read states** of an age: state 1 + 2i at the renewal and 2 + 2i in use (i the number of the age in E17.2), the same for all intervals. The draws of an array at an age are those of E17.2 for every interval, so the intervals differ in the devices only by the drift since the renewal. The positions of the 768 stored inputs (the last 256 are the test inferences) and of those in use are E17.2's (`SeedSequence([20261277, 4, chip, tile])` and `[20261277, 7, chip, tile]`).
- **Width** over that of t0: `law` (main), root of the variance law at the age in use for the 768 stored inputs, with the drift of the probe since that renewal, over its value at t0. `median`: median over the groups of the tile of the growth measured at the last renewal; it does not know how long ago that was. `t0`: 1.
- **Limits** per stage from the development arrays at t0 (E17, renewal at t0): `full`, 0.5 % of the healthy windows above each of the two limits; `quarter`, 0.125 %. `matched`: one factor per stage on the width, so that 1 % of the healthy windows are reported with the limits `full` at this width, interval and age (the limit of the running sum takes the factor, that of the sum of squares its square). In a replicate the factor is set again on the limits of the sample.
- `full_running_sum` and `full_squares` in `rates.csv`: the healthy windows that each of the two sums reports alone with the limits `full`. A centre that has become old shifts every inference of a window the same way and shows in the first, a width that is too small in the second.
- **Windows, faults and averages** as in E17.2: 80 windows of 100 inferences, 13 faults, `nine` the mean over nine of them, new after the renewal; faults weighted by the tiles of their layer, healthy windows by the group checks per image of the stages.
- `accuracy.csv`: images in use classified right (500 per chip, mean, lowest and highest chip), without a fault.
- **Kept**: records of every tile, predictions of every chip, and the input codes of chip 8 at 10^4 t0 (`partial/codes_8.npz`, `store_<age>_<interval>_<tile>` and `use_…`, over 255). The other input codes (2.8 GB) are deleted at the end of the run.
- **Intervals of the estimates**: percentile, 1000 replicates of the tiles within every stage with the limits set again (`SeedSequence([20261365, 11, 0])` for the development tiles, `[20261365, 11, 1]`).

## Primary claims (`law`, 10^4 t0; Holm over the eight)
- P1 to P4: healthy windows reported over the network with the limits `full`, interval 4, 10, 100 and none after t0, each minus interval 2.
- P5 to P8: `nine`, `matched`, the same differences.

## Checks
- R0: with interval 2 the input codes equal those of E17.2 and E17.6, and where they do the windows equal their records; the factor of the law equals theirs. R2: tile 0 computed again, every record equal. R3: the independent check computes the inputs of some tiles with a network of its own for a long interval, rebuilds arrays and the law, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.1, 10^4 t0: one probe read per decade in place of one per doubling added 0.07 points to the false reports of its rule.
- Smoke run (chip 8, 10^4 t0, intervals 2 and 100): healthy windows reported with `law` 1.8 % and 3.8 % with the limits `full`, 0.6 % and 1.8 % with `quarter`; `nine` at 1 % of the healthy windows 0.67 and 0.48; accuracy 0.898 and 0.788.

## Record
- Formal run `20261228_2354` (frozen at commit 352eb69), 3761 s. Outputs in `results/E17.10/20261228_2354/`, log `logs/E17.10/E17.10_20261228_2354.log`. The smoke run of the code and its check passed. `pairs.csv` was added after the run (`E17_10_pairs.py`): paired differences at every age with the limits and replicates of the run, and the differences in accuracy with the 500 images drawn anew.
- R0: with interval 2 the chips 8 to 15 have the input codes of E17.2, and their windows equal its records exactly. On chip 16, 3.3 % of the codes differ from those stored in E17.6: those were made on another code path of the matrix library, which sums in another order (computed again at t0 on that path outside this run, all codes are equal). 19 of its 183 records are equal, the median relative difference of its healthy windows is 0.5 %, and the factor of the law differs by at most 1.3e-3. R2 PASS, R4 PASS.
- R3 (`e1710_check.py`): PASS. Its first pass (`independent_check_first.txt`) compared chip 16 with the codes stored in E17.6 to the last digit and reported that difference; the comparison for this chip (6 tiles) is now one of size, like those with inputs that the check computes itself. No record and no table changed.

| P (`law`, 10^4 t0) | minus interval 2 | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 healthy windows, `full`, interval 4 | −0.02 points | −0.10 to 0.07 | 0.70 |
| P2 interval 10 | +0.15 points | −0.05 to 0.38 | 0.27 |
| P3 interval 100 | +2.09 points | 1.22 to 3.13 | 0.016 |
| P4 none after t0 | +10.91 points | 8.51 to 13.46 | 0.016 |
| P5 nine faults, `matched`, interval 4 | −0.010 | −0.015 to −0.003 | 0.016 |
| P6 interval 10 | −0.043 | −0.060 to −0.025 | 0.016 |
| P7 interval 100 | −0.188 | −0.214 to −0.150 | 0.016 |
| P8 none after t0 | −0.399 | −0.424 to −0.359 | 0.016 |

| `law`, 10^2 / 10^4 / 10^6 t0 | interval 2 | 4 | 10 | 100 | none after t0 |
|---|---|---|---|---|---|
| Renewals up to 10^6 t0 | 20 | 10 | 6 | 3 | 0 |
| Accuracy | 0.921 / 0.900 / 0.866 | 0.919 / 0.901 / 0.865 | 0.901 / 0.892 / 0.860 | 0.717 / 0.778 / 0.782 | 0.717 / 0.201 / 0.164 |
| Healthy windows, `full` (%) | 1.16 / 1.43 / 1.61 | 1.35 / 1.41 / 1.50 | 1.85 / 1.58 / 1.48 | 5.25 / 3.52 / 2.40 | 5.25 / 12.33 / 15.74 |
| Healthy windows, `quarter` (%) | 0.35 / 0.43 / 0.55 | 0.42 / 0.43 / 0.52 | 0.67 / 0.53 / 0.53 | 2.90 / 1.77 / 1.11 | 2.90 / 8.62 / 11.72 |
| Nine faults, `matched` | 0.646 / 0.644 / 0.618 | 0.624 / 0.634 / 0.616 | 0.570 / 0.601 / 0.605 | 0.411 / 0.456 / 0.502 | 0.411 / 0.246 / 0.205 |

| Alone, 10^4 t0, `law`, `full` (%) | interval 2 | 4 | 10 | 100 | none after t0 |
|---|---|---|---|---|---|
| Running sum | 0.76 | 0.85 | 1.13 | 3.30 | 12.32 |
| Sum of squares | 1.14 | 1.05 | 0.99 | 1.30 | 4.08 |

- **Half the renewals cost little.** With interval 4 (10 renewals up to 10^6 t0 in place of 20) the false reports with `full` do not change measurably at 10^4 t0; they are 0.19 points higher at 10^2 t0 (0.06 to 0.29) and 0.11 lower at 10^6 t0 (0.04 to 0.18). `nine` falls by 0.022, 0.010 and 0.002 at the three ages. The accuracy changes by -0.2, +0.1 and -0.1 points, each within 0.9 points.
- **One renewal per decade is still usable with limits at a quarter of the share**: 0.67 % of the healthy windows at most over the network (1.07 % in the last stage at 10^2 t0), against 1.85 % with `full`. `nine` at 1 % is 0.57, 0.60 and 0.61 at the three ages in place of 0.65, 0.64 and 0.62. The network loses 2.0 points of accuracy at 10^2 t0 (0.5 to 3.5); 0.7 and 0.6 points at 10^4 and 10^6 t0 are not told from zero.
- **With one renewal in two decades both fail**: the accuracy is 8 to 20 points lower than with interval 2, 1.1 to 2.9 % of the healthy windows are reported with `quarter`, and `nine` is 0.41 to 0.50. Without any renewal after t0 the accuracy at 10^4 t0 is 0.20. The layers take their factors from the same probe read as the band, so in this design the renewals that the network needs are there for the band as well. A network that is kept accurate by other means was not simulated; for such a network the rows of interval 100 are the price of the band.
- What an old renewal spoils is the centre: at 10^4 t0 the running sum alone goes from 0.8 to 3.3 % between the intervals 2 and 100, the sum of squares stays between 1.0 and 1.3 %. The excess sits mostly in the last stage (8.8 % at interval 100, 10^4 t0, `full`).
- For detection the width hardly matters: `median` and `law` differ by less than 0.01 in `nine` at 1 % at every interval up to 100 and every age. For the false reports it does at 10^2 t0, where `median` reports less: 1.27 against 1.85 % at interval 10 and 3.82 against 5.25 % at interval 100 (`full`). From 10^4 t0 on the two are within 0.15 points at these intervals.
- Limits: every value is the one at the end of an interval. That this is the worst moment is assumed; the mean over an interval was not computed. No interval between 10 and 100 was run. The intervals are ratios of ages; the change of a real chip between renewals can also come from temperature, which E16.4 and E16.5 treat.
