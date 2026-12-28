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
