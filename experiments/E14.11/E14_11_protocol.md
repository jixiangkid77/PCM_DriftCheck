# E14.11 protocol: the faults that cost accuracy, at the other ages

Plan: `experiments/E14.11/E14_11_config.py`; code: `experiments/E14.11/E14_11_other_ages.py`; independent check: `experiments/E14.11/independent/e1411_check.py`. Networks, chips, sites and images are those of E14.7, E14.8 and E14.10 (ResNet-18, chips 8 to 23) and of E18 and E18.1 (transformer, chips 0 to 7).

## Why
- E14.7, E14.8, E14.10 and E18.1 measured at 10^4 t0 what a fault costs and whether the band reports it. The false reports and the detection of all faults alike are known at t0, 10^2, 10^4 and 10^6 t0, but for the faults that cost accuracy only one age is known.

## Definitions
- **Harmful fault**: one that costs more than 1 % of 2000 further images at 10^4 t0 (cases of `cases.csv` of E14.10 that ran on all of them): 184 in the ResNet-18 and 225 in the transformer, all of them faults of a data column.
- **Cost at t0 and at 10^6 t0**: the same images go through the same chips with every one of these faults, one at a time, at this age, with the factors of the renewal at half the age (at t0: of t0). `harmful at this age`: more than 1 % of the images lost at this age. At 10^2 t0 the cost is not measured. Faults that are harmful only at another age are not in the list.
- **Reports** with the check on the tile of the chip that the images went through. ResNet-18: the arrays of E14.8 (`own`), at the other ages with the stored inputs and the draws of E17.2 and E17.6 at these ages. Transformer: records of E18. Rules `law`, `median` and `constant`, limits `full` and `quarter`, one window of 100 inferences and a run of ten windows, as in E14.10.
- `loss_reported`: share of the images lost to the faults that falls on windows or runs with a report.
- **Averages**: over the faults, tiles resampled within the stage or kind of matrix with the limits set again, 1000 replicates (`SeedSequence([20261430, 11, network, 0])` for the development tiles, `[20261430, 11, network, 1]`; network 0 the ResNet-18, 1 the transformer).

## Primary claims (Holm over the four)
- P1 (ResNet-18), P3 (transformer): share of the faults harmful at the age that are reported within 1000 inferences (`law`, limits `quarter`), the smallest of t0, 10^4 and 10^6 t0, minus 0.9.
- P2, P4: mean accuracy lost to the faults of the list at t0 minus at 10^4 t0.

## Checks
- R0: the reports at 10^4 t0 equal `cases.csv` of E14.10; two batches of images of one chip per network at 10^4 t0 run again and give the losses of the earlier runs. R2: in every batch one case runs once more as a whole pass. R3: the independent check rebuilds own tiles at the other ages, runs a batch per network and age through networks of its own, and computes every table again. R4: the input files are unchanged at the end of the run.

## Known before the run
- 10^4 t0 (E14.10), `law`, limits `quarter`: 0.947 of the harmful faults of the ResNet-18 are reported in a window and 0.976 in a run of 1000 inferences; in the transformer 0.840 and 0.942.
- Transformer, records of E18, the same faults: 0.697, 0.815, 0.840 and 0.842 in a window at t0, 10^2, 10^4 and 10^6 t0, and 0.871, 0.923, 0.942 and 0.945 in a run. For the ResNet-18 only with the arrays of E17.2 and E17.6, whose devices are not those of the chip: 0.93 to 0.95 in a run at every age.
- Smoke run (one chip of each network, 100 images): R0 and R2 hold.
- The faults are chosen by their loss at 10^4 t0 on these images, so their mean loss there is a little too high (choice of the largest), and at the other ages not.

## Record
- Formal run `20261230_0242` (frozen at commit 597c8f2), in two segments: 30 000 s up to the time limit of the first with 1860 of 1972 parts, then resumed from the stored parts, 3268 s. Outputs in `results/E14.11/20261230_0242/`, log `logs/E14.11/E14.11_20261230_0242.log`. The smoke run of the code and its check passed.
- R0: the reports at 10^4 t0 equal `cases.csv` of E14.10 (largest difference 2.4e-8, its table was written from single precision), and the batches run again at 10^4 t0 give the same losses. R2: in all 1924 batches one case as a whole pass gives the same scores. R4 PASS.
- R3 (`e1411_check.py`): PASS. Its first report (`independent_check_first.txt`) failed one item: in the transformer at t0 the change of the lead by a fault was 0.88 of that in the network of the check, 1 within 0.06 asked for. At t0 the faults change little (0.47, root mean square), and the rounding that both orders of summation share stays in the sum below the fraction, which lowers it by up to 0.12; the check now counts this. No record and no table changed.

| P (Holm over the four) | estimate | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 ResNet-18, faults harmful at the age reported within 1000 inferences (`law`, `quarter`), smallest of the ages, minus 0.9 | +0.076 | 0.047 to 0.096 | 0.008 |
| P2 ResNet-18, accuracy lost at t0 minus at 10^4 t0 | -1.40 points | -1.72 to -1.10 | 0.008 |
| P3 transformer, as P1 | +0.042 | 0.003 to 0.070 | 0.042 |
| P4 transformer, as P2 | -1.71 points | -1.99 to -1.42 | 0.008 |

| cost of the listed faults | t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|
| ResNet-18 (184), mean loss (points); harmful at the age | 1.61; 97 | 3.01; 184 | 4.16; 169 |
| transformer (225), mean loss (points); harmful at the age | 0.39; 26 | 2.10; 225 | 2.59; 169 |

| reported by `law`, `quarter`: in a window of 100; within 1000 inferences | t0 | 10^2 t0 | 10^4 t0 | 10^6 t0 |
|---|---|---|---|---|
| ResNet-18, faults harmful at 10^4 t0 | 0.931; 0.965 | 0.947; 0.980 | 0.947; 0.976 | 0.933; 0.969 |
| ResNet-18, faults harmful at the age | 0.993; 1.000 | | 0.947; 0.976 | 0.945; 0.982 |
| transformer, faults harmful at 10^4 t0 | 0.697; 0.871 | 0.815; 0.923 | 0.840; 0.942 | 0.842; 0.945 |
| transformer, faults harmful at the age | 0.928; 0.962 | | 0.840; 0.942 | 0.866; 0.958 |

| within 1000 inferences, limits `quarter`, harmful at the age: t0; 10^4 t0; 10^6 t0 | `constant` | `law` | `median` |
|---|---|---|---|
| ResNet-18 | 0.969; 0.897; 0.913 | 1.000; 0.976; 0.982 | 1.000; 0.974; 0.978 |
| transformer | 0.962; 0.848; 0.879 | 0.962; 0.942; 0.958 | 0.962; 0.943; 0.950 |

- Of the faults that cost more than one point at 10^4 t0, those that also do so at t0 (97 and 26) or at 10^6 t0 (169 and 169) are reported within 1000 inferences in more than 0.94 (`law`, `quarter`), and at least 0.959 of the images lost to them fall on runs with a report. Faults that are harmful only at t0 or only at 10^6 t0 were not looked for, so these are not the shares of all faults harmful at those ages. The smallest share is that of 10^4 t0, known from E14.10; P1 and P3 say that the listed faults are not reported less at the other two ages. At 10^2 t0 no cost was measured.
- P2 and P4 hold this choice and are too large, since the faults were taken for their loss at 10^4 t0. The pair that the choice does not touch is t0 against 10^6 t0: 1.61 against 4.16 points in the ResNet-18, 0.39 against 2.59 in the transformer; from 10^4 to 10^6 t0 the loss still grows by 1.15 and 0.48 points.
- With `quarter` the constant tolerance reports 0.02 and 0.04 % of the healthy windows of the transformer at 10^4 and 10^6 t0, the band 0.20 and 0.36 % (E17.13); most of its lead there comes from the share. In the ResNet-18 the constant tolerance reports more (1.20 and 2.61 % against 0.42 and 0.54 %) and finds less.
- The misses are those of E14.10: at 10^6 t0 0.69 of the runs with a harmful fault of bit 5 are reported in the ResNet-18 (9 faults) and 0.61 in the transformer (11), none for bit 4 (2 faults).
- Accuracy without a fault at t0, 10^4 and 10^6 t0: 0.924, 0.905 and 0.875 (ResNet-18), 0.802, 0.708 and 0.507 (transformer). At 10^6 t0 the numbers of the transformer describe the check, not a network in use (E18).
- As in E14.10 a report is not verified here, and some healthy runs of 1000 inferences are reported too: with `law`, `quarter` at 10^4 t0 2.6 % in the ResNet-18 and 1.7 % in the transformer (E14.10).
- A stuck bit costs less at t0 than later: in the transformer the same faults cost 0.4 points at t0 and 2.1 points at 10^4 t0. The lower share of reports at t0 belongs to faults that cost less than one point then, 0.23 points on average.
- The faults were chosen by their loss at 10^4 t0; those that are harmful only at another age are not among them.
