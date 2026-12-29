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
- Pending.
