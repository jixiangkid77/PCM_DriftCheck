# E14.3 protocol: the faults that cost accuracy, and the load per image

Plan: `experiments/E14.3/E14_3_config.py`; code: `experiments/E14.3/E14_3_costly_faults.py`; independent check: `experiments/E14.3/independent/e143_check.py`. Array model, renewals, statistics and window decision are those of E15.1 with its limits (one read state per occasion); sites and accuracy losses those of E14.1.

## Why
- E15 to E15.1 average the detection over faults at random places. Most of these cost no accuracy; E14.1 measured the loss of 630 single faults in the network and found 13 that cost more than one point, 12 of them in the first stage. What counts is whether the rule finds those.
- The rate of false reports differs between the stages of the network, and so does the number of inferences per image. The load per image follows from both.

## Definitions
- **Cases**: E14.1's 630: at one column of each of E14's 70 blocks the data line open in one polarity and bits 7 to 4 of the converter stuck at 0 or 1; loss: 500 test images, t0, one fault in the network (`sites.csv` of that run).
- **Arrays**: the same 70 blocks programmed anew, 8 device draws (`SeedSequence([20261256, 1, block, draw])`), the fault at the site of E14.1 in every draw; inputs of positions 4000 to 4999 of E14's permutation of the test images; ages 1, 10^2, 10^4 t0; the fault appears after the last renewal (t0, or half the age).
- **Rules**: `none_const` (nothing subtracted, one spread of the array measured at t0: a constant tolerance with the two window statistics), `none_shrunk`, `p1_shrunk` (main), `rows_shrunk`.
- **Detection** of a case: share of the windows of 100 inferences of the 8 draws in which its group is reported, with E15.1's limits (`sites.csv`), and with the limit at which exactly 1 % of the windows of the healthy groups are reported (`detected` in `coverage.csv`), averaged over the cases with three weights: `loss`, the loss where positive; `harmful`, the cases above one point equally; `equal`. BCa intervals over the blocks (2000 replicates).
- **Load**: false reports per image: windows of 100 inferences of every group of every tile of the network, times the rate of their stage; the products of 8 inferences recomputed after each (E12.2, 2048 each), over the products of the network.

## Primary claims (weight `loss`, 10^4 t0; Holm over four)
- P1: `p1_shrunk` minus `none_const`. P2: `p1_shrunk` minus `none_shrunk`. P3: `rows_shrunk` minus `p1_shrunk`. P4: `p1_shrunk`, weight `loss` minus `equal`.

## Checks
- R2: the first block computed again, every record equal. R3: the independent check rebuilds the windows of some arrays, every value of the tables and the intervals of the primary claims. R4: every number in this Record traces to a table or the log.

## Known before the run
- The tiles are those on which E15.1's limits were set (with other device draws and images). The losses are single estimates on 500 images; a loss of one image is 0.2 points.
- Smoke run on 18 of the 70 blocks (2 draws, images 3000 to 3999), 10^4 t0, weight `loss`: `none_const` 0.42, `none_shrunk` 0.49, `p1_shrunk` 0.79, `rows_shrunk` 0.91; `p1_shrunk` with equal weights 0.61; 27 false reports per image.

## Results
(after the run)
