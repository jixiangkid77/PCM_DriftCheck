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

## Record
- Formal run `20261224_1620` (frozen at commit 7adcffe), 372 s in one segment. Outputs in `results/E14.3/20261224_1620/`, log `logs/E14.3/E14.3_20261224_1620.log`. The smoke run of the code and its check passed.
- R2 PASS. R3 (`e143_check.py`): 19 items agree, PASS (four arrays rebuilt). R4 PASS.
- **Detection** at a window rate of exactly 1 %, t0 / 10^2 / 10^4 t0 (with the limits of t0 at 10^4 t0 in brackets):

| rule | weight `loss` (287 cases) | `harmful` (13 cases) | `equal` (630 cases) |
|---|---|---|---|
| `none_const` | 0.638 / 0.611 / 0.541 (0.537) | 0.850 / 0.754 / 0.735 (0.731) | 0.414 / 0.412 / 0.341 (0.338) |
| `none_shrunk` | 0.670 / 0.647 / 0.583 (0.583) | 0.864 / 0.740 / 0.660 (0.660) | 0.454 / 0.480 / 0.475 (0.474) |
| `p1_shrunk` | 0.710 / 0.733 / 0.742 (0.733) | 0.887 / 0.824 / 0.838 (0.831) | 0.487 / 0.537 / 0.561 (0.549) |
| `rows_shrunk` | 0.805 / 0.821 / 0.844 (0.833) | 0.907 / 0.858 / 0.892 (0.889) | 0.648 / 0.685 / 0.721 (0.704) |

- **Primary claims** (weight `loss`, 10^4 t0; Holm over four): P1 +0.201 (+0.151 to +0.300), p 0.002; P2 +0.158 (+0.088 to +0.303), p 0.002; P3 +0.102 (+0.072 to +0.134), p 0.002; P4 +0.181 (+0.135 to +0.239), p 0.002.
- **The 13 harmful cases** (`sites.csv`, limits of t0): with `p1_shrunk` ten of them, stuck bits 7 and 6 of a converter and among them the eight with the largest losses, are reported in at least 94 % of the windows at every age; with `none_const` bit 6 at 1 in block 9, the second largest loss (5.2 points), falls from 0.85 at t0 to 0.46 at 10^4 t0. The other three are all at one column of layer1.1.conv1 (block 9) and cost 1.2 to 1.4 points: bit 5 at 1 0.37, the data line open 0.40, bit 4 at 1 0.07 at 10^4 t0 with `p1_shrunk`, 0.09, 0.01 and 0.12 with `none_const`. The harmful cases lie in 8 of the 70 blocks, hence their wide intervals.
- **Stages** (`stages.csv`, `p1_shrunk`, 10^4 t0): healthy windows reported 3.7, 1.3, 0.14 and 0.09 % in layer1 to layer4; mean detection of the nine faults 0.60, 0.55, 0.51 and 0.54. Successive windows of the first stage see neighbouring positions of one image, whose inputs differ from the average by more.
- **Load** (`per_image.csv`): 284 676 group checks, 2847 windows per image; `p1_shrunk` 39 to 44 false reports per image (1.4 to 1.5 % of the windows, since the first stage has most positions), whose verification takes 0.12 to 0.13 % of the products of the network; `none_const` 15 at t0 and 10^2 t0, 53 at 10^4 t0.
- Records (`records/*.npz`) are not in the history; they are attached to the releases of this repository.
