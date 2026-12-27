# E18 protocol: the check in a second network, a vision transformer on CIFAR-100

Plan: `experiments/E18/E18_config.py`; code: `experiments/E18/E18_second_network.py`; training: `experiments/E18/training/E18_train_vit.py`; independent check: `experiments/E18/independent/e18_check.py`. The frozen network is in `data/E18` (attached to the releases of this repository, hashes in the code). The matrices of the network are computed on their tiles in C (`experiments/E18/E18_layer.c`). Array and rules are those of E17, E17.2, E17.7 and E16.5.

## Why
- All results on a network so far come from one ResNet-18 on CIFAR-10. A transformer differs in what the check sees. The inputs of its matrices have both signs, and most have a mean near zero. Attention and GELU give other distributions, and the task has 100 classes.
- The question is whether the procedure carries over: the same rule, with limits set in the same way on a few arrays of this network. Whether the limits themselves carry over is shown beside it (`transfer.csv`).

## Network
- ViT-Tiny/16 (12 blocks, width 192, 3 heads) on CIFAR-100 images enlarged to 128 x 128 (bicubic, a = -0.75), 64 patches and the class token. Fine-tuned from public ImageNet-21k weights (step 1), then retrained for analog arrays (step 2) with weight noise in the forward pass, clipping at 2.5 standard deviations, and 8-bit converters at the inputs. Their full scales are fixed at the 0.999 quantile of step 1.
- The ResNet-18 of E14 was retrained with noise of 0.038 max|W| and without converters. Here the noise is 0.09 max|W|, about the error of a weight on these devices after rescaling (0.084 at t0, 0.10 at 10^4 t0). A first retraining with 0.038 was stopped after two epochs: on 500 of the images that set the limits here it gave 86 % without devices, 63 % on a chip at t0 and 38 % at 10^4 t0. The rates of the two networks can therefore be compared in kind, not digit by digit.
- **On devices**: patch embedding, in every block qkv, projection, fc1 and fc2, and the classifier. One device pair per weight, the largest weight of a matrix at full conductance and zero at 0.05 of it, tiles of up to 128 rows and 128 columns. Inputs have 127 levels per sign. The sums of every tile have 8 bits with a full scale of 1.1 times the largest sum over 128 calibration images (one per tile). Every row of tiles has one probe input. Its largest entry is at full scale, or lower if a sum would otherwise exceed 0.9 of its full scale. Digital: biases, layer norms, attention scores and softmax, GELU, additions.
- **Chip**: devices and read states from `hermes1` as in E17. Renewed at half the age, in use at 1, 10^2, 10^4 and 10^6 t0. One factor per matrix, the summed magnitude of the target outputs for the probe over that of the converted ones, rescales the outputs. For 1 t0 the renewal is at t0 as well, in another read state.

## Definitions
- **Tiles**: full tiles (128 x 128) of the matrices of the blocks, two per matrix that set the limits and two others that are evaluated. The projections have only one full tile. It serves for both, on other chips and images, so the network rate is also given without them. The network rate stands for the matrices of the blocks. Patch embedding and classifier are not evaluated, and the tiles of 64 rows (half of the groups of qkv, projection and fc1) are taken to behave as the full ones.
- **Arrays**: a tile of a chip with eight checksum columns (m = 16, 10 bits). The data devices, their read states, converter step and probe input are those of the chip, so its codes are those of the network. Eight chips for the limits (t0), eight others for the evaluation.
- **Inputs**: codes of the running chip. One inference is one token. In use, 8 runs of 1000 consecutive tokens per tile, chip and age, each cut into ten windows of 100. For the limits, 40 separate runs of 100. A window spans one to three images, and its tokens depend on each other, as the positions of a convolution do in E17.
- **Centre** (`probe`): the probe input is the mean input p of the calibration images, with its signs. Its residual P at the renewal is scaled by a = sum_i sign(p_i) x_i / sum_i |p_i|. With inputs that are never negative this is the factor of E15. `projected`: the same with a = x.p / p.p, which needs a multiplication per row. `zero`: no centre.
- **Width in use**: `law`, variance law with all 768 inputs stored at the renewal (E17.2). `median`, median over the eight groups of the tile (E17.7), and `measured`, the spread of the group (E15.1), both from 256 test inferences at the renewal. `constant`, the width of t0.
- **Rules**: `law` (main), `median`, `measured` with the centre `probe`; `law_zero` and `constant` with the centre at zero; `law_projected`.
- **Limits**: per kind of matrix (as per stage in the ResNet-18), from the development tiles at t0, for the running sum and the sum of squares of a window. The share of the healthy windows above each of the two limits is 0.5 % (`full`), 0.25 % (`half`) or 0.125 % (`quarter`), as in E16.5, so up to twice that share is reported. A limit is the smallest value with at least one minus that share of the windows up to it. `matched`: one factor per kind on both limits `full` so that 1 % of the healthy windows are reported at that age. In the replicates the limits `full` of the sample stay and the factor is set again on the drawn evaluation tiles.
- **Faults**: E15's thirteen, one at a time, new after the renewal. `nine`: the mean over bits 7 to 4 of a converter stuck at 0 or 1 and the open data line.

## Tables
- `rates.csv`: healthy windows reported, per kind and for the network (kinds weighted by their group checks per image).
- `kept.csv`: the largest rate over the ages and the first age that reaches it. 1 % is `kept` if the upper end of the interval is at most 1 % at every age, `exceeded` if the lower end is above it at one, else `open`. This is decided age by age, so the interval of the largest rate itself can lie above 1 % where no age does. `median_of_replicates` shows how far the replicates lie above the sample: limits set on drawn tiles are lower on average.
- `arrays.csv`: how the reports spread over the 672 arrays, limits of the sample.
- `detection.csv`, `nine.csv`: share of the windows with a fault that are reported, group with the fault, tiles weighted by the full tiles of the network.
- `spread.csv`: measured spread of the 256 test inferences at the renewal over that of the law at the age, all tiles alike in the row of the network; mean square of a for the centre `probe`.
- `transfer.csv`: healthy windows reported by `law` with the four pairs of limits of the ResNet-18 (E17: arm `timed`, rule `p1_shrunk`, limits `stage`).
- `accuracy.csv`, `limits.csv`, `network.csv`.
- **Intervals**: percentile, 1000 replicates. Development and evaluation tiles drawn anew within every kind, the limits set again (`SeedSequence([20261360, 11, 0])` and `[20261360, 11, 1]`). Chips and images are not drawn anew. Accuracy: chips and images drawn anew (`[20261360, 11, 2]`, first the chips of all replicates, then the images).

## Draws
- All from `SeedSequence([20261360, ...])`. Set 0 for the limits, 1 for the evaluation. Matrices, tiles, chips and ages count from 0, matrices in the order of the weights file. `[.., 0]` permutation of the test images: 128 for calibration, 128 stored and 500 in use for the limits, 128 stored and 500 in use for the evaluation. `[.., 1, block matrix]` permutation of the full tiles of a matrix (block matrices counted from 0), the first two for the limits, the next two for the evaluation, each pair in ascending order.
- Chips: `[.., 9, set, chip, 0, matrix]` devices, `[.., 9, set, chip, 1, matrix, role]` read noise, role 1 + 2 age at the renewal and 2 + 2 age in use.
- Positions of the inputs (`runs` of E14.1): `[.., 4, set, chip, tile]` 768 single tokens of the stored images, `[.., 7, set, chip, tile]` the runs in use.
- Arrays: `[.., 8, set, tile, chip, 0]` devices of the checksum columns (E15's array). `[.., 8, set, tile, chip, 1 + age]` three draws for all columns in this order: read noise at the renewal, own part of the read noise of the test inferences (correlation 0.65 with the read of the probe), read noise in use. In the first and the third the data columns take the read noise of the chip instead. The test inferences are the last 256 of the 768. Fault sites: `sites` of E14.2 with this seed.
- Law: `[.., 5, tile, array]`, 16 modelled arrays.

## Primary claims (Holm over the six; two-sided p from the replicates, at least 2 / 1000)
- P1: healthy windows reported over the network, `law`, `full`, largest over the four ages, against 1 %. P2: the same for `median` with `quarter`. The rule keeps 1 % only if `kept.csv` says `kept`; `open` means that this run does not decide it. The largest of four rates is biased upwards.
- P3: healthy windows, `full`, 10^6 t0, `constant` minus `law`. Below zero the constant width has become too wide, above zero too narrow.
- P4: nine faults, limits `full`, 10^4 t0, `law` minus `constant`: what each finds with its own limits, at unequal shares of false reports; expected above zero.
- P5: nine faults, `matched`, 10^4 t0, `law` minus `constant`, the comparison at equal shares; expected above zero. P6: `law` minus `law_zero`: does the probe still help when the mean input is small?

## Checks
- R0: class scores of the first 256 test images against the training script. A code at the edge between two steps moves the scores by up to a few per cent, so up to 2 % of the classes may differ.
- For the same reason the full scales and the probe inputs depend on the order of summation (up to 4 % and four of 127 steps in the late blocks). They are kept in `partial/design.npz`.
- R1: the data codes of every array against those of the chip in the network. Only sums at the edge between two codes may differ. R2: one tile computed again, every record equal. R4: the input files are unchanged at the end of the run.
- R3: the independent check rebuilds network, chips and tiles with code of its own, compares predictions, codes, window sums, mean squares and factors of the law, and computes every table with its intervals from the records.

## Known before the run
- A trial of middle size with other seeds (three chips for the limits, two for the evaluation, t0 and 10^4 t0, all tiles, 200 replicates) on the frozen network: accuracy on 500 images 0.864 without devices, 0.823 at t0 and 0.729 at 10^4 t0. Healthy windows reported at 10^4 t0 with `full`: `law` 1.05 %, `median` 1.00 %, `constant` 0.1 %. Nine faults at 10^4 t0 with `full`: `law` 0.45, `constant` 0.28 (both about 0.32 at t0). P4 +0.170, P5 +0.037, P6 +0.028. The constant width becomes too wide here, since the residual shrinks with the conductances and there is hardly an offset that grows. In the ResNet-18 it was too narrow.
- An earlier trial on the network of the stopped retraining gave the same picture (`law` 1.35 %, nine faults 0.42 against 0.26). On it three factors for the probe were compared (signs, projection, constant); the mean square of the residual fell by 2 to 7 % with each, so the one without a multiplication was kept.
- Short runs with the seed 20261369 (blocks 0, 5 and 11, two chips) served to test code and check.
