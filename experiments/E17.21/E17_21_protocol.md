# E17.21 protocol: healthy windows reported in the first and the last matrix, on more arrays

Plan: `experiments/E17.21/E17_21_config.py`; code: `experiments/E17.21/E17_21_first_and_last.py`, with the matrices, tiles and development arrays of E14.12; independent check: `experiments/E17.21/independent/e1721_check.py`.

## Why
- E14.12 measured the rate of healthy windows in the first and the last matrix of both networks on eight chips, 8 to 96 arrays, and E17.17 that of the first layer of the ResNet-18 on 40. The intervals reach from 0.2 to 4.3 % and from 1.0 to 6.5 %. All other rates come from more than 500 arrays. This experiment brings these matrices to the same size.

## Definitions
- **Matrices** and tiles of E14.12: 0 `conv1` (1 tile), 1 `linear` (4), 2 `patch_embed.proj` (12), 3 `head` (2), filled and grouped as there. No faults.
- **Sets of inputs**: stored inputs and 8 runs of 1000 inferences in use. Classifiers: what the chips 8 to 15 (ResNet-18) and 0 to 7 (transformer) give them at that age, with the positions of E14.12; at t0 and 10^4 t0 the codes stored by E14.12, at 10^6 t0 computed in the same way (read state 7 of the chip for the stored images, 8 for those in use) and kept in `partial/free_<network>_1_<chip>_2.npz`. `patch_embed.proj`: the sets of E14.12 for the chips 0 to 7. `conv1`: 64 sets with the numbers 1000 to 1063 in the place of the chip in the seeds of the positions (`[20261460, 4, c, 0]`, `[20261460, 7, c, 0]`). The first matrices see the images at every age. Their inputs are kept with 32 bits, as in E14.12.
- **Arrays**: all devices and read states are their own. `SeedSequence([20261521, 1, i, c, b, d])` devices, `[20261521, 2, i, c, b, d, k]` renewal and use (matrix i, set c, tile b, array d, age number k). Arrays per tile and set: 8, 16, 6, 32, so 512, 512, 576 and 512 arrays.
- Ages in use t0, 10^4 and 10^6 t0, renewal at half the age, centre, 256 test inferences and windows as in E14.12. Width of t0 from the 256 test inferences of t0.
- **Variance law** per tile as in E14.12 (`[20261590, 5, i, b]`), over the three ages.
- **Rules** `law`, `median`, `constant` and limits `full`, `quarter` of E14.12 with its development arrays: the limits of the sample are those of E14.12. The width recommended there is `median` for `conv1` and `law` for the other three.
- **Rate**: share of the windows of all groups of a matrix, arrays alike; `largest`: largest of the three ages, taken in every replicate.
- **Intervals**: percentile, 1000 replicates. Limits: clusters of the development arrays drawn again, the tiles of the first stage for `conv1` and the eight chips for the others (`[20261521, 11, i]`). Arrays: the sets of inputs drawn again, and within every drawn set its d-values, the same ones for all tiles (`[20261521, 12, i]`; one replicate after another, first its sets, then a table of sets x d-values).

- **Records** `m<i>_<set>.npz`: `healthy` (ages x centres, probe and zero, x arrays x groups x windows x 2), `ms` (ages x centres x arrays x groups), `law` (ages x tiles).

## Primary claims (limits `quarter`, recommended width, largest of the ages; Holm over the four)
- P1 to P4: healthy windows reported in `conv1`, `linear`, `patch_embed.proj` and `head`, minus 1 %.

## Checks
- R0: the classifier of the transformer on chip 0 computed with E14.12's function and seeds equals its record. R2: one set of inputs computed again. R3: the independent check. R4: the input files are unchanged at the end of the run.

## Known before the run
- E14.12, `quarter`, recommended width, 10^4 t0: 1.25 % (0.23 to 4.30), 0.12 % (0.00 to 1.48), 0.08 % (0.02 to 0.34) and 3.15 % (1.04 to 6.53). E17.17, first layer: at most 1.23 % over nine ages (0.49 to 3.57).
- Smoke run (two sets, two arrays per tile and set): R0 and R2 pass.
