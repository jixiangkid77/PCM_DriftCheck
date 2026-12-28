# E14.9 protocol: what an error of a data converter costs in accuracy when it lasts for a few inputs

Plan: `experiments/E14.9/E14_9_config.py`; code: `experiments/E14.9/E14_9_transient_cost.py`, which runs the network of `experiments/E14.7/E14_7_accuracy_cost.py` with the layer in `experiments/E14.7/E14_7_layer.c`; independent check: `experiments/E14.9/independent/e149_check.py`. Network, chips, renewal, read states, sites and images in use are those of E17.2 (chips 8 to 15) and E17.6 (chip 16).

## Why
- E12.5 to E12.7 showed that the band catches an error that lasts for a few inferences more often than test reads do, because it looks at every inference. Whether such an error matters for the network was never measured. E14.7 measured only faults that stay. If a short error costs no accuracy, catching it is worth less than a comparison of the shares caught suggests.

## Definitions
- **Error**: bit 7 or bit 6 of the 8-bit two's complement code of one data converter inverted (`flip_7`, `flip_6` of E12.7), in the column `g m + j1` of the site that E17.2 gave to the tile on that chip, at 10^4 t0 after the renewal at half the age. One error at a time.
- **Length** n in inputs of the tile. A tile sees the output positions of its layer one after the other, row by row, image by image. In every image the bit is inverted for n = 1, 10 or 100 consecutive positions with a start drawn anew for every image (uniform over the starts that fit, `SeedSequence([20261355, 1, tile, chip, batch, number of the length])`), or for `image`, all positions. If the layer has no more than n positions per image, all of them have the error, which is the case for 100 in the last two stages (64 and 16 positions). The two bits have the same starts.
- **Loss**: images right without the error and wrong with it, minus the reverse, in points of the images that contain the error. Beside it both parts, the share of images with another class (right or wrong), and the change of the lead (score of the right class above the best of the others, in units of the scores; its mean without an error is in `accuracy.csv`). 500 images per chip, 61 tiles, nine chips: 549 sites and 274 500 pairs of site and image for every bit and length.
- **Averages** over the sites: `tiles`, a tile counts for the tiles of its layer in the network, so every tile is hit equally often per image. `conversions`, it counts in addition with the positions of its layer, so every conversion is hit equally often; an error of the hardware that strikes at random in time is of this kind. Per stage beside them.
- `images_lost_per_100_errors`: the loss times the number of images that one error of n inputs reaches, max(1, n / positions per image). It counts what one event costs.
- **Intervals**: percentile, 1000 replicates. Tiles are drawn anew within every stage (`SeedSequence([20261355, 11])`) and the 500 images as well (multinomial, `[20261355, 12]`, the same draw for every chip). Chips are not drawn anew. If no image changes its class in a row, all replicates are zero and the interval has no width. The bound is then the one of no event in the 4500 pairs of chip and image of the tile with the largest weight, 3 over 4500 times that weight (95 %, `bound_without_an_event`).

## Primary claims (`tiles`, Holm over the five)
- P1 to P4: loss of an image with bit 7 inverted for 1, 10, 100 and all inputs, against zero. P5: the same for all inputs, bit 7 minus bit 6.
- A loss that is not told from zero is bounded by the upper end of its interval, and that bound, or `bound_without_an_event` if nothing changes, is what the result is used for.

## Checks
- R0: the classes without an error equal those of E17.2 and E17.6 in all but a few images (E14.7: 5 of 4000). R1: in every batch one case is run once more as a whole pass, and its scores equal those of the pass resumed at its layer. R2: one batch computed again, every record equal. R3: the independent check carries cases of every stage, length and bit through a network of its own, and computes every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E12.7, 10^4 t0: bit 7 inverted for 10 inferences is caught in 0.98 by the band (`band`) and in 0.58 by one test read every 16 inferences.
- E14.8, faults that stay, 10^4 t0: bit 7 stuck at 0 costs 0.47 points on average, bit 6 stuck at 1 0.07 points, and most single faults cost nothing.
- Smoke runs on 11 tiles, chip 8 and 40 images, before and after the change of the lead was added: no image lost by one inverted input, and no loss told from zero at any length.

## Record
- Formal run `20261228_2123` (frozen at commit dd3e404), in two segments (7100 s and 1601 s, the second with `--resume`). Outputs in `results/E14.9/20261228_2123/`, log `logs/E14.9/E14.9_20261228_2123.log`. The smoke run of the code and its check passed. `layers.csv` was added after the run (`E14_9_layers.py`, from the stored classes).
- R0: 5 of 4500 classes without an error differ from E17.2 and E17.6. R1 PASS (90 of 90 batches). R2 PASS. R4 PASS. R3 (`e149_check.py`): cases of every stage, length and bit in a network of its own, every table with its intervals, PASS.
- **Primary claims** (`tiles`, points of the images with the error, Holm over the five): P1 one input +0.007 (-0.025 to +0.040). P2 ten +0.010 (-0.052 to +0.070). P3 a hundred +0.033 (-0.051 to +0.121). P4 all inputs of the image +0.073 (-0.017 to +0.165). P5 bit 7 minus bit 6, all inputs, +0.035 (-0.027 to +0.099). Every p after Holm at least 0.54: no loss is told from zero.

| bit 7 inverted | right to wrong; wrong to right, images of 274 500 | classes changed (%), `tiles`; `conversions` | loss (points), `tiles` | loss (points), `conversions` | images lost per 100 errors, `conversions` |
|---|---|---|---|---|---|
| 1 input | 109; 112 | 0.06; 0.11 | 0.007 (-0.025 to 0.040) | -0.009 (-0.049 to 0.031) | -0.01 (-0.05 to 0.03) |
| 10 inputs | 479; 452 | 0.25; 0.30 | 0.010 (-0.052 to 0.070) | -0.008 (-0.083 to 0.060) | -0.01 (-0.08 to 0.06) |
| 100 inputs | 1595; 1237 | 0.59; 1.04 | 0.033 (-0.051 to 0.121) | 0.066 (-0.075 to 0.218) | 0.08 (-0.12 to 0.30) |
| every input of the image | 3305; 1903 | 0.70; 2.48 | 0.073 (-0.017 to 0.165) | 0.604 (0.347 to 0.915) | 0.60 (0.35 to 0.91) |

| every input of the image, by stage: loss (points) | stage 1 | stage 2 | stage 3 | stage 4 |
|---|---|---|---|---|
| bit 7 | 1.24 (0.74 to 1.82) | 0.42 (0.09 to 1.12) | 0.12 (-0.08 to 0.33) | 0.01 (-0.06 to 0.08) |
| bit 6 | 0.43 (0.12 to 0.77) | 0.03 (-0.19 to 0.28) | 0.02 (-0.10 to 0.14) | 0.03 (-0.01 to 0.08) |

- **Averaged over the network, an error of a converter that lasts for 1 to 100 inputs costs no accuracy that can be measured here.** The bound for one input is 0.04 points of the images that contain it, for ten 0.07, for a hundred 0.12 (`tiles`) or 0.22 (`conversions`). A hundred inputs are 31 per image on average with `tiles` and 76 with `conversions`, since the tiles of the last two stages see 64 and 16. It does change classes, one image in 900 with one input and one in 100 with a hundred (`conversions`), but nearly as often from wrong to right as from right to wrong.
- **An error costs accuracy when it lasts for the whole image in the first stages**: 1.24 points with bit 7 in the first, where a tile sees 1024 inputs per image, 0.42 in the second (256 inputs). Over the network this is 0.60 points with `conversions`, and 0.07 with `tiles` (P4), since 512 of the 687 tiles are in the last stage. The rows by stage are not among the claims and are not adjusted; that of the second stage (0.09 to 1.12) would not stand an adjustment. The last two stages as a whole are not told from zero.
- **Single layers do lose with fewer inputs** (`layers.csv`, not adjusted for the 18 layers): the shortcut of the third stage (2 tiles, 64 inputs per image) loses 1.51 points (0.81 to 2.27) with bit 7 and 0.47 (0.09 to 0.87) with bit 6, and the first convolution of the second stage 0.49 points (0.13 to 0.91) with bit 7 inverted for 100 of its 256 inputs. With one or ten inputs no layer loses measurably; the only interval without zero is a gain (second convolution of the second stage, bit 7, ten inputs; one tile, 9 images won and 1 lost of 4500).
- With every site counting once, as in the table of E14.8, bit 7 inverted for the whole image costs 0.51 points, beside 0.47 for bit 7 stuck at 0 there; the average `tiles` gave 0.02 (-0.07 to 0.10) for that fault (`network` in E14.8).
- **The lead falls** although the classes do not change measurably: by 0.005 (0.002 to 0.007) with ten inputs and 0.013 (0.008 to 0.018) with a hundred, of 5.2 on average (`tiles`). The error moves the scores against the right class, by too little to matter for most images.
- **What this means for the check.** That the band catches an error of ten inputs more often than test reads (E12.7) is no measurable gain in accuracy by itself: catching such an error saves at most 0.07 points of the images that contain it. It is worth something where every wrong output counts, or as an early sign of a converter that fails now and then. On the other side the 100 inferences that a window takes to decide cost no measurable accuracy: what counts is that a fault is found within an image or a few of them, not at the first inference.
- **Limits**: one error at a time, bits 7 and 6 of a data converter, one age (10^4 t0), one network, 500 images, which are the same on every chip. The resampling covers tiles and images, not chips. The change of the lead for one input is within rounding.
