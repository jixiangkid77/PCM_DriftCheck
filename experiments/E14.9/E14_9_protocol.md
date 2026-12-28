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
