# E14.6 protocol: one read of every row at a renewal

Plan: `experiments/E14.6/E14_6_config.py`; code: `experiments/E14.6/E14_6_row_reads.py`; independent check: `experiments/E14.6/independent/e146_check.py`. Tiles, inputs, converters and probe are those of E17, the arrays and faults those of E14.2.

## Why
- A checksum over the columns of a row receives the same input as the data columns, so a fault of the row itself leaves the residual as it is. In E14.2 an open word line and a stuck top bit of an input register were reported in use in 1 to 4 % of the windows, no more than without a fault. The comparison of a renewal with the one before found the open line in 0.44 to 0.50 of the arrays, the top bit stuck at 1 in 0.92 to 0.96, at the zero input, and stuck at 0 in 0.05 to 0.07. With one such row in every tile the network lost 1.2, 10.8 and 3.8 points of accuracy. A single stuck device was found in 0.01 to 0.05.
- With one row at full input and all others at zero, the outputs are that row of the weights. E14.5 showed that the stored weights are a reference that no renewal moves.

## Definitions
- **Reads** at a renewal: every row once at full input with the others at zero, 128 reads, and 16 reads of the zero input. Differences D: outputs times the drift compensation of the renewal (from the probe) minus the stored weights.
- **Values**, one per array: `row`, the gain of a row, its 128 outputs regressed on its weights, against the median row, over the standard error from the row's own scatter, the largest; `cell`, the largest single difference, and `column`, the largest rms difference of a column, both over the rms difference of the data columns; `zero`, the mean output at the zero input projected on every row of the weights scaled to length 1, the largest, in steps; `weights`, E14.5's comparison of the 256 test inferences with their recomputation, relative to the renewal of t0.
- **Compared**: `rows`, any of the first four; `weights`; `rows+weights`.
- **Limits** per stage and age from 64 new arrays on each of E17's development tiles: the 99.67 % quantile for `row`, `cell` and `column` each, 99 % for `weights`, 2.5 steps for `zero` (five times the projection of converter offsets of half a step). No limit for `weights` at t0, where it has no reference.
- **Evaluation**: E17's 61 tiles, 8 new arrays each (`SeedSequence([20261269, 1, 1, tile, chip])`), renewals at 1, 10^2 and 10^4 t0, each with every one of E14.2's 34 faults and six further bits of an input register at E17's sites; the read states are the same for every fault; probe, test inferences and rows have one read state each. `noise_1`: a noise of 1 data step rms on every conversion, limits unchanged. Tiles are weighted by the tiles of their layer.
- **Intervals**: percentile, 1000 replicates of the tiles within every stage; limits fixed.

## Primary claims (10^4 t0, Holm over the six)
- `rows` minus `weights`: P1 `word_line_open`, P2 `dac_7_0`, P3 `data_device_stuck`, P4 `data_line_open`. P5: arrays without a fault reported by `rows`, minus 1 %. P6: `word_line_open`, `rows`, `noise_1` minus `ideal`.

## Checks
- R2: tile 0 computed again, every record equal. R3: the independent check rebuilds the values of some development arrays and of two arrays under every fault with and without noise, the limits and every table with its intervals. R4: every number in this Record traces to a table or the log.

## Known before the run
- Trials on 18 of the development tiles (2 chips; limits from 16 arrays per tile), in which the statistic `row` got its present form (first with the rms difference of the array as the error) and the zero input its 16 reads: at 10^4 t0 `rows` reports an open word line and both faults of the top input bit in every array, `weights` the open line and none of the word lines; a single stuck device 0.6; an input bit 5 or lower stuck at 0 is not found by either.

## Record
