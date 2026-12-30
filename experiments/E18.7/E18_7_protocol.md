# E18.7 protocol: departures of arrays, converters, temperature and images in the transformer

Plan: `experiments/E18.7/E18_7_config.py`; code: `experiments/E18.7/E18_7_departures.py`; independent check: `experiments/E18.7/independent/e187_check.py`. Network, chips, tiles, inputs, read states, sites, windows and limits are those of E18 (chips 0 to 7, 84 tiles, 672 arrays), the conditions those of E16.1 and E16.2.

## Why
- E16.1 to E16.5 changed one property of the arrays, converters, temperature or images at a time, kept the limits, and asked which changes keep the share of reported healthy windows at 1 %. They did so in the ResNet-18 only. The transformer has inputs with signs, a residual with a small mean, and other limits. This experiment repeats there the conditions on which the statements rest.

## Definitions
- **Arrays**: E18's array, a tile of a chip with its eight checksum columns; converter step and probe input of the chip. The departures are those of the array class of E16 and E16.2. The inputs of the tiles, stored and in use, are those of E18, from the network on the chip without the departure. Renewal at half the age, ages in use 1, 10^2, 10^4 and 10^6 t0.
- **Conditions** (`run` names the experiment that defines them):
  - `base`: E18. `hermes2`, `pcmlike`: devices of that model, from the same standard normal draws of the chip and of the checksum devices. `shared`: a fifth of the variance of programming error and drift exponent is common to a column. `gain`: gain error of 1 % rms per converter.
  - `offset_05`: converter offsets of 0.5 data steps rms, new at every renewal and new again in use. `offset_05_zero`: the same, each time read with a zero input, which is subtracted.
  - `warm_10_rescaled`: in use 10 K warmer than at the renewal (activation energies of E16), outputs rescaled by a probe, no new renewal. `warm_20_renewed`, `cold_20_renewed`: 20 K warmer or colder, rescaled, with a new renewal at that temperature.
  - `together` of E16.1: devices `hermes2`, 0.5 % of the devices not converged, `shared`, gain errors of 1 %, compression of 2 %, `offset_05_zero`, 20 K warmer and renewed.
  - `noise_05`, `noise_1`: noise of 0.5 and 1 data step rms in every conversion, at the renewal (one read of the probe) as in use. `line_5`, `line_10`: line resistance with a loss of 5 and 10 % at the far row. `together` of E16.2: noise of 0.5 step, half of the read noise new in every inference, 5 % line loss, gain 1 %, compression 2 %, offsets of 0.5 step with 16 averaged reads of the zero input.
  - Images in use, arrays of `base`: pixel values (0 to 255, before the image is enlarged) times 0.7 (`dim`) or 1.3 (`bright`), cut at the range; `noisy`, Gaussian noise of 25 steps per pixel and colour, cut at the range. The stored images, the factors of the matrices and the renewals are unchanged. The changed images run through the chips of E18. The noise has the stored shape of an image (colour, row, column) in single precision; scaled values are not rounded. With `noisy` the network itself fails (accuracy 0.13 at t0 in the smoke run), so its rate belongs to inputs outside the range in which the network can be used.
- **What the conditions do not contain**: the inputs of an array come from the network on the undisturbed chip. A change of the temperature by 20 K scales the conductances by 1.2 to 1.7, so the network would change too; the rates describe the check on an array, and the accuracy under these conditions is not measured.
- **Draws**: devices, read noise and sites are those of E18. Values are formed as in the array class of E16 and E16.2: the common part takes a fifth of the variance, the rest keeps four fifths; a device that does not converge has a target drawn evenly from 0 to 1; a conversion adds noise, then gain, compression and offset, in this order; the outputs are rescaled by the summed magnitude of the data codes of the probe. Gain errors are drawn under every condition. The part of the read noise that is new in every inference is drawn before the noise of the conversions. At an age the first three draws of read noise are those of E18 (probe, test inferences, use; the data columns take the noise of the chip in the first and third). All else comes from one generator per array, `SeedSequence([20261507, 1, tile, chip, condition])`, condition counted from 0 in the order of `CONDITIONS`, in this order: common parts (positive, then negative devices: programming error, drift exponent, one value per column), devices that do not converge, gain errors, activation energies, offsets; then at every age, in the order of time, offsets, reads of the zero input, noise of the conversions (data columns, then checksum columns), read states of the rescaling (once at the renewal, three times in use) and of the new renewal. Offsets and the reads of the zero input are drawn at the renewal, before the use, and before and after a new renewal; the reference of the rescaling is read after the offsets of the use. Data columns are kept in single precision, as in E18. Noise of image number i of the test set: `[20261507, 8, i]`.
- **Widths** over that of t0: `law`, the variance law of the devices of the limits with the stored inputs (records of E18); `median`, median over the eight groups of the tile of the growth of the root mean square of the 256 test inferences; both around the scaled probe read of the last renewal. `constant`: the width of t0 around zero. The width of t0 (root of half the mean square of the group and half that of its array) is measured at the renewal of t0, before a change of the temperature.
- **Limits** per kind of matrix from the development arrays of E18 at t0: `full`, 0.5 % of their healthy windows above each of the two limits, `quarter`, 0.125 %; for `constant` from the statistic around zero.
- **Law and limits of the changed devices** (`full_own`, `quarter_own`), for `hermes2`, `pcmlike` and `together` of E16.1 (devices `hermes2`): the development arrays of E18, inputs included, with the devices of that model. Widths `law_own` (law of that model, 64 modelled arrays for the difference between renewal and use, `[20261507, 5, tile, model, array]`, model 0 `hermes2`, 1 `pcmlike`), `median` and `constant`.
- **Tables**: `rates.csv`: healthy windows of 100 inferences reported, per kind and over the network (tiles alike within a kind, kinds by their group checks per image). `kept.csv`, per kind and over the network: `kept`, `open` and `exceeded` as in E16.5: at an age 1 % is `kept` if the interval of the rate ends at or below 1 %, `exceeded` if it starts above, else `open`; over every age `exceeded` if it is at one of them, `kept` if it is at all of them. `largest_rate`: the largest of the four rates in every replicate. `detection.csv`: windows of the group with one of the 13 faults of E15, new after the renewal, tiles weighted by the full tiles of their matrix. `nine.csv`: mean over the nine. `matched` (`matched_own`): both limits `full` (`full_own`) times one factor per kind, condition, width and age (the second one its square), so that 1 % of the healthy windows are reported. `accuracy.csv`: 500 images in use, unchanged and changed. `limits.csv`.
- **Intervals**: percentile, 1000 replicates of the tiles within every kind, the limits set again (`SeedSequence([20261507, 11, 0])` for the development tiles, `[20261507, 11, 1]`), the same draws for every condition. In `detection.csv` and `nine.csv` the limits `full` and `quarter` are fixed and the factor of `matched` is set again, so their intervals are not those of E18.
- The records hold the window sums as 16-bit floats, cut at 6e4.

## Primary claims (largest over the four ages of the healthy windows reported over the network, `median`, `quarter`, minus 1 %; Holm over the six)
- P1 `hermes2`, P2 `shared`, P3 `warm_20_renewed`, P4 `cold_20_renewed`, P5 `noise_05`, P6 `offset_05_zero`. All six keep 1 % in the ResNet-18 (E16.5). `base` lies at 0.34 %, so a condition may triple the false reports and still keep 1 %; the rows of `base` have to be read beside it.

## Checks
- R0: the development arrays of one tile with the devices of the limits equal those of E18; under `base` the windows, with and without a fault, equal those of E18 within the rounding to 16 bits, and the mean squares equal them. R2: the first tile computed again, every record equal. R3: the independent check rebuilds arrays under every condition, the changed images on one chip, the laws, and every table with its intervals. R4: the input files are unchanged at the end of the run.

## Known before the run
- E18, `base` with `quarter`: at most 0.36 % of the healthy windows with `law`, 0.34 % with `median`, 0.16 % with `constant`; `nine` with `matched` at 10^4 t0 0.445, 0.445 and 0.403.
- E16.5, ResNet-18, `median` with `quarter`: the six conditions of the claims 0.22 to 0.60 %; `law` exceeds 1 % with `hermes2` and after a renewal at 20 K above or below; `offset_05`, `warm_10_rescaled`, `pcmlike` and `noisy` exceed 1 % with both.
- Smoke run (every tenth tile, nine of all four kinds, one chip, t0 and 10^4 t0), `median` with `quarter`: the conditions of the claims 0.18 to 0.48 %, `offset_05` 0.4 %, `warm_10_rescaled` 0.5 %, `noisy` 3.0 %.

## Record
- Formal run `20261230_2141` (frozen at commit 7b99575), one segment, 2656 s. Outputs in `results/E18.7/20261230_2141/`, log `logs/E18.7/E18.7_20261230_2141.log`. The smoke run of the code and its check passed.
- R0: the development arrays of one tile equal E18; under `base` the mean squares are equal and the windows equal within the rounding to 16 bits (4.9e-4). R2 PASS. R4 PASS. R3 (`e187_check.py`): PASS.

| P (largest of the four ages, `median`, `quarter`, minus 1 %; Holm over the six) | estimate (points) | 95 % interval | p (Holm) |
|---|---|---|---|
| P1 `hermes2` | -0.61 | -0.76 to -0.31 | 0.012 |
| P2 `shared` | -0.60 | -0.74 to -0.28 | 0.012 |
| P3 `warm_20_renewed` | -0.64 | -0.77 to -0.36 | 0.012 |
| P4 `cold_20_renewed` | -0.58 | -0.72 to -0.27 | 0.012 |
| P5 `noise_05` | -0.77 | -0.86 to -0.56 | 0.012 |
| P6 `offset_05_zero` | -0.63 | -0.77 to -0.36 | 0.012 |

| healthy windows of the network reported (%), `quarter`, largest of the four ages | `law` | `median` | `constant` | `nine`, `matched`, 10^4 t0: `law`; `median`; `constant` |
|---|---|---|---|---|
| `base` | 0.36 (0.23 to 0.63), kept | 0.34 (0.21 to 0.61), kept | 0.16 (0.11 to 0.28), kept | 0.445; 0.445; 0.403 |
| `hermes2` | 1.08 (0.76 to 1.70), open | 0.39 (0.24 to 0.69), kept | 0.20 (0.12 to 0.40), kept | 0.512; 0.512; 0.459 |
| `pcmlike` | 2.28 (1.65 to 3.34), exceeded | 0.47 (0.31 to 0.82), kept | 0.23 (0.16 to 0.40), kept | 0.491; 0.492; 0.490 |
| `shared` | 0.49 (0.32 to 0.82), kept | 0.40 (0.26 to 0.72), kept | 0.15 (0.11 to 0.30), kept | 0.433; 0.434; 0.358 |
| `gain` | 0.36 (0.23 to 0.63), kept | 0.34 (0.21 to 0.61), kept | 0.16 (0.11 to 0.28), kept | 0.445; 0.444; 0.402 |
| `offset_05` | 1.28 (0.87 to 2.13), open | 1.11 (0.75 to 1.90), open | 0.23 (0.15 to 0.45), kept | 0.338; 0.343; 0.333 |
| `offset_05_zero` | 0.37 (0.24 to 0.67), kept | 0.37 (0.23 to 0.64), kept | 0.16 (0.11 to 0.29), kept | 0.441; 0.441; 0.401 |
| `warm_10_rescaled` | 0.45 (0.30 to 0.77), kept | 0.43 (0.29 to 0.75), kept | 0.43 (0.30 to 0.69), kept | 0.424; 0.424; 0.397 |
| `warm_20_renewed` | 0.94 (0.64 to 1.53), open | 0.36 (0.23 to 0.64), kept | 1.31 (0.94 to 2.00), open | 0.406; 0.407; 0.381 |
| `cold_20_renewed` | 0.83 (0.54 to 1.35), open | 0.42 (0.28 to 0.73), kept | 0.16 (0.09 to 0.34), kept | 0.421; 0.426; 0.354 |
| `together` of E16.1 | 1.41 (1.04 to 2.08), exceeded | 0.38 (0.26 to 0.63), kept | 1.85 (1.40 to 2.54), exceeded | 0.360; 0.364; 0.323 |
| `noise_05` | 0.33 (0.21 to 0.60), kept | 0.23 (0.14 to 0.44), kept | 0.13 (0.09 to 0.23), kept | 0.437; 0.441; 0.405 |
| `noise_1` | 0.33 (0.20 to 0.59), kept | 0.13 (0.07 to 0.25), kept | 0.08 (0.05 to 0.15), kept | 0.420; 0.427; 0.408 |
| `line_5` | 0.36 (0.23 to 0.64), kept | 0.35 (0.21 to 0.62), kept | 0.16 (0.11 to 0.28), kept | 0.450; 0.451; 0.409 |
| `line_10` | 0.36 (0.22 to 0.63), kept | 0.35 (0.22 to 0.63), kept | 0.16 (0.11 to 0.29), kept | 0.455; 0.456; 0.415 |
| `together` of E16.2 | 0.27 (0.16 to 0.50), kept | 0.18 (0.10 to 0.37), kept | 0.10 (0.06 to 0.18), kept | 0.453; 0.457; 0.417 |
| `dim` | 0.50 (0.32 to 0.85), kept | 0.47 (0.30 to 0.81), kept | 0.16 (0.11 to 0.29), kept | 0.436; 0.436; 0.397 |
| `bright` | 0.40 (0.24 to 0.73), kept | 0.39 (0.23 to 0.71), kept | 0.18 (0.12 to 0.32), kept | 0.440; 0.440; 0.392 |
| `noisy` | 3.82 (2.91 to 5.38), exceeded | 3.67 (2.79 to 5.21), exceeded | 1.34 (1.01 to 2.08), exceeded | 0.271; 0.273; 0.269 |

- **With the median width and a quarter of the share the transformer keeps 1 % under 17 of the 19 conditions** (`base` counted). The largest rate of `base` is 0.34 %, so reports may triple before a condition is no longer kept; with the limits `full` `base` itself is open at 1.31 % (0.97 to 1.89). Open is only `offset_05`, where the offsets of the converters move after the renewal and are not read again; exceeded only `noisy`, under which the network itself classifies 0.15 of the images right at t0. In the ResNet-18 `pcmlike` and `offset_05` exceed 1 % (E16.5).
- **The law of another device does not.** With `law` 1 % is kept under twelve conditions, open under four and exceeded under three: devices of `pcmlike`, all departures of E16.1 together, and `noisy`. With its own law and limits set on its own devices `pcmlike` is kept (0.20 %), `together` is not (1.40 %), probably because that law knows neither the common deviations nor the changed temperature. So it is in the ResNet-18 (E16.5), where `hermes2` and the renewals at 20 K more or less exceed 1 % and are open here.
- 10 K warmer in use without a renewal is kept with every width here (0.43 to 0.45 %); in the ResNet-18 it exceeds 1 %.
- A constant tolerance keeps 1 % under sixteen conditions, because it is too wide in this network, and finds less at equal rates, by up to 0.08; with `pcmlike`, `noisy` and `offset_05` the difference is 0.01 or less at 10^4 t0, and up to 10^2 t0 the constant tolerance finds more with `pcmlike` (0.015). After a renewal at 20 K more it is open and under `together` of E16.1 exceeded.
- At equal rates `law` and `median` find `nine` equally often within 0.01 under every condition. `nine` falls most with moved offsets (0.34 in place of 0.44) and with `noisy` (0.27).
- Limits: the inputs of the arrays come from the network on the undisturbed chip. Accuracy under the conditions of the arrays was not measured; with `dim` images it falls from 0.74 to 0.66 at 10^4 t0, with `bright` ones to 0.72.
