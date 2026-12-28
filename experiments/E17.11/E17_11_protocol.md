# E17.11 protocol: how many programmed chips are needed to set the limits

Plan: `experiments/E17.11/E17_11_config.py`; code: `experiments/E17.11/E17_11_limits_from_few_chips.py`; independent check: `experiments/E17.11/independent/e1711_check.py`. All windows are read from the records of E17, E17.2, E17.6 and E18. Nothing is simulated.

## Why
- The two limits of the band are set once at t0 on development arrays, which are 70 tiles on eight chips in the ResNet-18 (E17) and 84 tiles on eight chips in the transformer (E18). Someone who builds such a system asks how many chips have to be programmed and measured for that, and how much the limits depend on the chips that happen to be measured.

## Definitions
- **Choices**: every choice of 1, 2, 4 and 8 of the eight development chips (8, 28, 70 and 1), with all development tiles. The limits of a stage (ResNet-18) or of a kind of matrix (transformer) are the smallest values that at most the given share of the healthy windows of the chosen arrays at t0 exceed: share `full` 0.5 %, `half` 0.25 %, `quarter` 0.125 % for each of the two window sums.
- **Evaluation** on other chips: ResNet-18, chips 8 to 23 (976 arrays); transformer, its 672 arrays on the chips 0 to 7 (its development chips are others). Ages 1, 10^2, 10^4 and 10^6 t0, renewal at half the age, centre at the last probe read, width `law` or `median`.
- **Reported without a fault** over the network: tiles alike within a stage or kind, these weighted by their group checks per image. **Nine faults** (E17.2): mean over the nine, tiles weighted by the tiles of their layer in the ResNet-18 and by the full tiles of their matrix in the transformer, as in E17.6 and E18.
- `choices.csv`: every choice. `summary.csv`: mean, lowest and highest value over the choices of one size, and the share of the choices that report more than 1 % of the healthy windows. The choices of one size share chips, so the range shows the scatter between chips and is no confidence interval. For eight chips there is one choice, and the scatter between sets of eight is not known.

## Primary claims
- None. The tables describe the scatter over all choices.

## Checks
- R0: with all eight chips and the width of the law the rates and the nine faults equal the tables of E17.6 and E18. R3: the independent check computes every row of both tables again from the records. R4: the input files are unchanged at the end of the run. There is no draw.

## Known before the run
- The rows for eight chips, which are tables of E17.6 and E18. The smoke run computes only these.

## Record
