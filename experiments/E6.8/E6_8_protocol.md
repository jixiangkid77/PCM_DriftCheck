# E6.8 protocol: register faults judged window by window, and a self-test as in use

Plan: `experiments/E6.8/E6_8_config.py`; code: `experiments/E6.8/E6_8_register_faults.py`; RTL: `rtl/E6.7/window_checker.v` (unchanged); testbench: `tb/E6.8/tb_registers.v`; independent check: `experiments/E6.8/independent/e68_check.py`. Arrays, coefficients and limits are those of E6.7.

## Why
- E6.7 called a register fault harmful when it changed the reports, taken together over two windows, of one array of the first stage, without an array fault and with bit 6 of a converter at 1. A fault that lowers the sensitivity by a small amount does not show under so strong a fault, nor does one that acts in a later window.
- Its self-test cleared the reports before every window. In use nothing clears them but the first inference of the next window: a fault of the register that does this (`first` stuck at 0) leaves a report standing and was not found.
- Shares of 0.85 and 1.15 let a fault pass that moves a limit by less than 15 %.

## Definitions
- **Windows**, 100 inferences each, one after another without a clear, for the first tile of every stage on the first chip at 10^4 t0: no fault twice, bit 6 and bit 5 of a converter at 1 in every group, bit 7 of a converter inverted in one inference in every group, no fault. The groups of a tile of the first stage are driven twice.
- **Harmful**: the report of some window and group differs from that of the sound checker; `miss` a report is lost, `false` one is added.
- **Self-tests**: E6.7's eight windows after one another without a clear, with the shares 0.85 and 1.15 of the limits and with 0.95 and 1.05. Found: a window whose reports differ from the expected ones.
- **Sound checkers**: both self-tests in the integer model on E17's 61 tiles x 4 chips at three ages.

## Checks
- R0: without a register fault both self-tests pass and the reports equal the integer model, every stage. R3: the independent check repeats the self-tests on the sound checkers of three tiles with a scalar model, builds the vectors of one stage again and simulates every register fault on them, and recomputes the tables. R4: every number in this Record traces to a table or the log.

## Known before the run
- E6.7's register table. In a smoke run on E17's smoke run every sound group passed both self-tests; of 263 harmful faults in the first and 333 in the second stage 1 and 8 were not found at 0.85 and 1.15, 0 and 3 at 0.95 and 1.05; in the last two stages 9 and 8 against 0 and 2.

## Record
Formal run `20261225_0938` (972 s). Independent check PASS: sound checkers of three tiles, the vectors and all 966 register faults of the array of the fourth stage, both tables. R0: without a register fault both self-tests pass and the reports equal the integer model in every stage. R4 PASS.

- **Sound checkers**: 5088 of 5088 groups pass the self-test at 0.85 and 1.15 of the limits, and as many at 0.95 and 1.05 (`sound.csv`).
- **Register faults** (`registers.csv`, 966 per stage):

| stage | harmful | suppress a report | add one | not found at 0.85/1.15 (of these suppressing) | not found at 0.95/1.05 |
|---|---|---|---|---|---|
| 1 | 362 | 82 | 296 | 10 (5) | 0 |
| 2 | 343 | 86 | 278 | 1 (1) | 0 |
| 3 | 426 | 101 | 350 | 18 (4) | 9 (2) |
| 4 | 471 | 156 | 363 | 21 (13) | 9 (9) |
| all | 1602 | 425 | 1287 | 50 (23) | 18 (11) |

- With six windows of graded strength judged one by one, 1602 of 3864 faults are harmful, against 226 of 966 in E6.7 with one strong fault in one array.
- The self-test at 0.95 and 1.05 finds 98.9 % of the harmful faults, the one at 0.85 and 1.15 96.9 %; the narrower one costs nothing in sound groups and is the one to use.
- The 18 that remain are bits of the sum of squares and of its limit, of the limit on one inference, of a coefficient and of the pipeline (`missed.csv`). Each changes the reports of a single one of the six windows: 16 with bit 5 of a converter at 1, one with bit 7 inverted once, one without a fault.
- `first` stuck at 0, not found in E6.7, is found in every stage once the reports are left to the next window to clear.
