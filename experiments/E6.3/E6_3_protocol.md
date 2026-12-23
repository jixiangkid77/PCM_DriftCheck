# E6.3 protocol: the block-aware band in hardware, a writable band table

Plan: `experiments/E6.3/E6_3_config.py`; code: `experiments/E6.3/E6_3_block_band.py`; RTL: `rtl/E6.3/pwl_band_rf.v`, `rtl/E6.3/checker_top_rf.v`, `rtl/E6.3/pwl_band_rf2.v`, `rtl/E6.3/checker_top_rf2.v`; testbench: `tb/E6.3/tb_checker_top_rf.v`; independent check: `experiments/E6.3/independent/e63_check.py`. Inputs: E14's formal run 20261221_0007 (blocks, records), E14's code and data, E11's laws, E6.4's 8-bit design (run 20261220_1914), E6.1's checker (control).

## Why
- E14: on a trained network the band keeps its false-alarm rate only when rho(t) comes from the block's own weights and calibration inputs (`bandw_direct`, at most 1.41 % upper bound); with E11's rho(t) of the synthetic arrays it reaches 2.67 %. E6's checker stores one band in a case table. A block-aware band needs a table per array, written after programming. This experiment measures what that costs and whether the evaluator keeps the band within E6's error target.
- The input-normalized band of the plan (an accumulator of x^2 and a scaling of the band) is not built: on E14's blocks it exceeded the criterion (`innormcal_direct` up to 3.62 %).

## Definitions
- **Band per block**: f(t) = theta0_code rho_w(t) 2^FB, theta0_code = 13 (E6.4's 8-bit design `b8_pwl`), rho_w(t) E14's block-aware rho of the direct readout with one read state per time point, computed with E14's formula from E11's laws on 129 points uniform in ln t over t/t0 = 1 ... 10^6 (and the decades). All 70 blocks of both networks.
- **Tables**: 2^NSL segments uniform in ln t (NSL = 3, 4, 5), node values rounded, base = node k, dlt = node k+1 - node k (signed); FB = 3 (E6) and 5 fraction bits; 8 fraction bits of the position inside a segment (E6). Evaluation f_hw = base[seg] + floor(dlt[seg] u / 256), E6's integer model.
- **Error**: per block and table, the largest |f_hw - f| / f over the 129 points; E6's predicted change of the false-alarm rate 2 phi(z0) z0 eps (z0 the two-sided 1 % point); E6's target eps <= 2 %. The shared table: the largest |rho_E11 / rho_w - 1| of a block (E11's `band_direct` rho against the block's own).
- **RTL**: `pwl_band_rf` stores {base, dlt} per segment in registers written one segment per clock; `pwl_band_rf2` stores the 2^NSL + 1 node values and forms dlt as the difference of two reads, bit-identical to `pwl_band_rf`. Both drive E6's `drift_checker` (8-bit codes, m = 16, c = 1).
- **Vectors**: three tables per network (the first, middle and last block), 32 and 8 segments, FB = 3 and 5, both table forms: every (segment, position) code with random column codes (data in [-4, 4], checksum in [-3, 3], `SeedSequence([20261239, 1])`); expected r_abs, f and alarm from the integer model.
- **Synthesis**: yosys with sky130_fd_sc_hd (typical corner), E6.1's script; the E6.1 checker (control), the checker with each table form, and each table alone, for NSL = 3, 4, 5 and FB = 3, 5; OpenSTA at a 10 ns clock, zero I/O delay, for the checkers.

## Checks and gates
- R0a: rho_w at the decades equals E14's records (`rho_w`) of every block.
- R0b: the control reproduces E6.1 (790 cells, 7333.2832 um2, worst slack 3.028 ns).
- G1: zero mismatches of the RTL against the integer model in every simulation.
- G2: 32-segment tables within 2 % on every block, per FB.
- R3: the independent check rebuilds rho_w of a subset of blocks, every table and error from rho_w, the expected values of every vector file, reruns the simulations, and reads every area and timing value from the synthesis logs, rerunning the control.
- R4: every number in this Record traces to a table, a log or a report.

## Known before the freeze
- Smoke run (4 blocks per network, coarser laws, 33 points, 64 vectors per table): G1 0 mismatches in all 8 simulations; R0b equal. Area of the table alone at 32 segments: 12637 GE (FB 3, {base, dlt}) and 8549 GE (node only), against 1953.7 GE for the whole E6.1 checker; at 8 segments 4158 and 3380 GE. Shared by the 8 groups of an array: 1580 and 1069 GE per group at 32 segments, 520 and 423 GE at 8. The node-only form misses the 10 ns clock (worst slack -0.30 to -6.91 ns; its two reads and the subtraction are in the path), the {base, dlt} form meets it (+0.12 to +1.55 ns) except at 16 segments with FB 5 (-0.028 ns). With FB = 3 the rounding of the node values alone is about 1 % of the band (theta0_code 2^3 = 104 units at t0), with FB = 5 about 0.24 %.

## Record
- Formal run `20261221_1430` (frozen at commit 43804c1), 888 s in one segment (laws at 135 time points 688 s). Outputs in `results/E6.3/20261221_1430/`, log `logs/E6.3/E6.3_20261221_1430.log`. The smoke run of the frozen code (`20261221_1425_smoke`) and its check passed.
- R0a: rho_w at the decades equals E14's records for all 140 blocks (largest relative difference 0). R0b: the control gives 790 cells, 7333.2832 um2 and a worst slack of 3.028 ns, as E6.1. G1: 0 mismatches in all 8 simulations (49152 vectors at 32 segments, 12288 at 8; both table forms, FB 3 and 5). R4 PASS.
- R3 (`e63_check.py`): 64 items agree, 0 differ: PASS.
- rho_w over t/t0 = 1 ... 10^6: 0.662 to 1.777 (hwa), 0.448 to 1.000 (plain). The shared table (E11's rho) is off from a block's own band by up to 60.4 % (median 45.3 %; hwa median 9.6 %, plain 50.3 %).
- Largest table error over the blocks (median), 8, 16 and 32 segments:
  - FB 3: 2.62 % (1.72), 2.58 % (1.67), 2.17 % (1.53); above 2 % in 33, 52 and 30 of the 140 blocks, all of the plain network, whose band falls to 0.45 theta0 and so to 47 units of 1/8 code: G2 not met;
  - FB 5: 1.73 % (0.53), 0.65 % (0.41), 0.63 % (0.37); no block above 2 %, predicted change of the false-alarm rate at most 0.13, 0.048 and 0.047 percentage points: G2 met.
- Area (sky130_fd_sc_hd, typical corner) and worst slack at 10 ns, checker with the table / the table alone / the table per group when an array's 8 groups share it, against the E6.1 checker (1953.7 GE, +3.028 ns):
  - {base, dlt}, FB 3: 8 segments 5487.0 / 4157.7 / 519.7 GE (+0.959 ns); 16: 8372.0 / 7045.0 / 880.6 GE (+1.550 ns); 32: 13966.3 / 12637.0 / 1579.6 GE (+0.402 ns);
  - {base, dlt}, FB 5: 8 segments 5953.3 / 4624.3 / 578.0 GE (+0.124 ns); 16: 9201.7 / 7874.0 / 984.2 GE (-0.028 ns); 32: 15429.7 / 14089.7 / 1761.2 GE (+0.162 ns);
  - node only, FB 3: 8 segments 4751.7 / 3380.3 / 422.5 GE (-0.296 ns); 16: 6485.7 / 5156.7 / 644.6 GE (-2.238 ns); 32: 9842.3 / 8549.3 / 1068.7 GE (-3.693 ns);
  - node only, FB 5: 8 segments 5102.0 / 3771.0 / 471.4 GE (-2.487 ns); 16: 7081.7 / 5752.0 / 719.0 GE (-3.016 ns); 32: 10802.0 / 9639.0 / 1204.9 GE (-6.911 ns).
- The cheapest table within E6's 2 % target and the 10 ns clock is 8 segments with FB 5 in the {base, dlt} form: largest error 1.73 %, 578 GE per group (30 % of the E6.1 checker), slack +0.124 ns. The node-only form saves 18 to 32 % of the table but its two reads and the subtraction miss the clock without a pipeline register, which is not evaluated here.
- The vector files (`rtl/*.hex`) are not in the history; they are attached to the releases of this repository with the other records.
