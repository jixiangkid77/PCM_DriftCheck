"""Pooled calibration values of one E3.2 configuration around the linear quantile position.

The calibration statistic of the plain class at t0 is |r| (s = 1 at t0), r rounded
to float32, pooled over N inferences, K groups and the 500 calibration arrays of
E3.1. The script prints theta (numpy, linear), the sorted values at the ranks
around floor(level (n - 1)) and how many values lie strictly above theta and how
many equal it.

usage: python -B experiments/E3.2/independent/quantile_tie.py --conf 0.04,8,1 \
           [--out results/E3.2/<runstamp>/quantile_tie.txt]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), *map(str, sorted((ROOT / "experiments").glob("E*")))]

from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
import E3_1_backtest_scale as e31b  # noqa: E402


def pooled(sig, m, c):
    """Sorted pooled calibration values of a configuration of encoding b."""
    cfg, e3, e31 = E1Config(), E3Config(), E31Config()
    vals = []
    for a in range(e31.n_cal):
        state, layout, X = e31b.build_array("b", sig, m, c, a, e31.branch_cal_device,
                                            e31.branch_cal_inputs, cfg, e3, e31.n_mvm)
        u0 = e31b.array_stats(state, layout, X, [1.0], cfg, True, [0.0])[0][0]
        vals.append(np.abs(u0).ravel())
    return np.sort(np.concatenate(vals))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conf", required=True, help="sigma_nu,m,c of encoding b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sig, m, c = (float(v) for v in args.conf.split(","))
    m, c = int(m), int(c)
    v = pooled(sig, m, c)
    n = v.size
    level = 1.0 - E3Config().fpr0
    theta = float(np.quantile(v, level))
    k = int(math.floor(level * (n - 1)))
    lines = [
        f"configuration: encoding b, sigma_nu {sig:g}, m {m}, c {c}, ratio readout, plain class, t0",
        f"pooled values n = {n}; theta (numpy quantile, linear, level {level:g}) = {theta!r}",
        f"rank k = floor(level (n - 1)) = {k}; without ties n - k - 1 = {n - k - 1} values lie above theta",
    ]
    for j in range(k - 1, k + 3):
        lines.append(f"sorted value at rank {j}: {float(v[j])!r}")
    lines.append(f"values strictly above theta: {int((v > theta).sum())}; values equal to theta: {int((v == theta).sum())}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
