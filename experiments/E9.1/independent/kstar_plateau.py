"""The window threshold k*(n) of E9.1 for one row of detection.csv, around its value.

k*(n) is the smallest k with mean_a P(Bin(n, f_a) >= k) <= alpha, f_a the fault-free
alarm rate of the affected groups of instance a. When a few instances have rates far
above the others, each contributes almost exactly 1 / A to the mean over a range of k,
and the mean equals alpha to within the rounding of a double over that range. The
script prints, for k around the threshold, the mean as the run forms it (numpy mean of
scipy's binomial tails) and the difference A (mean - alpha) summed term by term: the
tails of the low-rate instances minus the lower tails of the high-rate ones, each from
scipy and added with math.fsum.

usage: python -B experiments/E9.1/independent/kstar_plateau.py --run results/E9.1/<runstamp> \
           --conf hermes1_gmin0_m16_c1 --readout direct --datapath analog --cls F10_data_dnu0.1 \
           --t 100 --n 1000 [--out results/E9.1/<runstamp>/kstar_plateau.txt]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--readout", required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--N", type=int, default=2000, help="inferences per time point")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    z = np.load(Path(args.run) / "records" / f"{args.conf}.npz")
    names = [str(x) for x in z["class_names"]]
    fields = [str(x) for x in z["fields"]]
    t_rel = [float(x) for x in z["t_rel"]]
    rec = z[f"rec_{args.readout}_{args.datapath}"]
    N = args.N
    f = rec[names.index(args.cls), :, t_rel.index(args.t), fields.index("fault_free")] / N
    A, n, alpha = len(f), args.n, args.alpha
    hi = f > 0.3
    lines = [f"{args.conf}, {args.readout}, {args.datapath}, {args.cls}, t/t0 {args.t:g}, n {n}, alpha {alpha:g}",
             f"instances {A}; fault-free rates above 0.3: {int(hi.sum())} ({', '.join(f'{x:.4f}' for x in np.sort(f[hi]))})",
             "k   mean of the tails (as the run)   A (mean - alpha) summed term by term"]
    k_run = k_sum = None
    for k in range(max(1, n // 4), n + 1):
        sf = binom.sf(k - 1, n, f)
        m = float(np.mean(sf))
        d = (float(hi.sum()) - alpha * A) + math.fsum(binom.sf(k - 1, n, f[~hi]).tolist()) - \
            math.fsum(binom.cdf(k - 1, n, f[hi]).tolist())
        if k_run is None and m <= alpha:
            k_run = k
        if k_sum is None and d <= 0.0:
            k_sum = k
        if k_run is not None and k_sum is not None and k > max(k_run, k_sum) + 2:
            break
        if m < 2 * alpha:
            lines.append(f"{k:4d}  {m!r:28s}  {d:+.3e}")
    lines.append(f"smallest k with the mean at most alpha: {k_run}; with the term-by-term difference at most 0: {k_sum}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
