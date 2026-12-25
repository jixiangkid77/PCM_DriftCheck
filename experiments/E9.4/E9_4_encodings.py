#!/usr/bin/env python3
"""E9.4: mean and spread of the residual of a sound array with the bias mapping, the differential pair and sign-magnitude, and
sign devices that drift across their reference, under the measured device statistics.

Run from the project root:

    python experiments/E9.4/E9_4_encodings.py              (full run)
    python experiments/E9.4/E9_4_encodings.py --smoke      (pipeline check)

Outputs per run: results/E9.4/<runstamp>/{config.json, residual.csv, sign.csv, edge.csv, records/arrays.npz},
logs/E9.4/E9.4_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import start  # noqa: E402
from E9_4_config import E94Config  # noqa: E402

EXP = "E9.4"
INPUTS = ("experiments/E9.4/E9_4_encodings.py", "experiments/E9.4/E9_4_config.py", "experiments/E9.4/E9_4_protocol.md", "experiments/E9.4/independent/e94_check.py", "src/pcm_drift/devices.py")
SIGN_RULES = (("reference_device", 0), ("time_aware", 0), ("reference_device", 1), ("time_aware", 1))              # threshold, pair of levels


class Devices:
    """Devices with their own programming and drift draws, read once per age."""

    def __init__(self, dev, g, rng):
        self.dev, self.gp = dev, dev.program(g, rng.standard_normal(g.shape))
        self.nu = dev.drift_nu(g, rng.standard_normal(g.shape))

    def read(self, t, rng):
        return self.dev.read(self.gp, self.dev.drifted(self.gp, self.nu, t), t, rng.standard_normal(self.gp.shape))


def threshold(dev, levels, t):
    """Geometric mean of the two programmed sign levels, lowered over the age like the upper one."""
    return np.sqrt(levels[0] * levels[1]) * t ** -float(dev.nu_params(levels[0])[0])


def one_array(a, e, T):
    """Per encoding, checksum scale and age: sum and sum of squares of the residual over inputs and groups, in units of weight
    times input; per rule and age: flipped sign devices and groups that hold one."""
    dev, K, s = MODELS[e.model], e.C // e.m, 1.0 - e.g_min
    r_w, r_dev, r_read, r_in = (np.random.default_rng(x) for x in np.random.SeedSequence([e.seed_base, a]).spawn(4))
    W = np.clip(r_w.normal(0.0, e.sigma_w, (e.R, e.C)), -1, 1)
    U = np.concatenate([np.clip(c * W.reshape(e.R, K, e.m).mean(axis=2), -1, 1) for c in e.c_grid], axis=1)
    V, X = np.concatenate([W, U], axis=1), r_in.random((e.n_inputs, e.R))
    bias = Devices(dev, np.concatenate([e.g_min + s * (1 + V) / 2, np.full((e.R, 1), e.g_min + s / 2)], axis=1), r_dev)
    pos, neg = (Devices(dev, e.g_min + s * np.maximum(v, 0), r_dev) for v in (V, -V))
    mag = Devices(dev, e.g_min + s * np.abs(V), r_dev)
    sig = [(Devices(dev, np.where(V >= 0, hi, lo), r_dev), Devices(dev, np.array([mid]), r_dev)) for hi, lo, mid in e.sign_levels]
    total, square = np.zeros((3, len(e.c_grid), len(T))), np.zeros((3, len(e.c_grid), len(T)))
    flips, held = np.zeros((len(SIGN_RULES), len(T)), int), np.zeros((len(SIGN_RULES), len(T)), int)
    one = np.r_[np.arange(e.C), np.arange(e.C, e.C + K)]                                                  # data columns and checksum columns of scale 1
    for i, t in enumerate(T):
        B, P, N, M = (x.read(t, r_read) for x in (bias, pos, neg, mag))
        S = [(x.read(t, r_read), y.read(t, r_read)[0]) for x, y in sig]
        for ri, (rule, lv) in enumerate(SIGN_RULES):
            positive = S[lv][0] > (S[lv][1] if rule == "reference_device" else threshold(dev, e.sign_levels[lv], t))
            bad = (positive != (V >= 0))[:, one]
            flips[ri, i] = bad.sum()
            held[ri, i] = (bad[:, :e.C].reshape(e.R, K, e.m).any(axis=(0, 2)) | bad[:, e.C:].any(axis=0)).sum()
        L = ((B[:, :-1] - B[:, -1:]) / (s / 2), (P - N) / s, (M - e.g_min) / s * np.where(positive, 1, -1))          # signs of the last rule
        for k, val in enumerate(L):
            data = val[:, :e.C].reshape(e.R, K, e.m).mean(axis=2)
            for ci, c in enumerate(e.c_grid):
                r = X @ (val[:, e.C + ci * K:e.C + (ci + 1) * K] - c * data)
                total[k, ci, i], square[k, ci, i] = r.sum(), (r ** 2).sum()
    return total, square, flips, held


def edge(share, T, level):
    """Age at which the running maximum of a share reaches the level, interpolated in log t; inf if it does not."""
    y, x = np.maximum.accumulate(share, axis=-1), np.log10(T)
    out = np.full(y.shape[:-1], np.inf)
    for k in np.ndindex(out.shape):
        j = int(np.argmax(y[k] >= level))
        if y[k][j] >= level:
            out[k] = T[0] if j == 0 else 10 ** (x[j - 1] + (level - y[k][j - 1]) / (y[k][j] - y[k][j - 1]) * (x[j] - x[j - 1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.4")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    e = E94Config()
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, n_arrays=30, n_inputs=200, n_boot=200)
    T, K, n = [10.0 ** (k / 2) for k in range(e.half_decades + 1)], e.C // e.m, e.n_arrays
    h0 = net14.file_hashes([ROOT / x for x in INPUTS])
    plan = json.loads(json.dumps({"e9_4": dataclasses.asdict(e), "encodings": ("bias", "pair", "sign_magnitude"), "sign_rules": SIGN_RULES, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"3 encodings, {n} arrays, {len(T)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    rec = []
    for a in range(n):
        rec.append(one_array(a, e, T))
        if (a + 1) % 100 == 0:
            log.info("%d of %d arrays, %.0f s", a + 1, n, time.perf_counter() - t0)
    total, square, flips, held = (np.stack(x) for x in zip(*rec))
    np.savez_compressed(run_dir / "records" / "arrays.npz", total=total, square=square, flips=flips, held=held)
    pick = np.random.default_rng(np.random.SeedSequence([e.seed_base, 0, 1])).integers(0, n, (e.n_boot, n))
    count = np.stack([np.ones(n)] + [np.bincount(p, minlength=n) for p in pick]) / n                      # row 0: every array once
    ends = lambda v: tuple(np.quantile(v[1:], [round((1 - e.level) / 2, 6), round((1 + e.level) / 2, 6)], method="inverted_cdf"))  # noqa: E731
    mean = np.tensordot(count, total, 1) / (e.n_inputs * K)
    spread = np.sqrt(np.tensordot(count, square, 1) / (e.n_inputs * K) - mean ** 2)
    rows = []
    for k, enc in enumerate(("bias", "pair", "sign_magnitude")):
        for ci, c in enumerate(e.c_grid):
            for i, t in enumerate(T):
                row = {"encoding": enc, "c": c, "t_rel": t}
                for name, v in (("mean", mean[:, k, ci, i]), ("spread", spread[:, k, ci, i]), ("mean_over_spread", mean[:, k, ci, i] / spread[:, k, ci, i])):
                    row[name], row[name + "_lo"], row[name + "_hi"] = (v[0], *ends(v))
                rows.append(row)
    net14.write_csv(run_dir / "residual.csv", rows)
    per_cell, per_group = np.tensordot(count, flips, 1) / (e.R * (e.C + K)), np.tensordot(count, held, 1) / K
    rows = []
    for ri, (rule, lv) in enumerate(SIGN_RULES):
        for i, t in enumerate(T):
            rows.append({"rule": rule, "levels": "{} {}".format(*e.sign_levels[lv]), "t_rel": t, "devices_flipped": per_cell[0, ri, i], "devices_lo": ends(per_cell[:, ri, i])[0], "devices_hi": ends(per_cell[:, ri, i])[1],
                         "groups_with_one": per_group[0, ri, i], "groups_lo": ends(per_group[:, ri, i])[0], "groups_hi": ends(per_group[:, ri, i])[1]})
    net14.write_csv(run_dir / "sign.csv", rows)
    at = edge(per_group, T, e.contamination)
    net14.write_csv(run_dir / "edge.csv", [{"rule": rule, "levels": "{} {}".format(*e.sign_levels[lv]), "groups_with_one": e.contamination, "t_rel": at[0, ri], "lo": ends(at[:, ri])[0], "hi": ends(at[:, ri])[1]}
                                         for ri, (rule, lv) in enumerate(SIGN_RULES)])
    log.info("R2: array 0 computed again, every record equal: %s", all(np.array_equal(x, y[0]) for x, y in zip(one_array(0, e, T), (total, square, flips, held))))
    dec = range(0, len(T), 2)
    for k, enc in enumerate(("bias", "pair", "sign_magnitude")):
        for ci, c in enumerate(e.c_grid):
            log.info("%s, c = %d, t/t0 = 10^0 to 10^%d: mean %s, spread %s", enc, c, len(T) // 2, " ".join(f"{mean[0, k, ci, i]:+.3f}" for i in dec), " ".join(f"{spread[0, k, ci, i]:.3f}" for i in dec))
    for ri, (rule, lv) in enumerate(SIGN_RULES):
        log.info("sign, levels %g and %g, %s: devices flipped %s; groups with one %s; %.1f %% of the groups at t/t0 = %.4g (%.4g to %.4g)", *e.sign_levels[lv][:2], rule, " ".join(f"{per_cell[0, ri, i]:.2e}" for i in dec),
                 " ".join(f"{per_group[0, ri, i]:.4f}" for i in dec), 100 * e.contamination, at[0, ri], *ends(at[:, ri]))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
