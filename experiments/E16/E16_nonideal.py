#!/usr/bin/env python3
"""E16: the rule of E15.1, with its limits, on arrays and converters that depart from the ones
on which the limits were set: other device models, cells that did not converge, deviations common to
a column, read noise with other correlations, gain errors, compression and offsets of the converters,
a temperature change between the renewal and the use.

Run from the project root:

    python experiments/E16/E16_nonideal.py              (full run)
    python experiments/E16/E16_nonideal.py --smoke      (pipeline check, on development arrays)
    python experiments/E16/E16_nonideal.py --resume results/E16/<runstamp>

Outputs per run: results/E16/<runstamp>/{config.json, fpr.csv, detection.csv, nine.csv, spread.csv,
primary.csv, records/block_<b>.npz}, logs/E16/E16_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import OFFSETS as OFFSETS4, READS, RULES as RULES151, SPREADS, E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E16_config import CONDITIONS, LIMITS, MAIN, PRIMARY, RULES, E16Config  # noqa: E402

EXP = "E16"
DATA = ROOT / "data" / "E14"
K_B = 8.617333e-5                                                             # eV / K
NAMES = [c[0] for c in CONDITIONS]
RULE_NAMES = [r[0] for r in RULES]


# ---------------------------------------------------------------------------
# one array under a condition
# ---------------------------------------------------------------------------

class Chain(e151.Array):
    """E15's array with the departures of a condition. The devices and the read states come from the
    generators of E15, everything added from a generator of its own, so that the condition without
    departures repeats E15."""

    def __init__(self, Wb, X_learn, cond, e, e14, e9, e16, seq, extra):
        dev = MODELS[cond.get("model", e14.model)]
        super().__init__(Wb, X_learn, dev, e, e14, e9, seq)
        self.c, self.x, self.base = cond, np.random.default_rng(extra), self.rngs[0]
        self.rng = self.base
        a, x, shape = self.arr, self.x, self.arr["gp"].shape
        V = np.concatenate([Wb, self.U / (1.0 - e14.g_min)], axis=1)
        tn = e14.g_min + (1.0 - e14.g_min) * np.maximum(-V, 0.0)
        f = cond.get("shared", 0.0)
        if f:
            for g, nu, t in (("gp", "nup", a["gt_p"]), ("gn", "nun", tn)):
                z = x.standard_normal((2, shape[1]))
                mu, sd = dev.nu_params(t)
                a[g] = np.maximum(t + (a[g] - t) * math.sqrt(1.0 - f) + dev.sigma_prog(t) * math.sqrt(f) * z[0], 0.0)
                a[nu] = np.abs(mu + (a[nu] - mu) * math.sqrt(1.0 - f) + sd * math.sqrt(f) * z[1])
        if cond.get("unconverged"):
            for g in ("gp", "gn"):
                m = x.random(shape) < cond["unconverged"]
                a[g] = np.where(m, x.random(shape), a[g])
        self.gain = 1.0 + cond.get("gain", 0.0) * x.standard_normal(shape[1])
        self.ea = [e16.ea_amorphous + (e16.ea_crystalline - e16.ea_amorphous) * t + e16.ea_spread * x.standard_normal(shape)
                   for t in (a["gt_p"], tn)] if cond.get("dT") else None
        self.T0, self.dT, self.scale, self.corr = e16.T0, 0.0, 1.0, None
        self.eta = None
        self.settle()

    # ---- converters ---------------------------------------------------------
    def settle(self):
        """New converter offsets; the zero-input read that goes with them."""
        n = self.C + self.K
        s = self.c.get("offset", 0.0)
        self.off = s * self.q * self.x.standard_normal(n) if s else np.zeros(n)
        self.zero_c, self.zero_s = 0.0, 0.0
        if self.c.get("zero"):
            y = np.zeros((1, n))
            self.zero_c, self.zero_s = self.digit(y[:, self.C:], slice(self.C, None)) * (self.q * self.stp), \
                self.sums(self.digit(y[:, :self.C], slice(0, self.C)))

    def digit(self, y, col):
        """Codes of the outputs y of the columns col (all data columns or all checksum columns)."""
        ck = (col.start if isinstance(col, slice) else col) >= self.C
        v = y * (self.scale * self.gain[col])
        b = self.c.get("compress", 0.0)
        if b:
            v = v * (1.0 - b * (v / (self.q * 2 ** (self.e.adc_bits_data - 1))) ** 2)
        v = v + self.off[col]
        return e141.codes(v, self.q * self.stp, self.e.adc_bits_ck) if ck else e141.codes(v, self.q, self.e.adc_bits_data)

    # ---- devices ------------------------------------------------------------
    def read(self, t):
        dev, a, w = self.dev, self.arr, self.c.get("noise_white", 0.0)
        Gp, Gn = dev.drifted(a["gp"], a["nup"], t), dev.drifted(a["gn"], a["nun"], t)
        eta = self.rng.standard_normal((2,) + Gp.shape)
        if self.corr is None:
            self.eta = eta                                                    # the state of the probe
        elif self.corr > 0:
            eta = self.corr * self.eta + math.sqrt(1.0 - self.corr ** 2) * eta
        F, h = float(dev.read_factor(t)), math.sqrt(1.0 - w)
        S = {"Gp": Gp, "Gn": Gn, "Rp": dev.read(a["gp"], Gp, t, h * eta[0]), "Rn": dev.read(a["gn"], Gn, t, h * eta[1]),
             "vp": w * (np.abs(Gp) * dev.q_read(a["gp"]) * F) ** 2, "vn": w * (np.abs(Gn) * dev.q_read(a["gn"]) * F) ** 2}
        if self.dT:
            for ea, keys in zip(self.ea, (("Gp", "Rp", "vp"), ("Gn", "Rn", "vn"))):
                h = np.exp(-ea / K_B * (1.0 / (self.T0 + self.dT) - 1.0 / self.T0))
                S[keys[0]], S[keys[1]], S[keys[2]] = S[keys[0]] * h, S[keys[1]] * h, S[keys[2]] * h * h
        return S

    def noise(self, n, white):
        return self.x.standard_normal((n, self.C + self.K)) if self.c.get("noise_white") else None

    def analog(self, X, rd, var, z):
        return X @ rd if z is None else X @ rd + np.sqrt(np.maximum((X * X) @ var, 0.0)) * z

    def convert(self, X, S, white, z):
        y = self.analog(X, S["Rp"] - S["Rn"], S["vp"] + S["vn"], z)
        return self.digit(y[:, :self.C], slice(0, self.C)), self.digit(y[:, self.C:], slice(self.C, None))

    def healthy(self, X, S, white):
        c, s, cd, ck, z = super().healthy(X, S, white)
        return c - self.zero_c, s - self.zero_s, cd, ck, z

    def faulty(self, X, S, white, z, cd, ck, fp):
        g, m, C = fp["g"], self.m, self.C
        cg, kg = cd[:, g * m:(g + 1) * m], ck[:, g]
        out_c, out_s = np.empty((len(X), len(FAULTS))), np.empty((len(X), len(FAULTS)))
        for fi, name in enumerate(FAULTS):
            dck, dsum = np.zeros(len(X), np.int64), np.zeros(len(X), np.int64)
            if name.startswith("adc_"):
                b, v = map(int, name.split("_")[1:])
                dsum = e141.stuck_code(cg[:, fp["j1"]], b, v) - cg[:, fp["j1"]]
            else:
                for j, (rd, _, var) in e141.faulty_columns(name, S, self.arr["gt_p"], fp, C, m, self.g_min).items():
                    a = g * m + j if j < m else C + g
                    new = self.digit(self.analog(X, rd, var, None if z is None else z[:, a]), a)
                    if j < m:
                        dsum = dsum + new - cg[:, j]
                    else:
                        dck = dck + new - kg
            out_c[:, fi] = (kg + dck) * (self.q * self.stp)
            out_s[:, fi] = self.lam * self.q * (cg.sum(axis=1) + dsum)
        zc = self.zero_c if np.isscalar(self.zero_c) else self.zero_c[0, g]
        zs = self.zero_s if np.isscalar(self.zero_s) else self.zero_s[0, g]
        return out_c - zc, out_s - zs

    # ---- the checker --------------------------------------------------------
    def renew(self, t, Xl, Xt, white=False):
        """E15's renewal: the first read state is that of the probe, the second that of the test
        inferences."""
        self.settle()
        self.corr = None
        rd, first = self.read, []

        def read(age):
            S = rd(age)
            if not first:
                first.append(1)
                self.corr = self.c.get("noise_corr", (0.0, 0.0))[0]
            return S
        self.read = read
        try:
            return super().renew(t, Xl, Xt, white)
        finally:
            self.read = rd

    def magnitude(self, t):
        S = self.read(t)
        return float(np.abs(self.convert(self.p[None], S, False, self.noise(1, False))[0]).sum())

    def use(self, t, Xl, Xt, k):
        """The read state in use at age t, with the temperature change, and what the checker holds then."""
        c = self.c
        self.settle()
        self.corr, self.dT = c.get("noise_corr", (0.0, 0.0))[1], c.get("dT", 0.0)
        S = self.read(t)
        self.rng = self.x                                                     # reads added by this experiment
        self.corr = 0.0
        if c.get("rescale"):
            self.dT, self.scale = 0.0, 1.0
            ref = self.magnitude(max(t / 2.0, 1.0))                           # at the last renewal
            self.dT = c["dT"]
            for _ in range(3):                                                # the first outputs can leave the range
                self.scale *= ref / self.magnitude(t)
        if c.get("renew"):
            k = self.renew(t, Xl, Xt)
            self.settle()
        self.rng = self.base
        return S, k

    def cool(self):
        self.dT, self.scale = 0.0, 1.0


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def block_job(bi, prep, lim, e, e151c, e14, e9, e16):
    """Window decisions of the healthy groups and of the faulty group of every array of a block under
    every condition."""
    nC, nR, nT, nF = len(CONDITIONS), len(RULES), len(e16.t), len(FAULTS)
    nw = prep[f"Xe{bi}"].shape[1] // e.window
    K = prep[f"W{bi}"].shape[1] // e14.m
    rec = {"healthy": np.zeros((nC, nR, nT, e16.draws, nw, K), np.float32), "faulty": np.zeros((nC, nR, nT, e16.draws, nw, nF), np.float32),
           "ms": np.zeros((nC, nT, e16.draws, len(OFFSETS4), K)), "ms_use": np.zeros((nC, nT, e16.draws, len(OFFSETS4), K)),
           "clip": np.zeros((nC, nT, e16.draws)), "scale": np.ones((nC, nT, e16.draws))}
    for d in range(e16.draws):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xe")}
        Xl, Xt, Xe = X["Xl"][:e.n_learn], X["Xl"][e.n_learn:], X["Xe"]
        for ci, (_, cond) in enumerate(CONDITIONS):
            A = Chain(prep[f"W{bi}"].astype(np.float64), Xl, cond, e, e14, e9, e16,
                      np.random.SeedSequence([e151c.seed_base, 1, bi, d]), np.random.SeedSequence([e16.seed_base, 1, bi, d, ci]))
            fp, k0 = e15m.fault_plan(1, bi, d, A.R, A.K, A.m, e151c), None
            for ti, t in enumerate(e16.t):
                kr = A.renew(max(t / 2.0, 1.0), Xl, Xt)
                if ti == 0:
                    k0 = kr
                S, kr = A.use(t, Xl, Xt, kr)
                c, s, cd, ck, z = A.healthy(Xe, S, False)
                fc, fs = A.faulty(Xe, S, False, z, cd, ck, fp)
                rec["clip"][ci, ti, d], rec["scale"][ci, ti, d] = float(((cd == -128) | (cd == 127)).mean()), A.scale
                h = A.statistics(Xe, c, s, kr, slice(None))[e151.OI]
                rec["ms"][ci, ti, d], rec["ms_use"][ci, ti, d] = kr["ms"], A.last[e151.OI]
                f = A.statistics(Xe, fc, fs, kr, slice(fp["g"], fp["g"] + 1))[e151.OI]
                q = {"t0": e151.spreads(k0["ms"]), "renewal": e151.spreads(kr["ms"])}
                for ri, (_, o, sp, when) in enumerate(RULES):
                    oi, si = OFFSETS4.index(o), SPREADS.index(sp)
                    for part, u, div in (("healthy", h, q[when][si, oi]), ("faulty", f, q[when][si, oi, fp["g"]])):
                        a, b = e15m.window_mr(u[oi] / div, e.window)
                        rec[part][ci, ri, ti, d] = np.maximum(a / lim[si, oi, 0], np.sqrt(b / lim[si, oi, 1]))
                A.cool()
    return rec


def worker(arg):
    bi, e, e151c, e14, e16, run_dir = arg
    run_dir = Path(run_dir)
    out = run_dir / "records" / f"block_{bi}.npz"
    if out.exists():
        return bi, 0.0
    t0 = time.perf_counter()
    prep = np.load(run_dir / "partial" / "prep.npz")
    rec = block_job(bi, prep, read_limits(), e, e151c, e14, E9Config(), e16)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return bi, time.perf_counter() - t0


def read_limits():
    """E15.1's limits for a constant read state (spreads x offsets x 2)."""
    out = np.zeros((len(SPREADS), len(OFFSETS4), 2))
    with open(ROOT / LIMITS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["read"] == "state":
                out[SPREADS.index(r["spread"]), OFFSETS4.index(r["offset"])] = float(r["running_sum"]), float(r["sum_of_squares"])
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, e, e16, nb):
    Z = [dict(np.load(run_dir / "records" / f"block_{b}.npz")) for b in range(nb)]
    bt = e15m.Boot(nb, dataclasses.replace(e, seed_base=e16.seed_base, n_boot=e16.n_boot))
    n, k0 = 1001, 100                                                         # steps of a hundredth of the limit
    rows_f, rows_d, rows_9, rows_s, held, nine = [], [], [], [], {}, {}
    for ci, ri, ti in np.ndindex(len(CONDITIONS), len(RULES), len(e16.t)):
        key = (NAMES[ci], RULE_NAMES[ri], e16.t[ti])
        base = {"condition": key[0], "rule": key[1], "t_rel": key[2]}
        H = e15m.hist([e15m.as_codes(z["healthy"][ci, ri, ti], "mr") for z in Z], n)
        HW = bt.W @ H
        w = e15m.share(HW, np.full(len(HW), k0), np.zeros(len(HW)))
        k, g = e15m.exact(HW, e16.alpha_window)
        held[key] = w
        a = bt.ci(w)
        rows_f.append({**base, "window_rate": a[0], "window_rate_lo": a[1], "window_rate_hi": a[2],
                       "window_rate_block_max": float((H[:, k0:].sum(axis=1) / H.sum(axis=1)).max()),
                       "k_matched": int(k[0]), "g_matched": float(g[0])})
        parts = []
        for fi, fault in enumerate(FAULTS):
            G = bt.W @ e15m.hist([e15m.as_codes(z["faulty"][ci, ri, ti][..., fi], "mr") for z in Z], n)
            pm, ph = e15m.share(G, k, g), e15m.share(G, np.full(len(G), k0), np.zeros(len(G)))
            if fault in e15m.HARM:
                parts.append((pm, ph))
            a, b = bt.ci(pm), bt.ci(ph)
            rows_d.append({**base, "fault": fault, "power": a[0], "power_lo": a[1], "power_hi": a[2],
                           "power_t0_limits": b[0], "power_t0_limits_lo": b[1], "power_t0_limits_hi": b[2]})
        nine[key] = [np.mean([p[i] for p in parts], axis=0) for i in (0, 1)]
        a, b = bt.ci(nine[key][0]), bt.ci(nine[key][1])
        dif = bt.ci(nine[key][0] - nine[("base",) + key[1:]][0])
        rows_9.append({**base, "power": a[0], "power_lo": a[1], "power_hi": a[2], "power_t0_limits": b[0], "power_t0_limits_lo": b[1],
                       "power_t0_limits_hi": b[2], "power_minus_base": dif[0], "power_minus_base_lo": dif[1], "power_minus_base_hi": dif[2]})
    for ci, ti, oi in np.ndindex(len(CONDITIONS), len(e16.t), len(OFFSETS4)):
        use = [z["ms_use"][ci, ti, :, oi].mean(axis=1) for z in Z]                 # mean squares of the arrays
        ratio = np.sqrt(np.concatenate([u / z["ms"][ci, ti, :, oi].mean(axis=1) for u, z in zip(use, Z)]))
        over = np.sqrt(np.concatenate([u / z["ms_use"][0, 0, :, 0].mean(axis=1) for u, z in zip(use, Z)]))
        rows_s.append({"condition": NAMES[ci], "t_rel": e16.t[ti], "offset": OFFSETS4[oi], "spread_over_measured": float(np.median(ratio)),
                       "spread_over_measured_p90": float(np.quantile(ratio, 0.9)), "spread_over_residual_of_base_at_t0": float(np.median(over)),
                       "scale": float(np.median([z["scale"][ci, ti] for z in Z])), "clip_max": float(max(z["clip"][ci, ti].max() for z in Z))})
    tp = e16.t_primary
    claims = [(f"P{i + 1}", f"windows of healthy groups reported with the limits of E15.1, {MAIN} - 0.01, condition {c}, t/t0 = {tp:g}",
               held[(c, MAIN, tp)] - 0.01) for i, c in enumerate(PRIMARY)]
    p = [bt.test(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    for name, rows in (("fpr", rows_f), ("detection", rows_d), ("nine", rows_9), ("spread", rows_s), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_f, rows_9, prim


def compare_e151(run_dir, nb, e16):
    """R0: the condition without departures against the records of E15.1."""
    src = (ROOT / LIMITS).parent / "records"
    if not (src / "fresh_0.npz").exists():
        return None
    ti = [E151Config().t.index(t) for t in e16.t]
    names = [r[0] for r in RULES151]
    same = [(i, names.index(n)) for i, n in enumerate(RULE_NAMES) if n in names]
    bad = tot = 0
    for b in range(nb):
        mine, ref = np.load(run_dir / "records" / f"block_{b}.npz"), np.load(src / f"fresh_{b}.npz")
        for part in ("healthy", "faulty"):
            x, y = mine[part][0][[i for i, _ in same]], ref[part][READS.index("state")][np.ix_([j for _, j in same], ti)][:, :, :e16.draws]
            tot, bad = tot + x.size, bad + int((x != y).sum())
    return tot, bad


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E16")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e151c, e14, e9, e16 = E15Config(), E151Config(), E14Config(), E9Config(), E16Config()
    if args.smoke:
        e14, e151c = dataclasses.replace(e14, blocks_per_layer=1), dataclasses.replace(e151c, seed_base=20261247)
        e = dataclasses.replace(e, seed_base=20261249, eval_runs=(2, 1000))
        e16 = dataclasses.replace(e16, seed_base=20261248, draws=2, t=(1.0, 1e4), n_boot=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E16/E16_nonideal.py", "E16/E16_config.py", "E16/E16_protocol.md", "E16/independent/e16_check.py",
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py",
        "E14/E14_config.py", "E11/E11_false_alarm_control.py", "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py",
        "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [ROOT / LIMITS]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E16: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16": dataclasses.asdict(e16), "e15_1": dataclasses.asdict(e151c), "e15": dataclasses.asdict(e), "e14": dataclasses.asdict(e14), "conditions": CONDITIONS,
                                  "rules": RULES, "main": MAIN, "primary": PRIMARY, "limits": LIMITS, "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, runstamp)
            return 1
        log.info("%s run %s resumed", EXP, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d conditions, %d rules, %d ages)", EXP, runstamp, args.smoke,
                 len(CONDITIONS), len(RULES), len(e16.t))
        snap = io_utils.config_snapshot(e16, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    pj = run_dir / "partial" / "prep.json"
    if not pj.exists():
        arrs, meta = e15m.prepare(0, e, e14) if args.smoke else e151.prepare(e151c, e14, e)
        np.savez(run_dir / "partial" / "prep.npz", **arrs)
        pj.write_text(json.dumps(meta), encoding="utf-8")
        log.info("inputs ready: %d blocks (%.0f s)", len(meta["blocks"]), time.perf_counter() - t0)
    nb = len(json.loads(pj.read_text(encoding="utf-8"))["blocks"])
    with mp.get_context("fork").Pool(e16.workers, maxtasksperchild=1) as pool:
        for i, (b, sec) in enumerate(pool.imap_unordered(worker, [(b, e, e151c, e14, e16, str(run_dir)) for b in range(nb)])):
            if (i + 1) % 5 == 0 or i + 1 == nb:
                log.info("block %d done (%.0f s); %d of %d, %.0f s since the start", b, sec, i + 1, nb, time.perf_counter() - t0)
    rows_f, rows_9, prim = tables(run_dir, e, e16, nb)
    prep = np.load(run_dir / "partial" / "prep.npz")
    again, old = block_job(nb - 1, prep, read_limits(), e, e151c, e14, e9, e16), np.load(run_dir / "records" / f"block_{nb - 1}.npz")
    log.info("R2: the last block computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    if not args.smoke:
        r0 = compare_e151(run_dir, nb, e16)
        log.info("R0: condition base against E15.1's records: %s", "records of E15.1 not here" if r0 is None else f"{r0[0]} window values, {r0[1]} differ")
    for r, q in zip(rows_f, rows_9):
        if r["rule"] == MAIN and r["t_rel"] == e16.t_primary:
            log.info("%s: windows reported %.4f (%.4f to %.4f), largest block %.4f; nine faults, matched windows %.3f, minus base %+.3f "
                     "(%+.3f to %+.3f)", r["condition"], r["window_rate"], r["window_rate_lo"], r["window_rate_hi"], r["window_rate_block_max"],
                     q["power"], q["power_minus_base"], q["power_minus_base_lo"], q["power_minus_base_hi"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
