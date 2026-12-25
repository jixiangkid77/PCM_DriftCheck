#!/usr/bin/env python3
"""E17.2: centre and width of the tolerance band in the running network, on new chips.

Run from the project root:

    python experiments/E17.2/E17_2_band_width.py              (full run)
    python experiments/E17.2/E17_2_band_width.py --smoke      (pipeline check: two chips, two ages, few images)
    python experiments/E17.2/E17_2_band_width.py --resume results/E17.2/<runstamp>

Needs the run of E17 with its records and input codes. Outputs per run: results/E17.2/<runstamp>/{config.json, spread.csv,
rates.csv, detection.csv, nine.csv, accuracy.csv, primary.csv, records/*.npz}, logs/E17.2/E17.2_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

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
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS, OFFSETS as ALL_OFFSETS  # noqa: E402
from E15_rule_design import var_parts  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E17_RUN, E172Config, MAIN, OFFSETS, RULES  # noqa: E402

EXP = "E17.2"
OI = [ALL_OFFSETS.index(o) for o in OFFSETS]
HARM = e17.HARM                                              # E15's nine faults
_D = _LAW = None


# ---------------------------------------------------------------------------
# the variance law of one tile
# ---------------------------------------------------------------------------

class Law:
    """Variance of the residual of a tile at every age: per row the mean and the variance of the defect given the stored values
    (E9's law on E11's tables), summed over the inputs X; the rounding of the converters; with a probe the spread between a read at
    the renewal and one in another read state at the age, from modelled arrays."""

    def __init__(self, Wb, p, q, laws, ages, draws, e14, e15, e9, seq):
        m, lam = e14.m, e14.c / e14.m
        R, C = Wb.shape
        K, dev = C // m, MODELS[e14.model]
        w3 = Wb.reshape(R, K, m)
        U, v = np.clip(lam * w3.sum(axis=2), -1.0, 1.0), laws["v"]
        self.p, self.q2 = p, q ** 2 * ((2.0 ** (e15.adc_bits_data - e15.adc_bits_ck)) ** 2 + lam ** 2 * m) / 12.0
        self.rows = [(np.interp(U, v, h) - lam * np.interp(w3, v, h).sum(axis=2), var_parts(ve, v, w3, U, lam, 1, False)) for h, ve in zip(laws["h"], laws["ve"])]
        d2 = np.zeros((len(ages), draws))
        for d in range(draws):
            rd, rr = [np.random.default_rng(s) for s in np.random.SeedSequence([*seq, d]).spawn(2)]
            a = net14.program_block(Wb, dev, e14.g_min, m, e14.c, rd, e9.g_ref)

            def residual(t):
                gp, gn = dev.drifted(a["gp"], a["nup"], t), dev.drifted(a["gn"], a["nun"], t)
                n = rr.standard_normal((2,) + gp.shape)
                y = p @ (dev.read(a["gp"], gp, t, n[0]) - dev.read(a["gn"], gn, t, n[1]))
                return y[C:] - lam * y[:C].reshape(K, m).sum(axis=1)

            for ti, t in enumerate(ages):
                d2[ti, d] = ((residual(t) - residual(max(t / 2.0, 1.0))) ** 2).mean()
        self.d2 = d2.mean(axis=1)

    def variance(self, X, ti, probe):
        mu, va = self.rows[ti]
        a = X.sum(axis=1) / self.p.sum()
        Z = X - a[:, None] * self.p[None] if probe else X
        a2 = float((a * a).mean()) if probe else 0.0
        return float(((Z @ mu) ** 2).mean() + ((Z * Z) @ va).mean()) + a2 * self.d2[ti] + self.q2 * (1.0 + a2)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def chip_job(c, blocks, e, e17c, e15):
    """Inputs of the tiles from chip c at every renewal and in use, and the predictions."""
    D = _D
    store, use = D.images["use"]
    ps = e17.positions(D, blocks, (e.seed_base, 4, c), (e15.n_learn + e15.n_test, 1), len(store))
    pu = e17.positions(D, blocks, (e.seed_base, 7, c), e15.eval_runs, len(use))
    chip, out = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c)), {}
    for ti, t in enumerate(e.t):
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        X, _ = e17.run_images(D, store, blocks, ps, chip, gain)
        out.update({f"store_{ti}_{i}": x for i, x in enumerate(X)})
        chip.at(t, 2 + 2 * ti)
        X, out[f"pred_{ti}"] = e17.run_images(D, use, blocks, pu, chip, gain)
        out.update({f"use_{ti}_{i}": x for i, x in enumerate(X)})
    return out


def shrunk(ms):
    """Spread per group: root of the mean of the array's and the group's mean square (E15.1)."""
    return np.sqrt(0.5 * (ms.mean(axis=-1, keepdims=True) + ms))


def tile(bi, blocks, run17, e15, e14):
    b = blocks[bi]
    return _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]], np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0


def law_factors(law, stores):
    """Width of the law over that of t0: (centre, inputs of t0 or of the last renewal, age)."""
    out = np.ones((2, 2, len(stores)))
    for o in range(2):
        v0 = law.variance(stores[0], 0, bool(o))
        for ti, X in enumerate(stores):
            out[o, 0, ti], out[o, 1, ti] = law.variance(stores[0], ti, bool(o)) / v0, law.variance(X, ti, bool(o)) / v0
    return np.sqrt(out)


def array_job(bi, blocks, e, e17c, e15, e14, run17, run_dir):
    """Window statistics with the width measured at t0, for both centres, of the healthy groups and of the group with a fault, and
    the factors of the other widths."""
    Wb, Xd = tile(bi, blocks, run17, e15, e14)
    K, w, nw = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    nT, law = len(e.t), None
    H, F = np.zeros((2, nT, e.chips, nw, K, 3), np.float32), np.zeros((2, nT, e.chips, nw, len(FAULTS), 3), np.float32)
    ms, rho, group = np.zeros((2, nT, e.chips, K)), np.zeros((2, 2, nT, e.chips)), np.zeros(e.chips, np.int32)
    for d in range(e.chips):
        c = e.first_chip + d
        P = np.load(run_dir / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        law = law or Law(Wb.astype(np.float64), A.p, A.q, _LAW, e.t, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, bi))
        fp = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base), dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        group[d], s0, stores = fp["g"], None, [P[f"store_{ti}_{bi}"] / 255.0 for ti in range(nT)]
        rho[:, :, :, d] = law_factors(law, stores)
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(t)]))
            X = P[f"use_{ti}_{bi}"] / 255.0
            k = e17.renewal(A, max(t / 2.0, 1.0), stores[ti][:e15.n_learn], stores[ti][e15.n_learn:], e.corr)
            S = A.read(t)
            ms[:, ti, d] = k["all"][OI]
            s0 = shrunk(ms[:, 0, d]) if s0 is None else s0
            cs, s, cd, ck, _ = A.healthy(X, S, False)
            u = A.statistics(X, cs, s, k, slice(None))
            for o, oi in enumerate(OI):
                H[o, ti, d] = e17.three(u[oi] / s0[o], w)
            for fi, f in enumerate(FAULTS):
                X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                u = A.statistics(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1))
                for o, oi in enumerate(OI):
                    F[o, ti, d, :, fi] = e17.three(u[oi] / s0[o][fp["g"]], w)[:, 0]
    return {"healthy": H, "faulty": F, "ms": ms, "rho": rho, "group": group}


def law_job(bi, blocks, e, e17c, e15, e14, run17):
    """The factors of the law on the chips of E17, from the inputs stored there."""
    Wb, Xd = tile(bi, blocks, run17, e15, e14)
    A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, 0]))
    law = Law(Wb.astype(np.float64), A.p, A.q, _LAW, e.t, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, bi))
    rho = np.zeros((len(ARMS), 2, 2, len(e.t), e17c.chips))
    for c in range(e17c.chips):
        P = np.load(run17 / "partial" / f"use_{c}.npz")
        for ai, (_, src, _) in enumerate(ARMS):
            rho[ai, :, :, :, c] = law_factors(law, [P[f"store_{'ideal' if src == 'ideal' else e17c.t.index(t)}_{bi}"] / 255.0 for t in e.t])
    return {"rho17": rho}


def worker(arg):
    kind, i, blocks, e, e17c, e15, e14, run17, run_dir = arg
    out = run_dir / ("partial" if kind == "chip" else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = chip_job(i, blocks, e, e17c, e15) if kind == "chip" else array_job(i, blocks, e, e17c, e15, e14, run17, run_dir) if kind == "tile" \
        else law_job(i, blocks, e, e17c, e15, e14, run17)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def scaled(x, r):
    """Window statistics (last axis: running sum, sum of squares, largest) after the width is divided by 1/r."""
    r = r[..., None]
    return x * np.concatenate([r, r * r, r], axis=-1).astype(np.float32)


def factor(width, o, ms, rho, group=None):
    """Width of t0 over the width in use, per age, chip and group (or for the group with the fault)."""
    K = ms.shape[-1]
    if width == "measured":
        s = shrunk(ms[o])
        r = s[:1] / s
    else:
        r = np.repeat((1.0 / (np.ones_like(rho[o, 0]) if width == "t0" else rho[o, int(width == "law")]))[..., None], K, axis=-1)
    return r if group is None else r[:, np.arange(len(group)), group]


def tables(run_dir, run17, e, e17c, e15, J, log):
    blocks, i17 = J["blocks"], [e17c.t.index(t) for t in e.t]
    T = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": blocks["dev"], "use": blocks["use"]}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    new = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(T.su))]
    old = [np.load(run_dir / "records" / f"law_{b}.npz")["rho17"] for b in range(len(T.su))]
    a, ui = [x[0] for x in ARMS].index(MAIN_ARM), {"none": e17.NAMES.index("none_shrunk"), "p1": e17.NAMES.index("p1_shrunk")}
    ratio, windows, seen, rows_s, rows_r, rows_d, rows_9 = {}, {}, {}, [], [], [], []

    def spread(where, arm, ms, rho):
        """Measured spread over that of the law, mean over the chips of a tile, then over the tiles."""
        for o, name in enumerate(OFFSETS):
            m = [np.sqrt(x[o].mean(axis=-1)) for x in ms]
            for ti, t in enumerate(e.t):
                row = {"chips": where, "arm": arm, "centre": "probe" if o else "zero", "t_rel": t}
                row["measured_over_t0"] = float(np.mean([(x[ti] / x[0]).mean() for x in m]))
                for i, k in enumerate(("law_in0", "law")):
                    row[f"{k}_over_t0"] = float(np.mean([r[o, i, ti].mean() for r in rho]))
                    v = np.array([(x[ti] / x[0] / r[o, i, ti]).mean() for x, r in zip(m, rho)])
                    q = (v * T.Wu).sum(axis=1) / T.Wu.sum(axis=1)
                    ratio[where, arm, o, k, ti] = q
                    row[f"measured_over_{k}"], row[f"{k}_lo"], row[f"{k}_hi"] = e17.interval(q, e.level)
                rows_s.append(row)

    spread("new", MAIN_ARM, [r["ms"] for r in new], [r["rho"] for r in new])
    for ai, arm in enumerate(x[0] for x in ARMS):
        spread("E17", arm, [np.moveaxis(r["ms"][ai][i17][:, :, OI], 2, 0) for r in T.rec], [r[ai] for r in old])

    def rate(where, arm, rule, ti, L, H):
        st = T.by_stage(T.shares(H, L))
        windows[where, arm, rule, ti] = st @ T.stage_w
        for part, v in [(s, st[:, i]) for i, s in enumerate(T.stages)] + [("network", windows[where, arm, rule, ti])]:
            est, lo, hi = e17.interval(v, e.level)
            rows_r.append({"chips": where, "arm": arm, "rule": rule, "t_rel": e.t[ti], "part": part, "windows_reported": est, "lo": lo, "hi": hi})

    for rule, off, width in RULES:
        o = OFFSETS.index(off)
        for ai, arm in enumerate(x[0] for x in ARMS):
            L = T.limits(ai, ui[off], "stage")
            for ti in range(len(e.t)):
                H = []
                for r, rho in zip(T.rec, old):
                    ms = np.moveaxis(r["ms"][ai][i17][:, :, OI], 2, 0)
                    s = shrunk(ms[o])                                          # E17 divides by the width of the last renewal
                    H.append(scaled(r["healthy"][ai, ui[off], i17[ti]].astype(np.float32), (factor(width, o, ms, rho[ai])[ti] * s[ti] / s[0])[:, None, :]))
                rate("E17", arm, rule, ti, L, H)
        L = T.limits(a, ui[off], "stage")
        for ti in range(len(e.t)):
            H = [scaled(r["healthy"][o, ti], factor(width, o, r["ms"], r["rho"])[ti][:, None, :]) for r in new]
            rate("new", MAIN_ARM, rule, ti, L, H)
            fac = np.empty((e.n_boot + 1, len(T.su)))                          # factor per stage on both limits at 1 % of the healthy windows
            for s in T.stages:
                ids = np.nonzero(T.su == s)[0]
                v = [T.level(H[b], L[0, b]).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
            for fi, f in enumerate(FAULTS):
                X = [scaled(r["faulty"][o, ti, :, :, fi], factor(width, o, r["ms"], r["rho"], r["group"])[ti][:, None]) for r in new]
                sh = T.shares(X, L)
                m = np.stack([(T.level(x, L[0, b]).ravel()[None] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1)
                seen[rule, "t0", ti, f], seen[rule, "matched", ti, f] = T.average(sh, "tiles"), T.average(m, "tiles")
                row = {"rule": rule, "t_rel": e.t[ti], "fault": f}
                for h, k in (("t0", ""), ("matched", "matched_")):
                    row[f"{k}tiles"], row[f"{k}lo"], row[f"{k}hi"] = e17.interval(seen[rule, h, ti, f], e.level)
                rows_d.append(row)
            for h in ("t0", "matched"):
                seen[rule, h, ti, "nine"] = np.mean([seen[rule, h, ti, f] for f in HARM], axis=0)
                est, lo, hi = e17.interval(seen[rule, h, ti, "nine"], e.level)
                rows_9.append({"rule": rule, "limits": h, "t_rel": e.t[ti], "nine_tiles": est, "lo": lo, "hi": hi})
        log.info("tables: %s", rule)
    y, rows_a = _D.T["y"][_D.images["use"][1]], []
    ok = np.stack([[np.load(run_dir / "partial" / f"chip_{e.first_chip + d}.npz")[f"pred_{ti}"] == y for ti in range(len(e.t))] for d in range(e.chips)]).mean(axis=2)
    for ti, t in enumerate(e.t):
        rows_a.append({"t_rel": t, "accuracy": float(ok[:, ti].mean()), "lowest_chip": float(ok[:, ti].min()), "highest_chip": float(ok[:, ti].max())})
    tp, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    W, N = lambda r: windows["new", MAIN_ARM, r, tp], lambda r: seen[r, "matched", tp, "nine"]
    claims = [("P1", f"windows of healthy groups reported over the network, {MAIN}, minus 0.01, {at}", W(MAIN) - 0.01),
              ("P2", f"the same, probe_law_in0 minus {MAIN}, {at}", W("probe_law_in0") - W(MAIN)),
              ("P3", f"measured spread over that of the law with the inputs of the last renewal, minus 1, {at}", ratio["new", MAIN_ARM, 1, "law", tp] - 1.0),
              ("P4", f"nine faults at 1 % of the healthy windows of every stage, {MAIN} minus zero_law, {at}", N(MAIN) - N("zero_law")),
              ("P5", f"the same, probe_measured minus {MAIN}, {at}", N("probe_measured") - N(MAIN))]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": p_, "p_holm": ph})
    for name, rows in (("spread", rows_s), ("rates", rows_r), ("detection", rows_d), ("nine", rows_9), ("accuracy", rows_a), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return T, rows_r, rows_s, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    global _D, _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/ and records/")
    ap.add_argument("--out", default="results/E17.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E172Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    d17 = e17c
    if args.smoke:
        e, d17 = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), first_chip=100, chips=2, n_boot=200), dataclasses.replace(e17c, n_store=50, n_use=100)
        e15 = dataclasses.replace(e15, eval_runs=(2, 1000))
    h0 = net14.file_hashes(base_inputs(("E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.2/E17_2_protocol.md", "E17.2/independent/e172_check.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.2: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_2": dataclasses.asdict(e), "e17_run": run17.name, "rules": RULES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(FAULTS)} faults, {len(e.t)} ages, chips {e.first_chip} to {e.first_chip + e.chips - 1}")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    _D = e17.Design(d17, e14, e15)
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common = (use, e, e17c, e15, e14, run17, run_dir)
    pooled([("chip", e.first_chip + d) + common for d in range(e.chips)], e, log, t0, worker)
    pooled([(kind, b) + common for b in range(len(use)) for kind in ("tile", "law")], e, log, t0, worker)
    T, rates, spreads, prim = tables(run_dir, run17, e, e17c, e15, J, log)
    again, old = array_job(0, use, e, e17c, e15, e14, run17, run_dir), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    with open(run17 / "rates.csv", encoding="utf-8") as fh:
        import csv
        ref = {float(r["t_rel"]): float(r["windows_reported"]) for r in csv.DictReader(fh)
               if (r["arm"], r["rule"], r["limits"], r["part"], r["with_one_inference"]) == (MAIN_ARM, "p1_shrunk", "stage", "network", "False")}
    mine = {r["t_rel"]: r["windows_reported"] for r in rates if (r["chips"], r["arm"], r["rule"], r["part"]) == ("E17", MAIN_ARM, "probe_measured", "network")}
    log.info("R0: healthy windows of E17's main rule on E17's chips equal those of E17: largest difference %.2e", max(abs(v - ref[t]) for t, v in mine.items()))
    for r in rates:
        if r["chips"] == "new" and r["part"] == "network":
            log.info("%s, t/t0 %g: healthy windows reported over the network %.4f (%.4f to %.4f)", r["rule"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in spreads:
        if r["chips"] == "new" and r["centre"] == "probe":
            log.info("spread, t/t0 %g: measured over the law %.4f, over the law with the inputs of t0 %.4f", r["t_rel"], r["measured_over_law"], r["measured_over_law_in0"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
