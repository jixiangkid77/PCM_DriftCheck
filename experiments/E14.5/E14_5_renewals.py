#!/usr/bin/env python3
"""E14.5: faults that grow over several renewals and renewals after a temperature change: what the comparison with
the renewal before finds, and what the renewal of t0 and the stored weights add as references.

Run from the project root:

    python experiments/E14.5/E14_5_renewals.py              (full run)
    python experiments/E14.5/E14_5_renewals.py --smoke      (pipeline check, few arrays)
    python experiments/E14.5/E14_5_renewals.py --resume results/E14.5/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E14.5/<runstamp>/{config.json, limits.csv,
healthy.csv, growing.csv, temperature.csv, primary.csv, records/*.npz}, logs/E14.5/E14.5_<runstamp>.log.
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
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
import E16_nonideal as e16  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E14_5_config import E17_RUN, FOUR, FULL_OFFSET, KINDS, SETS, SPANS, STATS, TEMPERATURES, E145Config  # noqa: E402

EXP = "E14.5"
P1 = ALL_OFFSETS.index("p1")
CORR = {a[0]: a[2] for a in e17.ARMS}[e17.MAIN_ARM]
CASES = [("none", 1)] + [(k, n) for k in KINDS for n in SPANS]
_D = None


# ---------------------------------------------------------------------------
# an array whose fault has the size p
# ---------------------------------------------------------------------------

class Array(e16.Chain):
    """E16's array (temperature) with E17's correlation of the test inferences' read noise with the probe's."""
    kind, p_, fp = None, 0.0, None

    def __init__(self, Wb, Xd, e15, e14, seed, *key):
        super().__init__(Wb, Xd, {"noise_corr": (CORR, 0.0), "dT": 1.0}, e15, e14, E9Config(), E16Config(),
                         np.random.SeedSequence([seed, 1, *key]), np.random.SeedSequence([seed, 5, *key]))
        self.T_ = np.concatenate([Wb * (1.0 - self.g_min), self.U], axis=1)
        self.unit = e142m.unit_rows(Wb)

    def convert(self, X, S, white, z):
        k, p, fp = self.kind, self.p_, self.fp
        if p and k == "word_line":
            X = X.copy()
            X[:, fp["i1"]] *= 1.0 - p
        y = X @ (S["Rp"] - S["Rn"])
        if p and k != "word_line":
            j = fp["g"] * self.m + fp["j1"]
            if k == "data_line":
                y[:, j] -= p * (X @ S["Rp"][:, j] if fp["pol"] == 0 else -(X @ S["Rn"][:, j]))
            elif k == "data_column":
                y[:, j] *= 1.0 - p
            else:
                y[:, j] += p * FULL_OFFSET * self.q
        return self.digit(y[:, :self.C], slice(0, self.C)), self.digit(y[:, self.C:], slice(self.C, None))

    def snapshot(self, t, Xl, Xt):
        """A renewal at age t: what the checker keeps, every value after the drift compensation of the renewal."""
        rd, kept = self.read, []

        def read(age):
            kept.append(rd(age))
            return kept[-1]
        self.read = read
        try:
            k = self.renew(t, Xl, Xt)
        finally:
            del self.read
        ms, kap = self.last[P1], k["kappa"]
        cd, _ = self.convert(self.p[None], kept[0], False, None)
        c0, k0 = self.convert(np.zeros((1, self.R)), kept[0], False, None)
        cd2, ck2 = self.convert(Xt, kept[1], False, None)
        err = kap * np.concatenate([cd2 * self.q, ck2 * (self.q * self.stp)], axis=1) - Xt @ self.T_
        e2 = (err ** 2).mean(axis=0)
        same = np.r_[np.full(self.C, e2[:self.C].mean()), np.full(self.K, e2[self.C:].mean())]
        return k, {"P": kap * k["P"], "ms": kap ** 2 * ms, "s": kap * np.sqrt(0.5 * (ms.mean() + ms)), "y": kap * cd[0], "e": np.sqrt(e2),
                   "e_ref": np.sqrt(0.5 * (e2 + same)), "zero": float(max(np.abs(c0).max(), np.abs(k0).max() * self.stp)), "kap": kap}


def against(a, b, unit):
    """The four comparisons of a renewal a with an earlier one, b."""
    dy = a["y"] - float(a["y"] @ b["y"]) / max(float(b["y"] @ b["y"]), 1e-12) * b["y"]
    spread = np.sqrt(np.median(dy ** 2) / 0.455) + 0.3 * a["kap"]             # 0.3 steps: the rounding of the codes
    return [np.abs((a["P"] - b["P"]) / b["s"]).max(), (a["ms"] / b["ms"]).max(), np.abs(dy).max() / max(float(np.abs(b["y"]).mean()), 1e-12),
            np.abs(unit @ dy).max() / spread]


def compared(a, last, first, unit):
    return against(a, last, unit) + against(a, first, unit) + [(a["e"] / first["e_ref"]).max(), a["zero"]]


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def inputs(run17, kind, c, bi, t, e17c, n_learn, use=False):
    """Inputs of the nearest age of E17 on its chip c."""
    ti = 0 if kind == "dev" else int(np.argmin([abs(np.log(t / a)) for a in e17c.t]))
    P = np.load(run17 / "partial" / f"{kind}_{c}.npz")
    Xs = P[f"store_{ti}_{bi}"] / 255.0
    return (Xs[:n_learn], Xs[n_learn:]) + ((P[f"use_{ti}_{bi}"] / 255.0,) if use else ())


def dev_job(tile, e, e17c, e15, e14, run17):
    """Healthy development arrays: draws x renewals x comparisons (NaN at the first renewal). tile: (tile, its number in E17)."""
    b, bi = tile
    out = np.full((e.dev_draws, e.renewals, len(STATS)), np.nan, np.float32)
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"dev{bi}"] / 255.0
    X = [inputs(run17, "dev", c, bi, 1.0, e17c, e15.n_learn) for c in range(min(e.dev_draws, e17c.dev_chips))]
    for d in range(e.dev_draws):
        A = Array(Wb, Xd, e15, e14, e.seed_base, 0, bi, d)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, 0, bi, d]))
        first = last = None
        for i in range(e.renewals):
            _, a = A.snapshot(2.0 ** i, *X[d % len(X)])
            if i:
                out[d, i] = compared(a, last, first, A.unit)
            first, last = first or a, a
    return {"stats": out}


def tile_job(tile, e, e17c, e15, e14, run17, lim17, part):
    """Evaluation arrays: comparisons per case and renewal, windows reported in use before each renewal, and the
    comparisons after a temperature step."""
    b, bi = tile
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"{part}{bi}"] / 255.0
    w, L = e15.window, lim17["p1_shrunk", b[0].split(".")[0]]
    nw = np.prod(e15.cal_runs if part == "dev" else e15.eval_runs) // w
    S_ = np.full((len(CASES), e.chips, e.renewals, len(STATS)), np.nan, np.float32)
    U = np.zeros((len(CASES), e.chips, e.renewals, nw), bool)
    T = np.full((2, len(e.steps_at), len(TEMPERATURES), e.chips, len(STATS)), np.nan, np.float32)
    for c in range(e.chips):
        A = Array(Wb, Xd, e15, e14, e.seed_base, 1, bi, c)
        A.fp = fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base),
                                dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        X = {i: inputs(run17, part, c, bi, 2.0 ** i, e17c, e15.n_learn, True) for i in range(e.renewals)}
        g = slice(fp["g"], fp["g"] + 1)
        for ci, (kind, n) in enumerate(CASES):
            A.kind, first, last, k = kind, None, None, None
            size = lambda i: 0.0 if kind == "none" else min(1.0, i / n)  # noqa: E731
            for i in range(e.renewals):
                A.p_ = size(i)
                if i:                                                         # in use, just before this renewal
                    A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, bi, c, i]))
                    A.corr = 0.0
                    Xu = X[i][2]
                    cs, s, *_ = A.healthy(Xu, A.read(2.0 ** i), False)
                    u = A.statistics(Xu, cs, s, k, slice(None))[P1][:, g]
                    a_, b_ = e15m.window_mr(u * last["kap"] / last["s"][g], w)
                    U[ci, c, i] = ((a_ > L[0]) | (b_ > L[1]))[:, 0]
                A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, 1, bi, c, i]))
                k, a = A.snapshot(2.0 ** i, *X[i][:2])
                if i:
                    S_[ci, c, i] = compared(a, last, first, A.unit)
                first, last = first or a, a
                if kind == "none" and i in e.steps_at:
                    for fi, f in enumerate(("none", "data_line")):            # the same age again at another temperature
                        for di, dT in enumerate(TEMPERATURES):
                            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c, i, di]))
                            A.kind, A.p_, A.dT = f, float(fi), dT
                            _, h = A.snapshot(2.0 ** i, *X[i][:2])
                            T[fi, e.steps_at.index(i), di, c] = compared(h, a, first, A.unit)
                    A.kind, A.p_, A.dT = kind, 0.0, 0.0
    return {"stats": S_, "windows": U, "temperature": T}


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir, lim17, part = arg
    out = Path(run_dir) / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = dev_job(b, e, e17c, e15, e14, Path(run17)) if kind == "dev" else tile_job(b, e, e17c, e15, e14, Path(run17), lim17, part)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def limits(run_dir, e, stage):
    """stage -> limits (renewals x comparisons): the comparisons with the renewal before have one limit for every
    renewal, the others one per renewal; the four of a kind share alpha, the largest column error has it alone."""
    out = {}
    for s in dict.fromkeys(stage):
        D = np.concatenate([np.load(run_dir / "records" / f"dev_{b}.npz")["stats"] for b in np.nonzero(stage == s)[0]]).astype(np.float64)[:, 1:]
        L = np.full((e.renewals, len(STATS)), np.inf)
        for j, name in enumerate(STATS):
            a = 1.0 - (e.alpha if name == "weights" else e.alpha / len(FOUR))
            if name == "zero":
                L[1:, j] = e.zero_steps
            elif name.startswith("last_"):
                L[1:, j] = np.quantile(D[:, :, j], a, method="inverted_cdf")
            else:
                L[1:, j] = np.quantile(D[:, :, j], a, axis=0, method="inverted_cdf")
        out[s] = L
    return out


def tables(run_dir, e, blocks, tiles, part):
    sd, su = (np.array([b[0].split(".")[0] for b in blocks[k]]) for k in ("dev", part))
    layer, lim = [b[0] for b in blocks[part]], limits(run_dir, e, sd)
    stages = [s for s in STAGES if s in set(su)]
    tw = np.array([tiles[n] / layer.count(n) for n in layer])
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    R = [np.load(run_dir / "records" / f"tile_{b}.npz") for b in range(len(su))]
    L = np.stack([lim[s] for s in su])                                        # tiles x renewals x comparisons
    hit = np.nan_to_num(np.stack([r["stats"] for r in R]), nan=-np.inf) > L[:, None, None]
    use = np.stack([r["windows"] for r in R]).mean(axis=-1) >= e.persistent
    warm = np.stack([r["temperature"] for r in R]) > L[:, None, list(e.steps_at)][:, :, :, None, None]
    pick = {k: [STATS.index(c) for c in v] for k, v in SETS.items()}
    est = lambda x: e17.interval((W @ (tw * x)) / (W @ tw), e.level)  # noqa: E731
    rows_l = [{"stage": s, "renewal": i, **{n: lim[s][i, j] for j, n in enumerate(STATS)}} for s in lim for i in range(1, e.renewals)]
    rows_h, rows_g, rows_t, V = [], [], [], {}
    per = lambda x: {s: float(x[su == s].mean()) for s in stages}  # noqa: E731
    for ci, (kind, n) in enumerate(CASES):
        for name in [*SETS, "in_use"]:
            h = use[:, ci] if name == "in_use" else hit[:, ci][..., pick[name]].any(axis=-1)      # tiles x chips x renewals
            if kind == "none":
                for what, x in (("one renewal", h[:, :, 1:].mean(axis=(1, 2))), ("any renewal", h[:, :, 1:].any(axis=2).mean(axis=1))):
                    v = est(x)
                    rows_h.append({"compared": name, "arrays_reported_at": what, "tiles": v[0], "lo": v[1], "hi": v[2], **per(x)})
                    V["none", what, name] = x
                continue
            for when, last in (("half", int(np.ceil(n / 2))), ("full", n), ("end", e.renewals - 1)):
                x = h[:, :, 1:last + 1].any(axis=2).mean(axis=1)
                f = (use[:, 0] if name == "in_use" else hit[:, 0][..., pick[name]].any(axis=-1))[:, :, 1:last + 1].any(axis=2).mean(axis=1)
                v = est(x)
                rows_g.append({"fault": kind, "renewals_to_full_size": n, "compared": name, "until": when, "renewal": last, "tiles": v[0], "lo": v[1], "hi": v[2],
                               "without_fault": est(f)[0], **per(x)})
                V[kind, n, name, when] = x
    for fi, f in enumerate(("none", "data_line")):
        for si, i in enumerate(e.steps_at):
            for di, dT in enumerate(TEMPERATURES):
                for name in SETS:
                    x = warm[:, fi, si, di][..., pick[name]].any(axis=-1).mean(axis=1)
                    v = est(x)
                    rows_t.append({"fault": f, "renewal": i, "step_K": dT, "compared": name, "tiles": v[0], "lo": v[1], "hi": v[2],
                                   "without_step": est(hit[:, 0, :, i][..., pick[name]].any(axis=-1).mean(axis=1))[0] if f == "none" else "", **per(x)})
                    V[f, i, dT, name] = x
    i, n, end = e.steps_at[-1], SPANS[-1], "end"
    base = hit[:, 0, :, i][..., pick["last"]].any(axis=-1).mean(axis=1)
    claims = [("P1", f"data_line over {n} renewals, found by the end, weights minus last", V["data_line", n, "weights", end] - V["data_line", n, "last", end]),
              ("P2", f"data_line over {n} renewals, found by the end, first minus last", V["data_line", n, "first", end] - V["data_line", n, "last", end]),
              ("P3", f"data_column over {n} renewals, found by the end, weights minus last", V["data_column", n, "weights", end] - V["data_column", n, "last", end]),
              ("P4", f"word_line over {n} renewals, found by the end, first minus last", V["word_line", n, "first", end] - V["word_line", n, "last", end]),
              ("P5", f"arrays without a fault reported at one renewal, weights, minus {e.alpha:g}", V["none", "one renewal", "weights"] - e.alpha),
              ("P6", f"arrays without a fault reported at renewal {i}, last, {TEMPERATURES[0]:g} K minus no step", V["none", i, TEMPERATURES[0], "last"] - base)]
    v = [(W @ (tw * x)) / (W @ tw) for _, _, x in claims]
    p, prim = [e17.p_value(x) for x in v], []
    for (pid, what, _), x, a, b in zip(claims, v, p, net14.holm(p)):
        m, lo, hi = e17.interval(x, e.level)
        prim.append({"id": pid, "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("limits", rows_l), ("healthy", rows_h), ("growing", rows_g), ("temperature", rows_t), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_h, rows_g, rows_t, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E14.5")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E145Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, chips=1, dev_draws=8, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E14.5/E14_5_renewals.py", "E14.5/E14_5_config.py", "E14.5/E14_5_protocol.md", "E14.5/independent/e145_check.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E16/E16_nonideal.py", "E16/E16_config.py")) + [run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E14.5: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_5": dataclasses.asdict(e), "e17_run": run17.name, "faults": KINDS, "renewals_to_full_size": SPANS, "comparisons": SETS,
                                  "temperature_steps": TEMPERATURES, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} cases, {e.renewals} renewals, {len(TEMPERATURES)} temperature steps, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J, part = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8")), "dev" if args.smoke else "use"
    blocks = {k: v[::4] if args.smoke else v for k, v in J["blocks"].items()}
    (run_dir / "partial" / "blocks.json").write_text(json.dumps({"blocks": blocks, "tiles": J["tiles"], "part": part}), encoding="utf-8")
    ids = {k: list(range(0, len(v), 4)) if args.smoke else list(range(len(v))) for k, v in J["blocks"].items()}      # numbers in E17
    lim17 = limits17(run17, ("p1_shrunk",), "stage")
    _D = e17.Design(e17c, e14, e15)
    jobs = [("dev", i, b, "dev") for i, b in enumerate(blocks["dev"])] + [("tile", i, b, part) for i, b in enumerate(blocks[part])]
    pooled([(k, i, (b, ids["dev" if k == "dev" else p][i]), e, e17c, e15, e14, str(run17), str(run_dir), lim17, p) for k, i, b, p in jobs], e, log, t0, worker)
    rows_h, rows_g, rows_t, prim = tables(run_dir, e, blocks, J["tiles"], part)
    again, old = tile_job((blocks[part][0], ids[part][0]), e, e17c, e15, e14, run17, lim17, part), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_], equal_nan=k_ != "windows") for k_, v in again.items()))
    for r in rows_h:
        log.info("no fault, %s, %s: %.3f (%.3f to %.3f)", r["compared"], r["arrays_reported_at"], r["tiles"], r["lo"], r["hi"])
    for r in rows_g:
        if r["until"] == "end":
            log.info("%s over %d renewals, %s: %.3f (%.3f to %.3f), without a fault %.3f", r["fault"], r["renewals_to_full_size"], r["compared"], r["tiles"], r["lo"], r["hi"], r["without_fault"])
    for r in rows_t:
        if r["fault"] == "none":
            log.info("renewal %d, %+.0f K, %s: %.3f (%.3f to %.3f), without a step %.3f", r["renewal"], r["step_K"], r["compared"], r["tiles"], r["lo"], r["hi"], r["without_step"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
