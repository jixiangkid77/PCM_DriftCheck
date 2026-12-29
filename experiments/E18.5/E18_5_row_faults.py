#!/usr/bin/env python3
"""E18.5: faults of a row in the vision transformer: accuracy lost, reports of the band, and reads of single rows at a renewal.

Run from the project root:

    python experiments/E18.5/E18_5_row_faults.py              (full run)
    python experiments/E18.5/E18_5_row_faults.py --smoke      (pipeline check: every seventh tile, one chip, 100 images in each look)
    python experiments/E18.5/E18_5_row_faults.py --resume results/E18.5/<runstamp>

Needs the runs of E18 (partial/, records/) and E18.1 (partial/), and data/E18. Outputs per run: results/E18.5/<runstamp>/{config.json, faults.csv, kinds.csv,
cases.csv, reports.csv, reads.csv, read_limits.csv, accuracy.csv, primary.csv, partial/*.npz, records/*.npz}, logs/E18.5/E18.5_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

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
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E14_6_config import SE_FLOOR  # noqa: E402
from E14_6_row_reads import gains  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_1_fault_cost as e181  # noqa: E402
from E18_5_config import E17_RUN, E181_RUN, E18_RUN, FAULTS, FLOOR, READS, RULES, SHARES, SIGNS, E185Config  # noqa: E402

EXP = "E18.5"
CASES = FAULTS + (FLOOR,)
e181.CASES = CASES                                                                                   # the functions of E18.1 that count losses
_D = None


def broken(c, f):
    """Code of the input of the row (-127 to 127) after the fault."""
    if f == "word_line_open":
        return np.zeros_like(c)
    b, v = map(int, f.split("_")[1:])
    u = np.asarray(c).astype(np.int64) & 255
    u = u | (1 << b) if v else u & ~(1 << b)
    return np.maximum(np.where(u > 127, u - 256, u), -127)


def site(bi, c, e2, m):
    return e181.site(bi, c, e2, m)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def batch_job(look, c, k, cases, use, e, e2):
    """Classes given to a batch of images without a fault and with every case (tile, fault), one at a time, and by how much the right class leads (E18.1)."""
    D, W, ti = _D, _D.W, e2.t.index(e.t)
    idx = (D.images["use"] if look == "use" else e181.further(D, e))[k * e.batch:(k + 1) * e.batch]
    chip = e18.Chip(D, MODELS[e2.model], (e2.seed_base, 9, 1, c))
    chip.at(max(e.t / 2.0, 1.0), 1 + 2 * ti)
    gain = chip.gains("probe")
    chip.at(e.t, 2 + 2 * ti)
    names, inp, keep = {use[b][0] for b, _ in cases}, {}, []

    def lay(name, v, change=None):
        if change is None and name in names:
            inp[name] = v
        y = chip.product(name, v, gain)
        if change is not None and change[0] == name:
            y[..., change[1]:change[1] + 128] += change[2]
        return y

    x, y = D.x(idx), D.y[idx]
    free = e18.run_network(x, W, lay, None, keep)
    out, same, layers, n, tile, old = np.zeros((len(cases), *free.shape), np.float32), True, list(dict.fromkeys(use[b][0] for b, _ in cases)), 10 * c + k, None, None
    inside = [i for i, (b, _) in enumerate(cases) if use[b][0] == layers[n % len(layers)]]
    twice = inside[n % len(inside)]
    for i, (b, f) in enumerate(cases):
        name, r0, c0, nc = use[b]
        k_ = np.full(nc, gain[name] * D.aq[name] * D.scale[name] / (1.0 - D.e14.g_min), np.float32)
        M, q, row = np.ascontiguousarray(chip.M[name][r0:r0 + 128, c0:c0 + nc]), np.ascontiguousarray(D.q[name][r0 // 128, c0:c0 + nc][None]), site(b, c, e2, D.e14.m)["i1"]
        u = np.ascontiguousarray(D.codes(name, inp[name][..., r0:r0 + 128]).reshape(-1, 128))        # in units of the range
        if tile != b:
            tile, old = b, e18.product(u, 1.0, M, q, k_)
        u = u.copy()
        u[:, row] = broken(np.rint(u[:, row] * 127.0), CASES[f]).astype(np.float32) / np.float32(127.0)
        change = name, c0, (e18.product(u, 1.0, M, q, k_) - old).reshape(inp[name].shape[:-1] + (nc,))
        first = int(name.split(".")[1])
        out[i] = e18.run_network(keep[first], W, lambda n_, v: lay(n_, v, change), first)  # noqa: B023
        if i == twice:
            same = np.array_equal(e18.run_network(x, W, lambda n_, v: lay(n_, v, change)), out[i])  # noqa: B023

    def lead(z):
        right = np.arange(z.shape[-1]) == y[:, None]
        return (z[..., right].reshape(z.shape[:-1]) - np.where(right, -np.inf, z).max(axis=-1)).astype(np.float16)

    return {"cases": np.array(cases, np.int16), "ref": free.argmax(axis=-1).astype(np.int16), "pred": out.argmax(axis=-1).astype(np.int16), "ref_lead": lead(free), "pred_lead": lead(out),
            "label": y.astype(np.int16), "whole": np.array([twice, same], np.int32)}


def row_values(A, S, f, row):
    """Largest deviation of the gain of a row, once with every row alone at the largest input and once at the smallest, with the drift taken out by the probe."""
    def outputs(c):
        c = c.copy()
        if f is not None:
            c[:, row] = broken(c[:, row], f)
        return A.convert(c / 127.0, S, False, None)[0] * A.q
    T, E = A.T_, 127 * np.eye(A.R, dtype=np.int64)
    h = float(np.abs(A.p @ T).sum()) / max(float(np.abs(outputs(np.rint(127.0 * A.p)[None].astype(np.int64))).sum()), 1e-12)
    return [gains(h * outputs(E) - T, T).max(), gains(-h * outputs(-E) - T, T).max()]


def stored(A, Wb):
    A.T_ = Wb * (1.0 - A.g_min)
    return A


def tile_job(bi, use, e, e2, e15, e14):
    """Window sums of every group over the width of t0 without a fault and with every fault, on the arrays of E18; row reads at the renewal of every age."""
    D, b, w = _D, use[bi], e15.window
    nw, K = int(np.prod(e15.eval_runs)) // w, b[3] // e14.m
    H, R, rows = np.zeros((2, len(e.t_all), e.chips, 1 + len(FAULTS), nw, K, 2), np.float32), np.zeros((len(e.t_all), e.chips, 1 + len(CASES), 2)), np.zeros(e.chips, np.int32)
    ms = np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz")["ms"]
    for c in range(e.chips):
        P, chip = np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz"), e18.Chip(D, MODELS[e2.model], (e2.seed_base, 9, 1, c), b[0])
        A = e18.Array(chip, b, e15, e14, E9Config(), np.random.SeedSequence([e2.seed_base, 8, 1, bi, c, 0]))
        stored(A, D.V[b[0]][A.at])
        s0, row = band.shrunk(ms[:, 0, c]), site(bi, c, e2, e14.m)["i1"]
        rows[c] = row
        for ti, t in enumerate(e.t_all):
            i = e2.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e2.seed_base, 8, 1, bi, c, 1 + i]))
            X = P[f"use_{i}_{bi}"].astype(np.int64)
            A.state(1 + 2 * i)
            k = A.renew_timed(max(t / 2.0, 1.0), None, P[f"store_{i}_{bi}"][e15.n_learn:] / 127.0, e2.corr)
            A.state(2 + 2 * i)
            S = A.read(t)
            for fi, f in enumerate((None,) + FAULTS):
                Z = X.copy()
                if f:
                    Z[:, row] = broken(X[:, row], f)
                y, s, *_ = A.healthy(Z / 127.0, S, False)
                u = A.statistics((X if f == "word_line_open" else Z) / 127.0, y, s, k, slice(None))
                for o, centre in enumerate(("probe", "zero")):
                    j = e18.CENTRES.index(centre)
                    H[o, ti, c, fi] = e17.three(u[j] / s0[j], w)[..., :2]
            rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 1, bi, c, ti]))
            A.rng, A.given = rng, rng.standard_normal((2, A.R, A.C))
            S = A.read(max(t / 2.0, 1.0))
            for fi, f in enumerate((None,) + CASES):
                R[ti, c, fi] = row_values(A, S, f, row)
    return {"sums": H, "rows": R, "row": rows}


def dev_job(i, dev, e, e2, e15, e14):
    """Row reads of new arrays without a fault on a development tile (draws x ages x signs)."""
    D, b, out = _D, dev[i], np.zeros((e.dev_draws, len(e.t_all), 2))
    Wb = D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    for d in range(e.dev_draws):
        A = e17.Array(Wb, np.ones((1, 128)), MODELS[e2.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 2, i, d]))
        A.q, A.p = float(D.q[b[0]][b[1] // 128, b[2]]), D.probe[b[0]][b[1]:b[1] + 128]
        stored(A, Wb)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, i, d]))
        for ti, t in enumerate(e.t_all):
            out[d, ti] = row_values(A, A.read(max(t / 2.0, 1.0)), None, 0)
    return {"rows": out}


def worker(arg):
    kind, name, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / ("partial" if kind in ("use", "further") else "records") / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = {"use": batch_job, "further": batch_job, "tile": tile_job, "dev": dev_job}[kind](*arg[2:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def over(L, x, by=None):
    """Windows (.., 2 sums) above a limit for every row of L: mean over all of them, or over what is left after `by` has joined some."""
    u, back = np.unique(L, axis=0, return_inverse=True)
    v = [(x[..., 0] > a) | (x[..., 1] > b) for a, b in u]
    return np.array([(h if by is None else by(h)).mean() for h in v])[back.ravel()]


def tables(run_dir, D, dev, use, ids, e, e2, e14):
    kd, ku = np.array([e18.kind_of(b[0]) for b in dev]), np.array([e18.kind_of(use[b][0]) for b in ids])
    kinds, layer, all_layers = [k for k in KINDS if k in set(ku)], [use[b][0] for b in ids], [b[0] for b in use]
    Wd, Wu = e17.resamples(kd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(ku, e.n_boot, [e.seed_base, 11, 1])
    tw = np.array([(D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) / all_layers.count(n) for n in layer])
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v[np.isfinite(v)], e.level)))  # noqa: E731
    mean = lambda v: (Wu * tw * v).sum(axis=1) / (Wu * tw).sum(axis=1)  # noqa: E731
    V, nf = {}, len(FAULTS)
    # losses
    n_tiles = len(use)
    c1, seen, lead, right1 = [v[ids] if i < 3 else v for i, v in enumerate(e181.results(run_dir, "use", e, n_tiles))]
    c2, ran, _, right2 = [v[ids] if i < 3 else v for i, v in enumerate(e181.results(run_dir, "further", e, n_tiles))]
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 12]))
    M1 = np.vstack([np.ones(e.n_first), rng.multinomial(e.n_first, np.full(e.n_first, 1.0 / e.n_first), e.n_boot)]).astype(np.float32)
    l1 = 100.0 * (c1.astype(np.float32) @ M1.T / e.n_first).transpose(3, 0, 1, 2)                       # points: replicates x tiles x chips x cases
    gross, net = np.abs(c2).sum(axis=3), c2.sum(axis=3)
    se = np.sqrt(np.maximum(gross - net ** 2 / e.n_further, 0.0)) / e.n_further
    chosen = e181.by_loss(c1, lead, e)
    z = np.where((ran & (np.arange(len(CASES)) == nf))[..., None], c2, 0)
    up, down = (z > 0).sum(axis=(0, 2, 3)), (z < 0).sum(axis=(0, 2, 3))
    chance = np.where(ran, e181.by_chance(gross, round(e.harm * e.n_further), up / np.maximum(up + down, 1)), 0.0)
    harm = {h: ran & chosen & (net > h * e.n_further + 1e-9) for h in (e.harm, *e.harm_other)}
    sure = ran & chosen & (net / e.n_further - 1.96 * se > e.harm_sure)
    rows_f, rows_k = [], []
    for out, parts in ((rows_f, [("fault", f, np.arange(len(CASES)) == i) for i, f in enumerate(CASES)]),
                       (rows_k, [("kind", k, (ku == k)[:, None, None] & (np.arange(len(CASES)) < nf)) for k in kinds] + [("kind", f"block_{i}", np.array([n.split(".")[1] == str(i) for n in layer])[:, None, None] & (np.arange(len(CASES)) < nf)) for i in sorted({int(n.split(".")[1]) for n in layer})])):
        for what, value, sel in parts:
            m = np.broadcast_to(sel, ran.shape) & seen
            r = m & ran
            if not m.any():
                continue
            n = (m * Wu[:, :, None, None]).sum(axis=(1, 2, 3)).astype(float)
            V["loss", value] = np.divide((l1 * m * Wu[:, :, None, None]).sum(axis=(1, 2, 3)), n, out=np.full(len(n), np.nan), where=n > 0)      # a replicate without such a tile is left out
            out.append({what: value, "cases": int(m.sum()), "on_further_images": int(r.sum()), **put("mean_loss", V["loss", value]), "mean_change_of_lead": float(lead[m].mean()), "images_changed": float(gross[r].mean()) if r.any() else "",
                        **{f"harmful_{100 * h:g}": int((harm[h] & m).sum()) for h in harm}, "harmful_by_chance": float(chance[r & chosen].sum()), "harmful_sure": int((sure & m).sum()),
                        "largest_loss": 100.0 * float(net[r].max()) / e.n_further if r.any() else ""})
    acc = [{"chip": c, "first_images": e.n_first, "right_first": int(right1[c].sum()), "further_images": e.n_further, "right_further": int(right2[c].sum())} for c in range(e.chips)]
    # reports of the band
    N, R = [np.load(ROOT / E18_RUN / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(dev))], [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    old = [np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz") for b in ids]
    lim = {(k, s): e18.limits_of(N, kd, k, Wd, a) for k in kinds for s, a in SHARES.items()}
    tile_of, run_of = lambda h: h.any(axis=-1), lambda h: h.any(axis=-1).reshape(h.shape[0], -1, 10).any(axis=-1)  # noqa: E731
    rows_r, one = [], np.zeros((len(ids), e.chips, nf))
    for rule, centre, width in RULES:
        o, j = ("probe", "zero").index(centre), e18.CENTRES.index(centre)
        for ti, t in enumerate(e.t_all):
            i, x = e2.t.index(t), []
            for r, p in zip(R, old):
                v = e18.inverse(width, p["ms"][j], p["rho"][j])[i, :e.chips]                          # chips x groups
                x.append(r["sums"][o, ti] * np.stack([v, v * v], axis=-1)[:, None, None].astype(np.float32))
            for s in SHARES:
                for fi, f in enumerate(("none",) + FAULTS):
                    row = {"rule": rule, "limits": s, "t_rel": t, "fault": f}
                    for name, by in (("group_windows", None), ("tile_windows", tile_of), ("tile_runs_of_1000", run_of)):
                        h = np.stack([over(lim[k, s][:, j], v[:, fi], by) for v, k in zip(x, ku)], axis=1)
                        V[rule, s, ti, f, name] = mean(h)
                        a, lo, hi = e17.interval(V[rule, s, ti, f, name], e.level)
                        row.update({name: a, f"{name}_lo": lo, f"{name}_hi": hi})
                    row.update({"harmful_cases": "", "tile_runs_of_1000_harmful": ""})
                    if f != "none" and t == e.t:                                                       # cases that cost accuracy, every one alike
                        at = np.stack([over_chips(lim[k, s][0, j], v[:, fi], run_of) for v, k in zip(x, ku)])
                        bad = harm[e.harm][..., fi - 1]
                        row.update({"harmful_cases": int(bad.sum()), "tile_runs_of_1000_harmful": float(at[bad].mean()) if bad.any() else ""})
                        if (rule, s) == ("law", "quarter"):
                            one[..., fi - 1] = at
                    rows_r.append(row)
    rows_c = [{"tile": int(ids[b]), "matrix": layer[b], "chip": c, "fault": CASES[f], "loss_first": int(c1[b, c, f].sum()), "changed_first": int(np.abs(c1[b, c, f]).sum()), "change_of_lead": float(lead[b, c, f]),
               "loss_further": int(net[b, c, f]) if ran[b, c, f] else "", "changed_further": int(gross[b, c, f]) if ran[b, c, f] else "", "runs_reported_law_quarter": float(one[b, c, f]) if f < nf else ""}
              for b, c, f in np.ndindex(ran.shape) if seen[b, c, f]]
    # row reads
    Z, rows_l, rows_d = [np.load(run_dir / "records" / f"dev_{i}.npz")["rows"] for i in range(len(dev))], [], []
    L = {}
    for k in kinds:
        v = np.concatenate([Z[i] for i in np.nonzero(kd == k)[0]])                                     # arrays x ages x signs
        for ti, t in enumerate(e.t_all):
            L[k, ti] = {"positive": np.array([np.quantile(v[:, ti, 0], 1.0 - e.alpha, method="inverted_cdf"), np.inf]), "both": np.quantile(v[:, ti], 1.0 - e.alpha / 2.0, axis=0, method="inverted_cdf")}
            rows_l.append({"kind": k, "t_rel": t, "arrays": len(v), "positive_alone": L[k, ti]["positive"][0], "positive": L[k, ti]["both"][0], "negative": L[k, ti]["both"][1]})
    for ti, t in enumerate(e.t_all):
        for fi, f in enumerate(("none",) + CASES):
            for name in READS:
                h = np.array([(r["rows"][ti, :, fi] > L[k, ti][name]).any(axis=1).mean() for r, k in zip(R, ku)])
                V["reads", f, name, ti] = mean(h[None])
                rows_d.append({"t_rel": t, "fault": f, "reads": name, **put("arrays_found", V["reads", f, name, ti])})
    tp, at = e.t_all.index(e.t), f"t/t0 = {e.t:g}"
    two = lambda f: 0.5 * (f("dac_7_0") + f("dac_7_1"))  # noqa: E731
    claims = [(f"mean loss of the sign bit stuck minus that of the floor, points, {at}", two(lambda f: V["loss", f]) - V["loss", FLOOR]),
              (f"windows of a group reported, law, limits quarter, sign bit stuck minus no fault, {at}", two(lambda f: V["law", "quarter", tp, f, "group_windows"]) - V["law", "quarter", tp, "none", "group_windows"]),
              (f"arrays found by the row reads, sign bit at 0, both signs minus the positive one, {at}", V["reads", "dac_7_0", "both", tp] - V["reads", "dac_7_0", "positive", tp]),
              (f"arrays without a fault reported by the row reads of both signs, minus {e.alpha:g}, {at}", V["reads", "none", "both", tp] - e.alpha)]
    p = [e17.p_value(np.round(v[np.isfinite(v)], 9)) for _, v in claims]
    prim = [{"id": f"P{i + 1}", "claim": what, **put("estimate", v), "p_at_most": a, "p_holm": b} for i, ((what, v), a, b) in enumerate(zip(claims, p, net14.holm(p)))]
    for name, rows in (("faults", rows_f), ("kinds", rows_k), ("cases", rows_c), ("reports", rows_r), ("read_limits", rows_l), ("reads", rows_d), ("accuracy", acc), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_f, rows_k, rows_r, rows_d, prim


def over_chips(L, x, by):
    """Per chip the share of what `by` leaves that has a window above a limit."""
    return by((x[..., 0] > L[0]) | (x[..., 1] > L[1])).mean(axis=-1)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.5")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e2, (_, e15, e14) = E185Config(), E18Config(), plan17(ROOT / E17_RUN)
    if args.smoke:
        e = dataclasses.replace(e, chips=1, n_first=100, n_further=100, second_look=0.02, harm=0.02, harm_other=(0.01, 0.04), harm_sure=0.01, dev_draws=8, n_boot=200)
    own = [f"E18.5/{n}" for n in ("E18_5_row_faults.py", "E18_5_config.py", "E18_5_protocol.md", "independent/e185_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.1/E18_1_fault_cost.py", "E18.1/E18_1_config.py", "E17.2/E17_2_band_width.py", "E17.7/E17_7_tile_median.py",
                                        "E14.6/E14_6_row_reads.py", "E14.6/E14_6_config.py", "E14.4/E14_4_costly_faults.py")) + [ROOT / r / "config.json" for r in (E17_RUN, E18_RUN, E181_RUN)]
                             + [ROOT / E18_RUN / "partial" / f"use_{c}.npz" for c in range(e.chips)] + sorted((ROOT / E18_RUN / "records").glob("*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E18.5: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18_5": dataclasses.asdict(e), "e18": dataclasses.asdict(e2), "runs": [E17_RUN, E18_RUN, E181_RUN], "faults": FAULTS, "floor": FLOOR, "rules": RULES, "shares": SHARES, "signs": SIGNS, "reads": READS,
                                  "se_floor": SE_FLOOR, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(FAULTS)} faults, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    D = _D = e18._D = e181._D = e18.Design(e2, e14, e15)
    dev, use = D.tiles()
    ids = np.arange(0, len(use), 7 if args.smoke else 1)
    log.info("network ready: %d tiles (%.0f s)", len(ids), time.perf_counter() - t0)
    pooled([("dev", f"dev_{i}", i, dev, e, e2, e15, e14, run_dir) for i in range(len(dev))] + [("tile", f"tile_{b}", int(b), use, e, e2, e15, e14, run_dir) for b in ids], e, log, t0, worker)
    diff = 0.0
    for b in ids:
        z, old = np.load(run_dir / "records" / f"tile_{b}.npz")["sums"], np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")["healthy"]
        for o, centre in enumerate(("probe", "zero")):
            diff = max(diff, float(np.abs(z[o, :, :, 0] - old[e18.CENTRES.index(centre), :, :e.chips]).max()))
    log.info("R0: windows without a fault against E18, largest difference %.1e", diff)
    every = [[(int(b), f) for b in ids for f in range(len(CASES) if b % e.floor_every == 0 else len(FAULTS))] for c in range(e.chips)]
    pooled([("use", f"use_{c}_{k}", "use", c, k, every[c], use, e, e2, run_dir) for k in range(e.n_first // e.batch) for c in range(e.chips)], e, log, t0, worker)
    c1, seen, lead, _ = e181.results(run_dir, "use", e, len(use))
    floor = seen & (np.arange(len(CASES)) == len(FAULTS))
    loses = seen & e181.by_loss(c1, lead, e)
    log.info("second look: %d of %d faults by their loss or lead, and %d cases of the floor", (loses & ~floor).sum(), (seen & ~floor).sum(), floor.sum())
    again = {c: [(int(b), int(f)) for b, f in zip(*np.nonzero((loses | floor)[:, c]))] for c in range(e.chips)}
    pooled([("further", f"further_{c}_{k}", "further", c, k, again[c], use, e, e2, run_dir) for k in range(e.n_further // e.batch) for c in range(e.chips) if again[c]], e, log, t0, worker)
    bad = [0, 0]
    for look, n in (("use", e.n_first), ("further", e.n_further)):
        for c in range(e.chips):
            ref = np.concatenate([np.load(run_dir / "partial" / f"{look}_{c}_{k}.npz")["ref"] for k in range(n // e.batch)])
            was = np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz")[f"pred_{e2.t.index(e.t)}"][:n] if look == "use" else np.concatenate([np.load(ROOT / E181_RUN / "partial" / f"further_{c}_{k}.npz")["ref"] for k in range(n // e.batch)])
            bad = [bad[0] + int((ref != was).sum()), bad[1] + n]
    log.info("R0: classes without a fault that differ from those of E18 and E18.1: %d of %d", *bad)
    same = [bool(np.load(p)["whole"][1]) for p in sorted((run_dir / "partial").glob("*_*_*.npz"))]
    log.info("R1: one case of every batch as a whole pass, the same scores: %d of %d", sum(same), len(same))
    again_, old = batch_job("use", 0, 0, every[0], use, e, e2), np.load(run_dir / "partial" / "use_0_0.npz")
    a_, b_ = tile_job(int(ids[0]), use, e, e2, e15, e14), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first batch and first tile computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in again_.items()) and all(np.array_equal(v, b_[k]) for k, v in a_.items()))
    out = tables(run_dir, D, dev, use, ids, e, e2, e14)
    for r in out[0] + out[1] + [r for r in out[2] if r["t_rel"] == e.t] + out[3] + out[4]:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
