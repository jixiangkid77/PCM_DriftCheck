#!/usr/bin/env python3
"""E14.8: loss of accuracy of every fault of E14.7 on further images, and the check on the tile of the chip itself.

Run from the project root:

    python experiments/E14.8/E14_8_same_devices.py              (full run)
    python experiments/E14.8/E14_8_same_devices.py --smoke      (pipeline check, a part of the tiles and images)
    python experiments/E14.8/E14_8_same_devices.py --resume results/E14.8/<runstamp>

Outputs per run: results/E14.8/<runstamp>/{config.json, tiles.csv, cases.csv, faults.csv, coverage.csv, rest.csv, before.csv,
primary.csv, records/*.npz, partial/*.npz}, logs/E14.8/E14.8_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the E14.7 run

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
from E14_2_config import FAULTS as FAULTS_3  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E14_7_config import COLUMN, E147Config, ROW  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_3_config import E173Config  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E14_8_config import ARRAYS, E147_RUN, LIMITS, MAIN, RULES, SPANS, E148Config  # noqa: E402

EXP = "E14.8"
FAULTS = COLUMN + ROW
E7, E2 = E147Config(), E172Config()
TI, NC = E2.t.index(E7.t), len(COLUMN)
_LAW = None


# ---------------------------------------------------------------------------
# the check on the tile of the chip
# ---------------------------------------------------------------------------

class OwnTile(e17.Array):
    """E17's array whose data columns are those of the chip: its devices, its read states, its converter step and its probe
    input. The checksum devices and their read noise are those of the array of E17.2."""
    given = None

    def take(self, state, r, c, q, p):
        for k, v in zip(("gp", "gn", "nup", "nun"), state):
            self.arr[k][:, :self.C] = v[r, c]
        self.q, self.p = float(q), p                                           # the other centres of E15 are not used

    def read(self, t):
        a, dev = self.arr, self.dev
        n = self.rng.standard_normal((2,) + a["gp"].shape)
        if self.first is None:
            n[:, :, :self.C] = self.given                                      # the read state of the chip
        else:
            n = self.corr * self.first + np.sqrt(1.0 - self.corr ** 2) * n     # the test inferences, right after the probe
        if self.renewing:
            self.first = n
        Gp, Gn = dev.drifted(a["gp"], a["nup"], t), dev.drifted(a["gn"], a["nun"], t)
        return {"Gp": Gp, "Gn": Gn, "Rp": dev.read(a["gp"], Gp, t, n[0]), "Rn": dev.read(a["gn"], Gn, t, n[1]), "vp": 0.0, "vn": 0.0}


def own_job(c, tiles, blocks, e, e17c, e15, e14, runs):
    """Window statistics of the tiles of chip c over the width measured at t0, as in E17.2: healthy groups and the group with every fault of
    a column; mean squares, factor of the law, and the codes of the data columns that differ from those in the network."""
    D, dev, m, w = e147._D, MODELS[e14.model], e14.m, e15.window
    seq, nw = (e17c.seed_base, 9, 1, c), e15.eval_runs[0] * e15.eval_runs[1] // w
    chip, P = e17.Chip(D, dev, seq), np.load(runs["E17.2"] / "partial" / f"chip_{c}.npz")
    chip.at(E7.t, 2 + 2 * TI)
    rec, layers = {}, list(D.specs)
    for bi in tiles:
        name, r0, c0, cb = blocks[bi]
        r, cs, K = slice(r0, r0 + 128), slice(c0, c0 + cb), cb // m
        Wb, Xd = band.tile(bi, blocks, runs["E17"], e15, e14)
        A = OwnTile(Wb, Xd, dev, e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        q_other = A.q
        A.take(chip.state[name], r, cs, D.q[name][r0 // 128, c0], D.probe[name][r])
        noise = lambda role: np.random.default_rng(np.random.SeedSequence([*seq, 1, layers.index(name), role])).standard_normal((2,) + D.V[name].shape)[:, r, cs]  # noqa: E731,B023
        law = band.Law(Wb.astype(np.float64), A.p, A.q, _LAW, E2.t, E2.law_draws, e14, e15, E9Config(), (E2.seed_base, 5, bi))
        fp, stores, ms = e147.site(bi, c, blocks, e17c, e14), [P[f"store_{ti}_{bi}"] / 255.0 for ti in (0, TI)], np.zeros((2, 2, K))
        for i, ti in enumerate((0, TI)):
            A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(E2.t[ti])]))
            A.given = noise(1 + 2 * ti)
            k = e17.renewal(A, max(E2.t[ti] / 2.0, 1.0), stores[i][:e15.n_learn], stores[i][e15.n_learn:], e.corr)
            ms[:, i] = k["all"][band.OI]
        s0, X = band.shrunk(ms[:, 0]), P[f"use_{TI}_{bi}"] / 255.0
        A.given = noise(2 + 2 * TI)
        S = A.read(E7.t)
        ck_, s, cd, ck, _ = A.healthy(X, S, False)
        in_net = np.clip(np.rint((X.astype(np.float32) @ chip.M[name][r, cs]) / D.q[name][r0 // 128, cs]), -128, 127)
        u, H, F = A.statistics(X, ck_, s, k, slice(None)), np.zeros((2, nw, K, 2), np.float32), np.zeros((2, nw, NC, 2), np.float32)
        for o, oi in enumerate(band.OI):
            H[o] = e17.three(u[oi] / s0[o], w)[..., :2]
        for fi, f in enumerate(COLUMN):
            X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
            u = A.statistics(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1))
            for o, oi in enumerate(band.OI):
                F[o, :, fi] = e17.three(u[oi] / s0[o][fp["g"]], w)[:, 0, :2]
        rho = [np.sqrt(law.variance(stores[1], TI, bool(o)) / law.variance(stores[0], 0, bool(o))) for o in range(2)]
        rec.update({f"healthy_{bi}": H, f"faulty_{bi}": F, f"ms_{bi}": ms, f"rho_{bi}": np.array(rho), f"group_{bi}": np.array(fp["g"]),
                    f"codes_{bi}": np.array([(cd != in_net).sum(), cd.size, (np.abs(ck) >= 511).sum(), ck.size]), f"step_{bi}": np.array([A.q, q_other])})
    return rec


def worker(arg):
    kind, c, k, cases, blocks, e, e17c, e15, e14, runs, run_dir = arg
    out = run_dir / ("records" if kind == "own" else "partial") / (f"own_{c}.npz" if kind == "own" else f"{kind}_{c}_{k}.npz")
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = own_job(c, cases, blocks, e, e17c, e15, e14, runs) if kind == "own" else e147.batch_job("further", c, k, cases, blocks, E7, e17c)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def looks(run_dir, old, chips, kinds, n_batch, n_tiles):
    """Images that a fault costs on the further images, tile x chip x fault x image (1: right without it, wrong with it; -1: the
    reverse), and the images on which every case was run; from E14.7's second look and the files of the kinds of this run."""
    n = E7.batch
    cost, ran = np.zeros((n_tiles, len(chips), len(FAULTS), n_batch * n), np.int8), np.zeros((n_tiles, len(chips), len(FAULTS), n_batch), bool)
    for d, c in enumerate(chips):
        for k in range(n_batch):
            for p in [old / "partial" / f"further_{c}_{k}.npz"] + [run_dir / "partial" / f"{kind}_{c}_{k}.npz" for kind in kinds]:
                if p.exists():
                    z = np.load(p)
                    b, f = z["cases"].T
                    assert not ran[b, d, f, k].any()
                    ran[b, d, f, k] = True
                    cost[b, d, f, k * n:(k + 1) * n] = (z["ref"] == z["label"]).astype(np.int8) - (z["pred"] == z["label"])
    return cost, ran


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def sources(runs, run_dir, chips, n_tiles):
    """Per kind of array and centre (0 zero, 1 probe) a list over the tiles: window statistics of the healthy groups and of the group with a
    fault over the width of t0, mean squares at the last renewal and at t0, factor of the law, group; `before`: other, with a fault
    that was there before the last renewal."""
    tf, fi, out = E173Config().t.index(E7.t), [FAULTS_3.index(f) for f in COLUMN], {}
    first, new = [[dict(np.load(runs[k] / "records" / f"tile_{b}.npz")) for b in range(n_tiles)] for k in ("E17.2", "E17.3")]
    own = [np.load(run_dir / "records" / f"own_{c}.npz") for c in chips]
    for o in (0, 1):
        base = [{"healthy": r["healthy"][o, TI][..., :2], "ms": r["ms"][o, TI], "ms0": r["ms"][o, 0], "rho": r["rho"][o, 1, TI], "group": r["group"]} for r in first]
        out["other", o] = [{**r, "faulty": n["faulty"][o, tf][:, :, fi]} for r, n in zip(base, new)]
        out["before", o] = [{**r, "faulty": n["faulty"][2 * o, tf][:, :, fi], **({"ms_fault": n["ms"][tf][:, fi]} if o else {})} for r, n in zip(base, new)]
        out["own", o] = [{"healthy": np.stack([z[f"healthy_{b}"][o] for z in own]), "faulty": np.stack([z[f"faulty_{b}"][o] for z in own]), "ms": np.stack([z[f"ms_{b}"][o, 1] for z in own]),
                          "ms0": np.stack([z[f"ms_{b}"][o, 0] for z in own]), "rho": np.array([z[f"rho_{b}"][o] for z in own]), "group": np.array([z[f"group_{b}"] for z in own])} if f"rho_{b}" in own[0] else None
                         for b in range(n_tiles)]
    return out


def reported(T, src, kind, rule, e, tiles):
    """Shares of the reports, (limits, span) -> replicates x tiles x chips x faults of a column, and for the healthy groups replicates x
    tiles, as in E14.7; the factors of `matched` come from the healthy groups of the same arrays."""
    _, off, width = rule
    o = band.OFFSETS.index(off)
    R, L = src[kind, o], T.limits([x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("none_shrunk" if off == "none" else "p1_shrunk"), "stage")
    any_of = lambda x, n: x.reshape(len(x), -1, n, x.shape[-1]).max(axis=2)  # noqa: E731
    H, F = {}, {}
    for b in tiles:
        r, n = R[b], np.arange(len(R[b]["group"]))
        v = np.ones(r["ms"].shape) if width == "t0" else e177.inverse(width, r["ms"], r["ms0"], r["rho"])
        g = np.repeat(v[n, r["group"]][:, None], NC, axis=1)
        if "ms_fault" in r and width == "median":                              # the fault enters the mean squares of its own group
            g = np.stack([e177.inverse(width, r["ms_fault"][:, j], r["ms0"], r["rho"])[n, r["group"]] for j in range(NC)], axis=1)
        H[b] = r["healthy"] * np.stack([v, v * v], axis=-1)[:, None].astype(np.float32)
        F[b] = r["faulty"] * np.stack([g, g * g], axis=-1)[:, None].astype(np.float32)
    out, healthy = {}, {}
    for span, alpha in zip(SPANS, (e.alpha_window, e.alpha_run)):
        fac = np.full((e.n_boot + 1, len(T.su)), np.inf)
        for s in T.stages:
            ids = [b for b in tiles if T.su[b] == s]
            if ids:
                v = [any_of(T.level(H[b], L[0, b]), span).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - alpha)[:, None]
        for lim in LIMITS:
            D, h = np.full((e.n_boot + 1, len(T.su), len(R[tiles[0]]["group"]), NC), np.nan, np.float32), np.full((e.n_boot + 1, len(T.su)), np.nan)
            for b in tiles:
                u, back = np.unique(L[:, b, :2].astype(np.float32) if lim == "t0" else fac[:, [b]], axis=0, return_inverse=True)
                level = [None if lim == "t0" else any_of(T.level(x, L[0, b]), span) for x in (F[b], H[b])]
                for i, q in enumerate(u):
                    hit = [any_of((x[..., 0] > q[0]) | (x[..., 1] > q[1]), span) if v is None else v > q[0] for x, v in zip((F[b], H[b]), level)]
                    D[back.ravel() == i, b], h[back.ravel() == i, b] = hit[0].mean(axis=1), hit[1].mean()
            out[lim, span], healthy[lim, span] = D, h
    return out, healthy


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, runs, e, e17c, e15, e14, use, T, src, D, healthy, cost, ran, in_use, chips, tiles, log):
    n_t, n_img = len(use), cost.shape[-1]
    seen = np.repeat(ran, E7.batch, axis=-1)
    W = np.random.default_rng(np.random.SeedSequence([e.seed_base, 12])).multinomial(n_img, np.full(n_img, 1.0 / n_img), e.n_boot)
    W = np.r_[np.ones((1, n_img)), W].astype(np.float32)
    some, lost, full = ran.any(axis=-1), cost.sum(axis=-1, dtype=np.int64), ran.all(axis=-1)
    over = lambda x: full & (lost > round(x * n_img))  # noqa: E731
    harm, V, rows = over(e.harm), {}, {k: [] for k in ("tiles", "cases", "faults", "coverage", "rest", "before", "primary")}
    val = lambda v, k="value": dict(zip((k, f"{k}_lo", f"{k}_hi") if k != "value" else ("value", "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    own = [np.load(run_dir / "records" / f"own_{c}.npz") for c in chips]
    for b in tiles:
        z = [r[f"codes_{b}"] for r in own]
        rows["tiles"].append({"tile": b, "layer": use[b][0], "step_of_the_chip": float(own[0][f"step_{b}"][0]), "step_of_the_other_arrays": float(own[0][f"step_{b}"][1]),
                              "codes": int(sum(x[1] for x in z)), "codes_not_as_in_the_network": int(sum(x[0] for x in z)), "checksum_codes": int(sum(x[3] for x in z)), "checksum_codes_at_the_end": int(sum(x[2] for x in z))})
    b, d, f = np.nonzero(some)
    loss = 100.0 * (W @ cost[b, d, f].T.astype(np.float32)) / (W @ seen[b, d, f].T.astype(np.float32))          # points: replicate x case
    h, col, ws = harm[b, d, f], f < NC, {"cases": T.Wu[:, b].astype(float), "network": T.Wu[:, b] * T.tile_w[b]}
    n_w = e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    at = lambda key, *i: np.rint(n_w * D[key][(slice(None), *i)].astype(float)) / n_w  # noqa: E731  the shares, kept in 32 bits, are whole windows
    x_of = lambda key: at(key, b[col], d[col], f[col])  # noqa: E731
    for i in range(len(b)):
        r = {"tile": b[i], "layer": use[b[i]][0], "chip": chips[d[i]], "fault": FAULTS[f[i]], "lost_in_use": int(in_use[b[i], d[i], f[i]]), "further_images": int(seen[b[i], d[i], f[i]].sum()),
             "lost_further": int(lost[b[i], d[i], f[i]]), "harmful": int(h[i])}
        for kind in ARRAYS:
            for rule, _, _ in RULES:
                for span in SPANS:
                    r[f"{kind}_{rule}_{span * e15.window}"] = float(at((kind, rule, "t0", span), b[i], d[i], f[i])[0]) if col[i] else ""
        rows["cases"].append(r)
    for j, name in enumerate(FAULTS):
        i = np.nonzero(f == j)[0]
        for scale, w in ws.items():
            row = {"fault": name, "scale": scale, "cases": len(i), "all_images": int(full[b, d, f][i].sum()), "harmful": int(h[i].sum()), "largest_loss": float(100.0 * lost[b, d, f][i][full[b, d, f][i]].max(initial=0) / n_img),
                   **val(e147.mean(loss[:, i], w[:, i]), "loss"), **val(e147.mean(h[i][None] * 1.0, w[:, i]), "harmful_share")}
            for kind in ARRAYS:
                for span in SPANS:
                    key = f"{kind}_law_{span * e15.window}"
                    row.update(val(e147.mean(at((kind, MAIN, "t0", span), b[i], d[i], j), w[:, i]), key) if j < NC else {f"{key}{q}": "" for q in ("", "_lo", "_hi")})
            rows["faults"].append(row)
    hc, lc, fc = h[col], loss[:, col], f[col]
    for key, x in D.items():
        kind, rule, lim, span = key
        x = x_of(key)
        for scale in ws:
            w = ws[scale][:, col]
            tw = T.Wu * (T.tile_w if scale == "network" else 1.0) * np.isin(np.arange(n_t), tiles)
            parts = {"healthy": e147.mean(np.nan_to_num(healthy[key]), tw), "loss": e147.mean(x, w * np.maximum(lc, 0.0)), "harmful": e147.mean(x, w * hc), "other": e147.mean(x, w * ~hc), "equal": e147.mean(x, w),
                     **{f"harmful_{100 * z:g}": e147.mean(x, w * over(z)[b, d, f][col]) for z in e.harm_other}}
            for weight, v in parts.items():
                V[(*key, scale, weight)] = v
                rows["coverage"].append({"array": kind, "rule": rule, "limits": lim, "inferences": span * e15.window, "scale": scale, "weight": weight, **val(v), "undefined": int(np.isnan(v).sum())})
            if span == SPANS[-1]:
                hidden = x[0] < e.hidden
                m = full[b, d, f][col] & hidden
                rows["rest"].append({"array": kind, "rule": rule, "limits": lim, "scale": scale, **val(e147.mean(lc, w), "loss"), **val(e147.mean(lc * (1.0 - x), w), "loss_not_reported"),
                                     **val(e147.mean(lc[:, hidden], w[:, hidden]), "loss_of_hidden"), "hidden": int(hidden.sum()), "hidden_on_all_images": int(m.sum()), "harmful_hidden": int((hc & hidden).sum()),
                                     "largest_hidden": float(100.0 * lost[b, d, f][col][m].max(initial=0) / n_img)})
    for rule, _, _ in RULES[1:]:
        for name, i in [("harmful", hc)] + [(g, hc & (fc == COLUMN.index(g))) for g in COLUMN if (hc & (fc == COLUMN.index(g))).any()]:
            for span in SPANS:
                row = {"rule": rule, "faults": name, "cases": int(i.sum()), "inferences": span * e15.window}
                for kind, k in (("other", "after"), ("before", "before")):
                    row.update(val(e147.mean(x_of((kind, rule, "t0", span))[:, i], ws["cases"][:, col][:, i]), k))
                rows["before"].append(row)
    A = lambda kind, rule, lim, span: V[kind, rule, lim, span, "cases", "harmful"]  # noqa: E731
    claims = [("harmful faults on the own tile, windows of 100 at 1 % of the healthy windows, law minus constant", A("own", MAIN, "matched", 1) - A("own", "constant", "matched", 1)),
              ("the same, median minus law", A("own", "median", "matched", 1) - A("own", MAIN, "matched", 1)),
              ("harmful faults on the own tile, runs of 1000 at 5 % of the healthy runs, law minus constant", A("own", MAIN, "matched", 10) - A("own", "constant", "matched", 10)),
              ("law, limits of t0, windows of 100, harmful faults on the own tile minus those on the other arrays", A("own", MAIN, "t0", 1) - A("other", MAIN, "t0", 1))]
    if any(np.isnan(v).any() for _, v in claims):
        log.info("primary claims: a replicate holds no harmful case")
    p = [e17.p_value(np.round(v, 9)) for _, v in claims]                       # equal shares may differ in their last digit
    for i, ((what, v), y, z) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        rows["primary"].append({"id": f"P{i + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": y, "p_holm": z})
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows, V


def main() -> int:
    global _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.8")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, old = E148Config(), ROOT / E147_RUN
    runs = {k: ROOT / "results" / k / v for k, v in json.loads((old / "config.json").read_text(encoding="utf-8"))["plan"]["runs"].items()}
    e17c, e15, e14 = plan17(runs["E17"])
    n_all = E7.n_further // E7.batch                                            # batches of the further images
    if args.smoke:
        e, n_all = dataclasses.replace(e, seed_base=20261329, third=50, third_look=0.0035, n_boot=100), 2
    own = ("E14.8/E14_8_same_devices.py", "E14.8/E14_8_config.py", "E14.8/E14_8_protocol.md", "E14.8/independent/e148_check.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c",
           "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.3/E17_3_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
           "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [runs["E17"] / "limits.csv", old / "cases.csv", old / "coverage.csv"])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.8: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_8": dataclasses.asdict(e), "e14_7": dataclasses.asdict(E7), "runs": {**{k: v.name for k, v in runs.items()}, "E14.7": old.name}, "column": COLUMN, "row": ROW, "rules": RULES, "limits": LIMITS,
                                  "spans": SPANS, "arrays": ARRAYS, "further_images": n_all * E7.batch, "smoke": args.smoke}))
    chips = [E7.first_chip + d for d in range(E7.chips)]
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(COLUMN)} faults of a column on {E7.chips} chips, {len(ROW)} of a row on {E7.row_chips}, up to {n_all * E7.batch} further images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    tiles = [b for b in range(len(use)) if not args.smoke or b % 6 == 0]
    e147._D = band._D = e17.Design(e17c, e14, e15)
    e147._LIB = e147.compiled()
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(E2.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common = (use, e, e17c, e15, e14, runs, run_dir)
    pooled([("own", c, 0, tiles) + common for c in chips], e, log, t0, worker)
    T = e17.Tables(runs["E17"], dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": J["blocks"]["dev"], "use": J["blocks"]["use"]}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    src, D, healthy = sources(runs, run_dir, chips, len(use)), {}, {}
    for kind in ARRAYS + ("before",):
        for rule in RULES:
            x, y = reported(T, src, kind, rule, e, tiles)
            D.update({(kind, rule[0], *k): v for k, v in x.items()})
            healthy.update({(kind, rule[0], *k): v for k, v in y.items()})
    log.info("reports ready (%.0f s)", time.perf_counter() - t0)
    in_use, ran7, _, _ = e147.results(old, "use", chips, e17c.n_use // E7.batch, len(use))
    ran7[[b for b in range(len(use)) if b not in tiles]] = False
    in_use = in_use.sum(axis=-1, dtype=np.int64)
    cost, ran = looks(run_dir, old, chips, (), n_all, len(use))
    lists = lambda x: {c: [(int(b), int(f)) for b, f in np.argwhere(x[:, d])] for d, c in enumerate(chips)}  # noqa: E731
    first = ran7 & ~ran.any(axis=-1)                                            # not run on further images in E14.7
    jobs, n3 = lists(first), e.third // E7.batch
    pooled([("third", c, k, jobs[c]) + common for k in range(n3) for c in chips if jobs[c]], e, log, t0, worker)
    cost, ran = looks(run_dir, old, chips, ("third",), n_all, len(use))
    share = (in_use + cost[..., :e.third].sum(axis=-1)) / (e17c.n_use + e.third)
    hidden = np.zeros_like(first)
    hidden[:, :, :NC] = np.any([D[k, MAIN, lim, SPANS[-1]][0] < e.hidden for k in ARRAYS + ("before",) for lim in LIMITS], axis=0)
    on = first & ((share >= e.third_look - 1e-12) | hidden)
    log.info("cases on the first %d further images: %d; on all: %d for their loss, %d because the band mostly misses them", e.third, first.sum(), (first & (share >= e.third_look - 1e-12)).sum(), (first & hidden).sum())
    jobs = lists(on)
    pooled([("rest", c, k, jobs[c]) + common for k in range(n3, n_all) for c in chips if jobs[c]], e, log, t0, worker)
    cost, ran = looks(run_dir, old, chips, ("third", "rest"), n_all, len(use))
    ran[~ran7] = False
    rows, V = tables(run_dir, runs, e, e17c, e15, e14, use, T, src, D, healthy, cost, ran, in_use, chips, tiles, log)
    same = []
    for p in sorted((run_dir / "partial").glob("*.npz")):
        z, o = np.load(p), np.load(old / "partial" / ("further_" + p.name.split("_", 1)[1]))
        same.append(np.array_equal(z["ref"], o["ref"]) and np.array_equal(z["ref_lead"], o["ref_lead"]))
    log.info("R0: classes and leads without a fault as in E14.7: %d of %d batches", sum(same), len(same))
    log.info("R0: codes of the data columns on the own tiles that differ from those in the network: %d of %d; checksum codes at the end of the range: %d of %d",
             *[sum(r[k] for r in rows["tiles"]) for k in ("codes_not_as_in_the_network", "codes", "checksum_codes_at_the_end", "checksum_codes")])
    if not args.smoke:
        ref = {(r["rule"], r["limits"], int(r["inferences"]) // e15.window): float(r["value"]) for r in e147.table(old / "coverage.csv", scale="cases", weight="equal")}
        log.info("R0: all faults alike on the other arrays against coverage.csv of E14.7, largest difference %.1e", max(abs(V["other", *k, "cases", "equal"][0] - v) for k, v in ref.items()))
    done = sorted((run_dir / "partial").glob("*.npz"))
    log.info("R1: whole pass with one fault equal to the pass resumed at its layer: %d of %d batches", sum(int(np.load(p)["whole"][1]) for p in done), len(done))
    again, kept = own_job(chips[0], tiles[:3], use, e, e17c, e15, e14, runs), np.load(run_dir / "records" / f"own_{chips[0]}.npz")
    log.info("R2: three own tiles computed again, every record equal: %s", all(np.array_equal(v, kept[k]) for k, v in again.items()))
    for r in rows["rest"]:
        if r["scale"] == "cases" and r["limits"] == "t0":
            log.info("%s, %s: %d faults with a report in less than half of the runs, %d of them on all images, harmful %d, largest loss %.2f points, mean %.3f (%.3f to %.3f)", r["array"], r["rule"], r["hidden"], r["hidden_on_all_images"],
                     r["harmful_hidden"], r["largest_hidden"], r["loss_of_hidden"], r["loss_of_hidden_lo"], r["loss_of_hidden_hi"])
    log.info("harmful faults: %d of a column, %d of a row", sum(r["harmful"] for r in rows["cases"] if r["fault"] in COLUMN), sum(r["harmful"] for r in rows["cases"] if r["fault"] in ROW))
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
