#!/usr/bin/env python3
"""E14.10: which of the faults that cost accuracy the band reports with limits at the full, half and quarter share, on 976 arrays of the ResNet-18
and on the arrays of the transformer.

Run from the project root:

    python experiments/E14.10/E14_10_smaller_shares.py              (full run)
    python experiments/E14.10/E14_10_smaller_shares.py --smoke      (pipeline check: every sixth tile, one new chip, 100 further images)
    python experiments/E14.10/E14_10_smaller_shares.py --resume results/E14.10/<runstamp>

Needs the runs of E17, E17.2, E17.6, E14.7, E14.8, E18 (partial/, records/) and E18.1 (cases.csv), and a C compiler. Outputs per run:
results/E14.10/<runstamp>/{config.json, cases.csv, coverage.csv, sizes.csv, rest.csv, healthy.csv, rows.csv, row_cases.csv, primary.csv, partial/*.npz,
records/own_*.npz},
logs/E14.10/E14.10_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import itertools  # noqa: E402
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
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
from E14_7_config import COLUMN, ROW, E147Config  # noqa: E402
import E14_8_same_devices as e148  # noqa: E402
from E15_config import FAULTS as FAULTS_15  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E14_10_config import E147_RUN, E148_RUN, E172_RUN, E176_RUN, E17_RUN, E181_RUN, E18_RUN, HARM, RULES, SHARES, SPANS, E1410Config  # noqa: E402

EXP, NC, NF, E7 = "E14.10", len(COLUMN), len(COLUMN + ROW), E147Config()
IN_USE = ("use", "row")                                  # batches of the images in use; the others are further images
AI = [x[0] for x in ARMS].index(MAIN_ARM)


def worker(arg):
    kind, c, k, cases, blocks, e, e17c, e15, e14, runs, run_dir = arg
    out = run_dir / ("records" if kind == "own" else "partial") / (f"own_{c}.npz" if kind == "own" else f"{kind}_{c}_{k}.npz")
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    if kind == "own":
        rec = e148.own_job(c, cases, blocks, e, e17c, e15, e14, {**runs, "E17.2": runs["E17.6"]})
    else:
        rec = e147.batch_job("use" if kind in IN_USE else "further", c, k, cases, blocks, E7, e17c)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def losses(dirs, chips, n_batch, n_tiles, in_use=False):
    """Images lost on balance (tile x chip x fault, those of a row last) and the batches on which a case was run, on the images in use or on the further
    ones."""
    lost, ran = np.zeros((n_tiles, len(chips), NF), np.int64), np.zeros((n_tiles, len(chips), NF, n_batch), bool)
    for p in sorted(p for d in dirs for p in (d / "partial").glob("*.npz")):
        kind, c, k = p.stem.rsplit("_", 2)
        if kind.startswith("tmp") or (kind in IN_USE) != in_use or int(c) not in chips or int(k) >= n_batch:
            continue
        z = np.load(p)
        b, f = z["cases"].T
        d, right = chips.index(int(c)), z["ref"] == z["label"]
        assert not ran[b, d, f, int(k)].any()
        ran[b, d, f, int(k)] = True
        np.add.at(lost, (b, d, f), (right.astype(int) - (z["pred"] == z["label"])).sum(axis=1))
    return lost, ran


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def resnet(e, chips, tiles, use, dev, J, run_dir):
    """Per tile the windows of the healthy groups and of the group with a fault with the check on the tile of the chip (E14.8), and the development windows."""
    own = [np.load((ROOT / E148_RUN if c < e.new_chip else run_dir) / "records" / f"own_{c}.npz") for c in chips]
    N = {"name": "resnet", "faults": COLUMN, "part": [use[b][0].split(".")[0] for b in tiles], "dev": [b[0].split(".")[0] for b in dev], "tiles": tiles, "rec": {}, "cal": {}, "checks": J["checks"]}
    for o, rule in enumerate(("none_shrunk", "p1_shrunk")):
        N["cal"][o] = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][AI, e17.NAMES.index(rule)][..., :2] for b in range(len(dev))]
        N["rec"][o] = [{"healthy": np.stack([z[f"healthy_{b}"][o] for z in own]), "faulty": np.stack([z[f"faulty_{b}"][o] for z in own]), "ms": np.stack([z[f"ms_{b}"][o, 1] for z in own]), "ms0": np.stack([z[f"ms_{b}"][o, 0] for z in own]),
                        "rho": np.array([z[f"rho_{b}"][o] for z in own]), "group": np.array([z[f"group_{b}"] for z in own])} for b in tiles]
    return N


def transformer(e15, e14):
    """E18's records at the age of E18.1, centre at zero (0) and at the probe (1)."""
    D, d, c18 = e18.Design(E18Config(), e14, e15), ROOT / E18_RUN / "records", E18Config()
    dev, use = D.tiles()
    ti, F = c18.t.index(E7.t), [FAULTS_15.index(f) for f in COLUMN]
    N = {"name": "vit", "faults": COLUMN, "part": [e18.kind_of(b[0]) for b in use], "dev": [e18.kind_of(b[0]) for b in dev], "tiles": list(range(len(use))), "rec": {}, "cal": {},
         "checks": {k: sum(-(-D.M0[n].shape[0] // 128) * -(-D.M0[n].shape[1] // e14.m) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and e18.kind_of(n) == k) for k in e18.KINDS}}
    for o, i in ((0, e18.CENTRES.index("zero")), (1, e18.CENTRES.index("probe"))):
        N["cal"][o], N["rec"][o] = [np.load(d / f"dev_{b}.npz")["healthy"][i, 0] for b in range(len(dev))], []
        for b in range(len(use)):
            z = np.load(d / f"use_{b}.npz")
            N["rec"][o].append({"healthy": z["healthy"][i, ti], "faulty": z["faulty"][i, ti][:, :, F], "ms": z["ms"][i, ti], "ms0": z["ms"][i, 0], "rho": z["rho"][i, ti], "group": z["group"]})
    return N


def resampled(N, e, seq):
    """Weights of the tiles for the limits and for the evaluation, per replicate, drawn within the parts of the network."""
    return e17.resamples(np.array(N["dev"]), e.n_boot, [e.seed_base, 11, seq, 0]), e17.resamples(np.array(N["part"]), e.n_boot, [e.seed_base, 11, seq, 1])


def reports(N, Wd, Wu, e):
    """(rule, limits, span) -> share of the windows or runs with a report: replicates x tiles x chips x faults, and replicates x tiles for the healthy
    groups. Limits: the shares, and matched, one factor per part on the width with the limits of the full share."""
    part, out = np.array(N["part"]), {}
    any_of = lambda x, n: x.reshape(len(x), -1, n, x.shape[-1]).max(axis=2)  # noqa: E731
    for rule, off, width in RULES:
        o = int(off != "none")
        H, F = [], []
        for r in N["rec"][o]:
            n = np.arange(len(r["group"]))
            v = np.ones(r["ms"].shape) if width == "t0" else e177.inverse(width, r["ms"], r["ms0"], r["rho"])
            g = v[n, r["group"]]
            H.append(r["healthy"] * np.stack([v, v * v], axis=-1)[:, None].astype(np.float32))
            F.append(r["faulty"] * np.stack([g, g * g], axis=-1)[:, None, None].astype(np.float32))
        for share, alpha in SHARES.items():
            L = np.empty((len(Wd), len(part), 2))
            for p in dict.fromkeys(N["part"]):
                ids = [i for i, q in enumerate(N["dev"]) if q == p]
                own = np.concatenate([np.full(N["cal"][o][i][..., 0].size, i) for i in ids])
                for k in (0, 1):
                    L[:, part == p, k] = e17.weighted_quantile(np.concatenate([N["cal"][o][i][..., k].ravel() for i in ids]), own, Wd, 1.0 - alpha)[:, None]
            for span in SPANS:
                D, h = np.empty((len(Wd), len(part), len(H[0]), F[0].shape[2]), np.float32), np.empty((len(Wd), len(part)))
                for b in range(len(part)):
                    u, back = np.unique(L[:, b].astype(np.float32), axis=0, return_inverse=True)
                    for i, q in enumerate(u):
                        hit = [any_of((x[..., 0] > q[0]) | (x[..., 1] > q[1]), span) for x in (F[b], H[b])]
                        on = back.ravel() == i
                        D[on, b], h[on, b] = hit[0].mean(axis=1), hit[1].mean()
                out[rule, share, span] = D, h
                if share == "full":                                           # the factor is set again in every replicate on the limits of the sample
                    lev = [[np.maximum(x[..., 0] / L[0, b, 0], np.sqrt(x[..., 1] / L[0, b, 1])).reshape(len(x), -1, span, x.shape[-2]).max(axis=2) for b, x in enumerate(v)] for v in (F, H)]
                    fac, D, h = np.empty((len(Wd), len(part))), np.empty_like(D), np.empty_like(h)
                    for p in dict.fromkeys(N["part"]):
                        ids = np.nonzero(part == p)[0]
                        fac[:, ids] = e17.weighted_quantile(np.concatenate([lev[1][b].ravel() for b in ids]), np.concatenate([np.full(lev[1][b].size, b) for b in ids]), Wu, 1.0 - e.matched[SPANS.index(span)])[:, None]
                    for b in range(len(part)):
                        u, back = np.unique(fac[:, b], return_inverse=True)
                        D[:, b], h[:, b] = np.stack([(lev[0][b] > q).mean(axis=1) for q in u])[back.ravel()], np.array([(lev[1][b] > q).mean() for q in u])[back.ravel()]
                    out[rule, "matched", span] = D, h
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, nets, e):
    rows, V = {k: [] for k in ("cases", "coverage", "rest", "healthy", "sizes", "primary")}, {}

    def val(k, v):
        """Value and interval; a replicate without a case of the set is left out, and too many of them leave the interval open."""
        ok = np.isfinite(v)
        return dict(zip((k, f"{k}_lo", f"{k}_hi"), e17.interval(v[ok], e.level) if ok[0] and ok.mean() > 0.95 else (float(v[0]) if ok[0] else "", "", "")))

    def share_of(W, x):
        """Weighted mean over the cases with a weight; not a number without one."""
        n = W.sum(axis=(1, 2, 3))
        return np.where(n > 0, (W * x).sum(axis=(1, 2, 3)) / np.maximum(n, 1e-12), np.nan)
    for N, R, Wu in nets:
        lost, seen, chips = N["lost"], N["seen"], N["chips"]                  # tiles x chips x faults, on the further images
        full = seen == N["n_further"]
        over = {h: full & (lost > round(h * N["n_further"])) for h in HARM}
        part, ck = np.array(N["part"]), N["checks"]
        parts = list(dict.fromkeys(N["part"]))
        for t, d, f in np.ndindex(lost.shape):
            rows["cases"].append({"network": N["name"], "tile": N["tiles"][t], "chip": chips[d], "fault": COLUMN[f], "further_images": int(seen[t, d, f]), "lost_further": int(lost[t, d, f]) if seen[t, d, f] else "",
                                  **{f"{r}_{s}_{n * 100}": float(R[r, s, n][0][0, t, d, f]) for r, s, n in R}})
        for (rule, share, span), (D, h) in R.items():
            key = {"network": N["name"], "rule": rule, "limits": share, "inferences": span * 100}
            st = np.stack([(Wu * h)[:, part == p].sum(axis=1) / Wu[:, part == p].sum(axis=1) for p in parts], axis=1)
            w = np.array([ck[p] for p in parts], float)
            V[N["name"], rule, share, span, "healthy"] = st @ (w / w.sum())
            rows["healthy"].append({**key, **val("reported", V[N["name"], rule, share, span, "healthy"])})
            for group, use in N["sets"].items():
                for name, on in [(f"more than {100 * x:g} point{'s' if x > 0.01 else ''}", m) for x, m in over.items()] + [("every fault", np.ones_like(full))]:
                    on = on & use[None, :, None]
                    W = Wu[:, :, None, None] * on
                    V[N["name"], rule, share, span, name, group] = v = share_of(W, D)
                    rows["coverage"].append({**key, "chips": group, "faults": name, "cases": int(on.sum()), **val("reported", v), "undefined": int((~np.isfinite(v[1:])).sum()), "every_time": int((on & (D[0] == 1.0)).sum()), "less_than_half": int((on & (D[0] < e.hidden)).sum())})
            if span == SPANS[-1]:                                             # faults that are mostly not reported, on the chips where all of them were run on further images
                use = (seen > 0).all(axis=(0, 2)) if N["name"] == "resnet" else np.ones(len(chips), bool)
                hid = (D[0] < e.hidden) & use[None, :, None]
                m = hid & (seen > 0)
                W, x = Wu[:, :, None, None] * m, 100.0 * lost / np.maximum(seen, 1)
                mean = share_of(W, x)
                rows["rest"].append({**key, "chips": int(use.sum()), "hidden": int(hid.sum()), "hidden_measured": int(m.sum()), "hidden_on_all_images": int((m & full).sum()), **{f"hidden_above_{100 * h:g}": int((m & o).sum()) for h, o in over.items()},
                                     "largest_loss": float(x[m & full].max(initial=0.0)), **(val("mean_loss", mean) if (m == hid).all() else {"mean_loss": "", "mean_loss_lo": "", "mean_loss_hi": ""})})
    for N, R, _ in nets:
        for rule, _, _ in RULES:
            for share, span, (x, name) in itertools.product(tuple(SHARES)[1:], SPANS, ((h, f"more than {100 * h:g} point{'s' if h > 0.01 else ''}") for h in HARM)):
                rows["sizes"].append({"network": N["name"], "rule": rule, "limits": f"{share} minus full", "inferences": span * 100, "faults": name, **val("difference", V[N["name"], rule, share, span, name, "all"] - V[N["name"], rule, "full", span, name, "all"])})
    A = lambda net, rule, share: V[net, rule, share, 1, "more than 1 point", "all"]  # noqa: E731
    claims = [(f"{title}, faults of more than 1 point, windows of 100, law minus constant, {what}", A(net, "law", lim) - A(net, "constant", lim))
              for lim, what in (("matched", "at 1 % of the healthy windows"), ("quarter", "limits at a quarter of the share")) for net, title in (("resnet", "ResNet-18"), ("vit", "transformer"))]
    claims = [(what, v[np.isfinite(v)]) for what, v in claims]
    p = [e17.p_value(np.round(v, 9)) for _, v in claims]
    for i, ((what, v), a, b) in enumerate(zip(claims, p, net14.holm(p))):
        m, lo, hi = e17.interval(v, e.level)
        rows["primary"].append({"id": f"P{i + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def row_faults(run_dir, e, dirs, chips, use, tiles, J, n_use, n_all, n_images):
    """The faults of a row, which data and checksum columns share: loss on the images in use, and the cases above a loss on the further images."""
    a, seen0 = (x[tiles][:, :, NC:] for x in losses(dirs, chips, n_use, len(use), True))
    b, seen = (x[tiles][:, :, NC:] for x in losses(dirs, chips, n_all, len(use)))
    seen0, seen = seen0.sum(axis=-1) * E7.batch, seen.sum(axis=-1) * E7.batch
    assert (seen0 == n_images).all()
    su = np.array([use[t][0].split(".")[0] for t in tiles])
    W, rows, cases = e17.resamples(su, e.n_boot, [e.seed_base, 11, 2]), [], []
    for f, name in enumerate(ROW):
        full = seen[..., f] == e.n_further
        rows.append({"fault": name, "arrays": int(a[..., f].size), **dict(zip(("mean_loss", "lo", "hi"), e17.interval(100.0 / n_images * (W @ a[..., f].mean(axis=1)) / W.sum(axis=1), e.level))), "on_all_images": int(full.sum()),
                     **{f"above_{100 * h:g}": int((full & (b[..., f] > round(h * e.n_further))).sum()) for h in HARM}, "largest_loss": float(100.0 * b[..., f][full].max(initial=0) / e.n_further)})
        cases += [{"tile": tiles[t], "chip": chips[d], "fault": name, "lost_in_use": int(a[t, d, f]), "further_images": int(seen[t, d, f]), "lost_further": int(b[t, d, f]) if seen[t, d, f] else ""} for t, d in np.ndindex(a.shape[:2])]
    net14.write_csv(run_dir / "rows.csv", rows)
    net14.write_csv(run_dir / "row_cases.csv", cases)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.10")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E1410Config()
    runs = {k: ROOT / v for k, v in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.6", E176_RUN), ("E14.7", E147_RUN), ("E14.8", E148_RUN), ("E18", E18_RUN), ("E18.1", E181_RUN))}
    e17c, e15, e14 = plan17(runs["E17"])
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261374, chips=1, n_further=100, n_boot=100)
    own = ("E14.10/E14_10_smaller_shares.py", "E14.10/E14_10_config.py", "E14.10/E14_10_protocol.md", "E14.10/independent/e1410_check.py", "E14.8/E14_8_same_devices.py", "E14.8/E14_8_config.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py",
           "E14.7/E14_7_layer.c", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.3/E17_3_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E18/E18_second_network.py", "E18/E18_config.py",
           "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs.values()] + [runs["E18.1"] / "cases.csv", runs["E14.8"] / "cases.csv"])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.10: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_10": dataclasses.asdict(e), "e14_7": dataclasses.asdict(E7), "runs": {k: v.name for k, v in runs.items()}, "faults": COLUMN, "rules": RULES, "shares": SHARES, "spans": SPANS, "harm": HARM, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(COLUMN)} faults on {e.chips} new chips, {len(SHARES)} shares, up to {e.n_further} further images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, dev = ([tuple(b) for b in J["blocks"][k]] for k in ("use", "dev"))
    tiles = [b for b in range(len(use)) if not args.smoke or b % 6 == 0]
    new = [e.new_chip + d for d in range(e.chips)]
    chips, n_use, n_all = [E7.first_chip + d for d in range(E7.chips)] + new, e17c.n_use // E7.batch, e.n_further // E7.batch
    e147._D = band._D = e17.Design(e17c, e14, e15)
    e147._LIB = e147.compiled()
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e148.E2.t))
    e148._LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common, every = (use, e, e17c, e15, e14, runs, run_dir), [(b, f) for b in tiles for f in range(NC)]
    row_new = [c for c in e.row_chips if not args.smoke or c == e.row_chips[0]]
    pooled([("own", c, 0, tiles) + common for c in new] + [("use", c, k, every) + common for k in range(n_use) for c in new]
           + [("row", c, k, [(b, f) for b in tiles for f in range(NC, NF)]) + common for k in range(n_use) for c in row_new], e, log, t0, worker)
    N = resnet(e, chips, tiles, use, dev, J, run_dir)
    Wd, Wu = resampled(N, e, 0)
    R = reports(N, Wd, Wu, e)
    log.info("reports in the ResNet-18 ready (%.0f s)", time.perf_counter() - t0)
    # further images: every case with a loss in the first look; on one new chip every case on the first of them, and there and on the earlier chips
    # all of them for the cases that the law mostly misses with the smallest share
    dirs, third, all_chips = (runs["E14.7"], runs["E14.8"], run_dir), min(e.third, e.n_further) // E7.batch, sorted({*chips, *row_new})
    at = lambda k: "rowmore" if k else "more"  # noqa: E731
    lost0, ran0 = losses((run_dir,), all_chips, n_use, len(use), True)
    enough = ran0.all(axis=-1) & (lost0 >= np.ceil(e.first_look * e17c.n_use - 1e-9))
    hidden = np.zeros_like(enough)
    hidden[np.ix_(tiles, [all_chips.index(c) for c in chips if c <= e.new_chip], range(NC))] = R["law", "quarter", SPANS[-1]][0][0][:, [d for d, c in enumerate(chips) if c <= e.new_chip]] < e.hidden

    def further(want, ks):
        """Jobs for the cases wanted that do not have the batches yet."""
        have, jobs = losses(dirs, all_chips, n_all, len(use))[1], []
        for d, c in enumerate(all_chips):
            for row in (0, 1):
                for k in ks:
                    cases = [(int(b), int(f)) for b, f in np.argwhere(want[:, d] & ~have[:, d, :, k]) if (f >= NC) == bool(row)]
                    jobs += [(at(row), c, k, cases) + common] if cases else []
        return jobs
    one = np.zeros_like(enough)
    one[np.ix_(tiles, [all_chips.index(e.new_chip)], range(NC))] = True
    pooled(further(one, range(third)), e, log, t0, worker)
    lost1 = losses((run_dir,), all_chips, third, len(use))[0]
    more = one & (lost0 + lost1 >= np.ceil(e.first_look * (e17c.n_use + e.third) - 1e-9))
    log.info("cases for all further images: %d for the first look, %d more for the third, %d that the law mostly misses", enough.sum(), (more & ~enough).sum(), (hidden & ~enough & ~more).sum())
    pooled(further(enough | more | hidden, range(n_all)), e, log, t0, worker)
    lost, seen = losses(dirs, chips, n_all, len(use))
    seen = seen.sum(axis=-1) * E7.batch
    N.update(n_further=e.n_further, lost=lost[tiles][:, :, :NC], seen=seen[tiles][:, :, :NC], chips=chips, sets={"all": np.ones(len(chips), bool), "8 to 15": np.array(chips) < e.new_chip, "16 to 23": np.array(chips) >= e.new_chip})
    rows_r = row_faults(run_dir, e, dirs, [E7.first_chip + d for d in range(E7.row_chips)] + row_new, use, tiles, J, n_use, n_all, e17c.n_use)
    e18._LIB = e18.compiled()
    M = transformer(e15, e14)
    n_chips = M["rec"][0][0]["healthy"].shape[0]
    M.update(n_further=E1410Config().n_further, lost=np.zeros((len(M["part"]), n_chips, NC), np.int64), seen=np.zeros((len(M["part"]), n_chips, NC), np.int64), chips=list(range(n_chips)), sets={"all": np.ones(n_chips, bool)})
    with open(runs["E18.1"] / "cases.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["fault"] in COLUMN and r["loss_further"] not in ("", "nan"):
                i = int(r["tile"]), int(r["chip"]), COLUMN.index(r["fault"])
                M["lost"][i], M["seen"][i] = int(float(r["loss_further"])), M["n_further"]
    Vd, Vu = resampled(M, e, 1)
    rows = tables(run_dir, [(N, R, Wu), (M, reports(M, Vd, Vu, e), Vu)], e)
    if not args.smoke:
        with open(runs["E14.8"] / "cases.csv", newline="", encoding="utf-8") as fh:
            a = {(r["tile"], r["chip"], r["fault"]): r for r in csv.DictReader(fh)}
        mine = {(str(r["tile"]), str(r["chip"]), r["fault"]): r for r in rows["cases"] if r["network"] == "resnet" and r["chip"] < e.new_chip}
        log.info("R0: reports with the full share against cases.csv of E14.8, largest difference %.1e; losses of its %d harmful faults: %d differ",
                 max(abs(float(a[k][f"own_{r}_{n}"]) - v[f"{r}_full_{n}"]) for k, v in mine.items() for r in ("constant", "law", "median") for n in (100, 1000)),
                 sum(a[k]["harmful"] == "1" for k in mine), sum(int(a[k]["lost_further"]) != v["lost_further"] for k, v in mine.items() if a[k]["harmful"] == "1"))
        with open(runs["E18.1"] / "cases.csv", newline="", encoding="utf-8") as fh:
            a = {(r["tile"], r["chip"], r["fault"]): r for r in csv.DictReader(fh)}
        log.info("R0: transformer, reports with the full share against cases.csv of E18.1, largest difference %.1e",
                 max(abs(float(a[str(r["tile"]), str(r["chip"]), r["fault"]][f"{q}_{n}"]) - r[f"{q}_full_{n}"]) for r in rows["cases"] if r["network"] == "vit" for q in ("constant", "law", "median") for n in (100, 1000)))
    done = sorted((run_dir / "partial").glob("*.npz"))
    log.info("R1: whole pass with one fault equal to the pass resumed at its layer: %d of %d batches", sum(int(np.load(p)["whole"][1]) for p in done), len(done))
    again, kept = e148.own_job(new[0], tiles[:3], use, e, e17c, e15, e14, {**runs, "E17.2": runs["E17.6"]}), np.load(run_dir / "records" / f"own_{new[0]}.npz")
    log.info("R2: three own tiles computed again, every record equal: %s", all(np.array_equal(v, kept[k]) for k, v in again.items()))
    for r in rows["coverage"] + rows["healthy"] + rows["rest"] + rows["sizes"] + rows_r + rows["primary"]:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
